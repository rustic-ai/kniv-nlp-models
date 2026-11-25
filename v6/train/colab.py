"""Launch and watch v6 training runs on Colab A100s, one VM per encoder.

    uv run python -m v6.train.colab launch --encoder ettin-1b 
    uv run python -m v6.train.colab status --encoder ettin-1b
    uv run python -m v6.train.colab probe  --encoder ettin-1b      # A100 fit check
    uv run python -m v6.train.colab watch                          # report changes until done
    uv run python -m v6.train.colab stop   --run-name ettin-1b --release

It allocates billable VMs. A run that mirrors to the hub (the default for
``launch``) has your local HuggingFace token copied to its VM as a 0600 file,
so checkpoints can be pushed to the private repo; the token never appears in a
command line or a log. ``probe``, and ``launch --hf-repo ''``, copy no token:
the models are public.

What it does, per encoder (TRAINING.md §7 says why each step is this way):

1. **Bundles the code at a commit**, via ``git archive HEAD`` -- not the
   working tree. A run is reproducible from its sha, and the launcher refuses
   to bundle while ``v6/`` has uncommitted changes.
2. **Bundles the corpus** (parquet, ``vocab.json``, ``MANIFEST.json``). It is
   local-only and gitignored, so the VM cannot fetch it from anywhere else.
3. **Allocates** ``colab new --gpu A100`` and checks the GPU really is one.
4. **Starts training inside the kernel**, not as a detached process: a
   detached process leaves the kernel IDLE and Colab reclaims the VM within
   the hour. ``colab exec`` returns after a short client-side timeout while
   the kernel keeps running; its output goes to ``train.log`` on the VM.
5. **Resumes** on a re-launch: ``latest.pt`` is pulled from the HF repo when
   the VM is new, so a reclaimed VM costs at most one save interval.

``status`` reads ``status.json`` from the VM (falling back to the HF mirror
when the VM is gone) and reports STALE past 15 minutes: a stale heartbeat
means dead, not slow.

``watch`` polls every run and prints only what changed -- state, a stale
heartbeat, a lost VM, non-finite steps, a new best, low disk or GPU headroom
-- so it can run unattended under a monitor. With ``--relaunch`` it also
restarts a run whose VM died or went stale, up to ``--max-relaunches`` times;
that spends compute units, so it is opt-in. It never relaunches a run that
stopped, finished or failed on its own: those need a person.

``stop`` asks the loop to checkpoint and exit (a ``STOP`` file it checks every
step) instead of tearing the VM down under it; ``--release`` then waits until
the hub shows the run stopped -- which the loop writes only after
``latest.pt`` has uploaded -- and releases the VM. ``checkpoint`` writes
``latest.pt`` now without stopping.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from ..config import DATA_DIR, REPO, RUNS_DIR
from . import encoders

BUNDLE = RUNS_DIR / "colab-bundle"
LAUNCHES = RUNS_DIR / "colab-launches"      # what was launched, for --relaunch
TERMINAL = ("done", "stopped", "failed")
VM_REPO = "/content/kniv"
VM_RUNS = "/content/runs"
STALE_MINUTES = 15
HF_REPO = "dragonscale-ai/kniv-v6-runs"      # private; the durable copy of every run
PIP = ["transformers==5.6.2", "huggingface_hub>=1.0", "psutil", "pyarrow",
       "sentencepiece"]


OURS = "kniv-v6-"      # every session this launcher creates; it touches no others
# The accelerator to allocate. A100 is the reference for every recipe and
# timing here; KNIV_COLAB_GPU=H100 when Colab has no A100 to give.
GPU = os.environ.get("KNIV_COLAB_GPU", "A100")


def session(run_name: str) -> str:
    return f"{OURS}{run_name}"


def release(sess: str, **kw) -> subprocess.CompletedProcess | None:
    """Stop one of OUR VMs. Refuses any other name: the same Colab account runs
    other projects, whose VMs must never be stopped from here."""
    if not sess.startswith(OURS):
        print(f"  refusing to stop {sess!r}: not a {OURS}* session", flush=True)
        return None
    return colab("stop", "-s", sess, **kw)


def run_name(a) -> str:
    """One name keys the VM, the output directory and the HF prefix. Two runs
    sharing a name share a resume point: a sweep run would silently resume
    another learning rate's weights. Name every sweep run distinctly."""
    return a.run_name or a.encoder


def sh(cmd: list[str], check: bool = True, timeout: float | None = None,
       quiet: bool = False) -> subprocess.CompletedProcess:
    """Run a command and surface its stderr. Several wrong conclusions this
    cycle came from commands whose failure output was discarded."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        # A hung CLI must not hang the launcher: on the A100 one colab exec
        # sat for 20 minutes without ever sending its cell.
        out, err = exc.stdout or "", exc.stderr or ""
        if isinstance(out, bytes):
            out = out.decode(errors="replace")
        if isinstance(err, bytes):
            err = err.decode(errors="replace")
        r = subprocess.CompletedProcess(cmd, 124, out, err + f"\ntimed out after {timeout}s")
        if isinstance(r.stdout, bytes):
            r.stdout = r.stdout.decode(errors="replace")
        if isinstance(r.stderr, bytes):
            r.stderr = r.stderr.decode(errors="replace")
    # Drop only the CLI's own version notice; anything else may be the error.
    notice = ("[colab] A new version", "[colab] Run 'colab update'",
              "[colab] Run 'uv tool install", "[colab] You can run 'colab update",
              "[colab] To silence this check")
    noise = [l for l in r.stderr.splitlines() if l.strip() and not l.startswith(notice)]
    if not quiet and r.stdout.strip():
        print(redact(r.stdout.rstrip()))
    if r.returncode and check:
        # The CLI reports some failures on stdout, so show both streams.
        print(redact("\n".join(noise + r.stdout.strip().splitlines())), file=sys.stderr)
        raise SystemExit(f"failed ({r.returncode}): {' '.join(cmd[:4])} ...")
    return r


def redact(text: str) -> str:
    """Colab error URLs carry a runtime proxy token; never print one."""
    return re.sub(r"(token=)[A-Za-z0-9._-]+", r"\1<redacted>", text)


_last_refresh = 0.0


def refresh_tokens(force: bool = False) -> None:
    """Renew the CLI's stored proxy tokens at most every ten minutes.

    They expire an hour after a VM is allocated and the CLI never renews them;
    after that every upload, download and exec fails while the VM trains on
    (``colab_holder.refresh_tokens``).
    """
    global _last_refresh
    if not force and time.time() - _last_refresh < 600:
        return
    _last_refresh = time.time()
    sh([_cli_python(), str(HOLDER), "--refresh-tokens"], check=False, quiet=True,
       timeout=120)


def colab(*args: str, **kw) -> subprocess.CompletedProcess:
    if args and args[0] in ("upload", "download", "exec", "ls"):
        refresh_tokens()
    return sh(["colab", *args], **kw)


CHUNK = 16 << 20     # the VM's file API rejects a 96 MB upload with a 500


def upload_big(sess: str, local: Path, remote: str) -> None:
    """Upload in chunks of at most ``CHUNK`` and reassemble on the VM,
    checking the SHA-256 against the local file."""
    size = local.stat().st_size
    if size <= CHUNK:
        upload(sess, str(local), remote)
        return
    digest = hashlib.sha256(local.read_bytes()).hexdigest()
    parts = []
    with tempfile.TemporaryDirectory() as d, local.open("rb") as fh:
        i = 0
        while chunk := fh.read(CHUNK):
            part = Path(d) / f"{local.name}.part{i:03d}"
            part.write_bytes(chunk)
            upload(sess, str(part), f"{remote}.part{i:03d}")
            parts.append(f"{remote}.part{i:03d}")
            i += 1
    print(f"  {local.name}: {len(parts)} chunks uploaded; reassembling on the VM")
    vm_exec(sess, f"""
import hashlib, os
parts = {parts!r}
h = hashlib.sha256()
with open({remote!r}, "wb") as out:
    for p in parts:
        b = open(p, "rb").read(); h.update(b); out.write(b); os.remove(p)
if h.hexdigest() != {digest!r}:
    os.remove({remote!r})
    raise SystemExit("reassembled {local.name} does not match its SHA-256")
print("reassembled {local.name}: sha256 ok")
""", timeout=600)


def upload(sess: str, local: str, remote: str, attempts: int = 4) -> None:
    """Upload with retries: the first upload to a freshly created session can
    fail while the VM's file API is still coming up."""
    for i in range(attempts):
        r = colab("upload", "-s", sess, local, remote, check=False, quiet=True)
        if r.returncode == 0:
            return
        time.sleep(15 * (i + 1))
    colab("upload", "-s", sess, local, remote, quiet=True)   # last try raises


def vm_exec(sess: str, code: str, timeout: float = 600, check: bool = True):
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    try:
        # The CLI's own --timeout does not cover its connection and preamble,
        # so the subprocess gets a hard limit too.
        return colab("exec", "-s", sess, "-f", f.name, "--timeout", str(timeout),
                     check=check, timeout=timeout + 180)
    finally:
        os.unlink(f.name)


# ── bundles ─────────────────────────────────────────────────────────
def build_bundles() -> tuple[Path, Path, str]:
    dirty = sh(["git", "-C", str(REPO), "status", "--porcelain", "--", "v6", "kniv_v7"],
               quiet=True).stdout.strip()
    if dirty:
        raise SystemExit("v6/ has uncommitted changes; commit them so the run "
                         "is reproducible from its sha:\n" + dirty)
    sha = sh(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
             quiet=True).stdout.strip()
    BUNDLE.mkdir(parents=True, exist_ok=True)
    code = BUNDLE / f"code-{sha}.tar.gz"
    if not code.exists():
        part = code.with_name(f"{code.name}.{os.getpid()}.part")
        sh(["git", "-C", str(REPO), "archive", "--format=tar.gz", "-o", str(part),
            "HEAD", "v6", "kniv_v7", "pyproject.toml"], quiet=True)
        part.rename(code)
    corpus = DATA_DIR / "v6-corpus"
    vocab = corpus / "vocab.json"
    if not vocab.exists():
        raise SystemExit("data/v6-corpus/vocab.json missing; run python -m v6.train.vocab")
    stamp = json.loads((corpus / "MANIFEST.json").read_text()).get("git_sha", "x")[:7]
    # Phase 2 reads the relation entities beside the corpus.
    extra = [p for p in (corpus / "entities_docred.json", corpus / "redocred_rel.json",
                         corpus / "label_bank.json", corpus / "kg_teacher.json",
                         corpus / "fewrel_rel.json", corpus / "fewnerd_spans.json",
                         corpus / "docred_distant_rel.json", corpus / "kg_holdout.json",
                         corpus / "kg_pretrain.json", corpus / "kd_distant.json",
                         corpus / "kd_teacher.pkl", corpus / "student_windows.jsonl",
                         corpus / "student_windows_types.jsonl",
                         corpus / "student_label_emb.pkl", corpus / "kg_short.json",
                         corpus / "synth_her_case.json", corpus / "kg_short_d1.json",
                         corpus / "kg_d2_concepts.json", corpus / "kg_d3_forms.json",
                         corpus / "label_para.json", corpus / "verifier_v1.json",
                         corpus / "verifier_v1c.json", corpus / "verifier_v3full.json",
                         corpus / "verifier_v3biz.json", corpus / "teacher_label_extra.json")
             if p.exists()]
    # Keyed by every bundled side file's size and mtime: a name that ignores
    # one ships a stale copy of it (the Re-DocRED evidence was lost that way).
    import hashlib
    sig = hashlib.sha1("|".join(f"{p.name}:{p.stat().st_size}:{int(p.stat().st_mtime)}"
                                for p in [vocab, *extra]).encode()).hexdigest()[:10]
    data = BUNDLE / f"corpus-{stamp}-{sig}.tar.gz"
    if not data.exists():
        # Written under a temporary name and renamed: a second launcher
        # started meanwhile must not find, and upload, a half-written bundle.
        part = data.with_name(f"{data.name}.{os.getpid()}.part")
        with tarfile.open(part, "w:gz") as t:
            for p in [corpus / "corpus", vocab, corpus / "MANIFEST.json", *extra]:
                t.add(p, arcname=str(p.relative_to(REPO)))
        part.rename(data)
    print(f"bundles: {code.name} ({code.stat().st_size >> 10} KB), "
          f"{data.name} ({data.stat().st_size >> 20} MB)")
    return code, data, sha


# ── VM setup ────────────────────────────────────────────────────────
SETUP = r'''
import os, subprocess, sys, tarfile, json
os.makedirs("{repo}", exist_ok=True)
for b in ("{code}", "{data}"):
    with tarfile.open(b) as t:
        t.extractall("{repo}", filter="data")
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *{pip}],
                   capture_output=True, text=True)
if r.returncode:
    raise SystemExit("pip failed:\n" + r.stderr[-2000:])
import torch
name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
if "{gpu}" not in name:
    raise SystemExit(f"expected an {gpu}, got {{name}}")
user = None
if os.path.exists("/content/.hf_token"):        # only when the run mirrors to the hub
    os.chmod("/content/.hf_token", 0o600)
    os.environ["HF_TOKEN"] = open("/content/.hf_token").read().strip()
    from huggingface_hub import whoami
    user = whoami()["name"]
hub = "{hub_data}"
if hub:                                          # prepared data and feature caches (hubdata)
    r = subprocess.run([sys.executable, "-m", "v6.train.hubdata", "pull", "--manifest", hub],
                       cwd="{repo}", capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("hub data pull failed:\n" + r.stderr[-2000:])
print(json.dumps({{"gpu": name, "gpu_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1),
                  "torch": torch.__version__, "hf_user": user, "hub_data": hub}}))
'''

RUN_MARKER = "=== kniv run start"

START = r'''
import os, sys, runpy, threading
os.chdir("{repo}")
sys.path.insert(0, "{repo}")
if os.path.exists("/content/.hf_token"):
    os.environ["HF_TOKEN"] = open("/content/.hf_token").read().strip()
os.makedirs("{out}", exist_ok=True)

# The kernel outlives each run, and so do logging handlers that captured
# sys.stderr during a run. The tee is therefore created once per kernel and
# only its target file changes: a handler holding it writes to the current
# run's train.log, never to a closed file from an earlier one.
# Output goes to the KERNEL's stream, not the process's raw stdout. A
# training cell that writes only to raw stdout emits no kernel messages, and
# Colab reclaimed such VMs about 20 minutes into a run with no client
# attached -- three times in one sweep -- while VMs whose launcher reconnected
# every few minutes survived.
if "_KNIV_TEE" not in globals():
    class _Tee:
        """Copy output to the current train.log. Anything else -- isatty,
        fileno, encoding -- answers as the real stream does."""
        def __init__(self, base): self.base, self.log = base, None
        def write(self, x):
            self.base.write(x)
            if self.log is not None:
                self.log.write(x); self.log.flush()
            return len(x)
        def flush(self):
            self.base.flush()
            if self.log is not None: self.log.flush()
        def __getattr__(self, name): return getattr(self.base, name)
    _KNIV_TEE = (_Tee(sys.stdout), _Tee(sys.stderr))

_log = open("{out}/train.log", "a", buffering=1)
for _t in _KNIV_TEE:
    _t.log = _log
_prev = (sys.stdout, sys.stderr)     # the kernel's own streams, to restore
sys.stdout, sys.stderr = _KNIV_TEE

# Featurising and evaluation can be silent for minutes; a keepalive line to
# the kernel stream (not train.log) every 5 minutes covers them.
import threading as _threading
_alive = _threading.Event()
def _keepalive():
    import time as _t
    while not _alive.wait(300):
        _KNIV_TEE[0].base.write(f"[kniv keepalive {{_t.strftime('%H:%M:%S')}}]\n")
        _KNIV_TEE[0].base.flush()
_threading.Thread(target=_keepalive, daemon=True).start()
# The kernel caches imports. Without this, a run after a code upload imports
# the previous run's v6 modules -- on the A100 it ran a new loop.py against
# an old model.py.
for _m in [m for m in sys.modules if m == "v6" or m.startswith("v6.")]:
    del sys.modules[_m]
import time as _time
print(f"{RUN_MARKER} {{_time.strftime('%Y-%m-%dT%H:%M:%S')}} {argv}")
sys.argv = ["v6.train.loop", *{argv}]
try:
    runpy.run_module("v6.train.loop", run_name="__main__", alter_sys=True)
except SystemExit as e:
    print(f"loop exited: {{e.code}}")
finally:
    _alive.set()
    # Restore the kernel's streams, not the process's raw stdout, or every
    # later cell's output disappears.
    sys.stdout, sys.stderr = _prev
    for _t in _KNIV_TEE:
        _t.log = None
    _log.close()
'''


TOKEN_ENV = "HF_KNIV_REPO_TOKEN"     # a token scoped to the checkpoint repo


def _upload_token(sess: str) -> None:
    """Copy an HF token to the VM: ``HF_KNIV_REPO_TOKEN`` if set -- a token
    scoped to the checkpoint repo -- else the local login. The value is never
    printed or passed on a command line."""
    token = os.environ.get(TOKEN_ENV)
    if not token:
        from huggingface_hub import get_token
        token = get_token()
        print(f"  note: {TOKEN_ENV} is not set; copying the local HF login instead")
    if not token:
        raise SystemExit("no HF token: set HF_KNIV_REPO_TOKEN or run `hf auth login`")
    fd, path = tempfile.mkstemp()
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, token.encode())
        os.close(fd)
        upload(sess, path, "/content/.hf_token")
    finally:
        os.unlink(path)


def prepare(sess: str, token: bool, hub_data: str | None = None, gold: bool = False) -> str:
    """Bundle, allocate, upload, set up. ``token``: copy the local HF token
    to the VM -- only for a run that mirrors to the hub or reads private
    data; models are public. ``hub_data``: a ``hubdata`` manifest whose
    prepared data and feature caches the VM downloads instead of building.
    ``gold``: the run trains on gold sets (``--gold-data``, e.g. GUM for the
    coreference pass), which the training bundle leaves out: the evaluation
    bundle goes up too."""
    token = token or bool(hub_data)
    code, data, sha = build_bundles()
    existing = colab("sessions", check=False, quiet=True).stdout
    if sess not in existing:
        print(f"allocating {sess} ({GPU})...")
        colab("new", "-s", sess, "--gpu", GPU)
    for b in (code, data):
        upload_big(sess, b, f"/content/{b.name}")
    if token:
        _upload_token(sess)
    if gold:
        ev = eval_bundle()
        upload_big(sess, ev, f"/content/{ev.name}")
    print("setting up the VM (pip, GPU check, HF auth)...")
    vm_exec(sess, SETUP.format(repo=VM_REPO, code=f"/content/{code.name}",
                               data=f"/content/{data.name}", pip=PIP, hub_data=hub_data or "", gpu=GPU),
            timeout=1800)
    if gold:
        vm_exec(sess, f"""
import tarfile
with tarfile.open("/content/{ev.name}") as t:
    t.extractall("{VM_REPO}", filter="data")
print("gold data unpacked")
""")
    return sess


HOLDERS = RUNS_DIR / "colab-holders"
HOLDER = Path(__file__).with_name("colab_holder.py")


def _cli_python() -> str:
    """The Colab CLI's own interpreter, which has its session store."""
    import shutil
    exe = shutil.which("colab")
    if not exe:
        raise SystemExit("colab CLI not found on PATH")
    first = Path(exe).read_text(errors="ignore").splitlines()[0]
    return first[2:].strip() if first.startswith("#!") else sys.executable


def _holder_alive(sess: str) -> bool:
    f = HOLDERS / f"{sess}.pid"
    if not f.exists():
        return False
    try:
        os.kill(int(f.read_text()), 0)
        return True
    except (OSError, ValueError):
        return False


def ensure_holder(sess: str, out: str) -> bool:
    """Keep a client attached to the kernel for as long as the run trains.

    Colab reclaims a VM once no client has been attached for ~20 minutes,
    however busy its kernel: on the first sweep, six VMs died 22-26 minutes
    into runs with no client attached, kernel output notwithstanding, while a
    VM with a client attached ran on. ``colab_holder.py`` holds the kernel's
    websocket open, reattaches if it drops, and exits when the run reaches a
    terminal state.

    It runs on this machine, so this machine must stay awake and online for
    the run; ``watch`` re-attaches one if it drops. Returns True if one was
    started.
    """
    if _holder_alive(sess):
        return False
    HOLDERS.mkdir(parents=True, exist_ok=True)
    log = (HOLDERS / f"{sess}.log").open("a")
    proc = subprocess.Popen([_cli_python(), str(HOLDER), sess, out],
                            stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)     # survives this process
    (HOLDERS / f"{sess}.pid").write_text(str(proc.pid))
    return True


def _kill_holder(sess: str) -> None:
    f = HOLDERS / f"{sess}.pid"
    if f.exists():
        try:
            os.kill(int(f.read_text()), 15)
        except (OSError, ValueError):
            pass
        f.unlink()


def start(sess: str, out: str, argv: list[str], wait_minutes: float = 25) -> bool:
    """Start the loop in the kernel and confirm it is training.

    ``colab status`` is no evidence either way: it reports the CLI's own
    bookkeeping, and showed IDLE while the kernel trained. The evidence is the
    run itself -- a ``status.json`` written after this launch, in state
    training. Featurising takes ~9 minutes on a fresh VM, hence the wait.
    """
    print(f"starting in-kernel: python -m v6.train.loop {shlex.join(argv)}")
    t0 = time.time()
    code = START.format(repo=VM_REPO, out=out, argv=argv, RUN_MARKER=RUN_MARKER)
    # The client times out; the kernel keeps running the cell.
    vm_exec(sess, code, timeout=90, check=False)
    # The start script's first act is to create train.log. If it has not
    # within a few minutes, the cell never reached the kernel -- the CLI can
    # hang before sending it -- so send it once more. Were the first copy
    # merely late, the second would resume the same run and exit.
    with tempfile.TemporaryDirectory() as d:
        for _ in range(6):
            time.sleep(30)
            if colab("download", "-s", sess, f"{out}/train.log", f"{d}/t.log",
                     check=False, quiet=True).returncode == 0:
                break
        else:
            print("  the start cell did not arrive; sending it again", flush=True)
            vm_exec(sess, code, timeout=90, check=False)
    # The training cell is now running; attach a holder before Colab's ~20
    # minute no-client clock can run out.
    _kill_holder(sess)           # one left from a previous run watches the wrong run
    ensure_holder(sess, out)
    deadline = t0 + wait_minutes * 60
    with tempfile.TemporaryDirectory() as d:
        while time.time() < deadline:
            if sess not in colab("sessions", check=False, quiet=True, timeout=120).stdout:
                print(f"the VM {sess} disappeared before the run reported in")
                return False
            r = colab("download", "-s", sess, f"{out}/status.json", f"{d}/s.json",
                      check=False, quiet=True)
            if r.returncode == 0:
                st = json.loads(Path(f"{d}/s.json").read_text())
                fresh = time.time() - st.get("heartbeat", 0) < 15 * 60
                if st.get("started_at", 0) >= t0 - 60 and st.get("state") == "preparing" \
                        and fresh:
                    # Still featurising, and saying so: wait on, up to two hours.
                    deadline = min(max(deadline, time.time() + wait_minutes * 60),
                                   t0 + 120 * 60)
                if st.get("started_at", 0) >= t0 - 60 and st.get("state") in (
                        "training", "evaluating"):
                    print(f"running: step {st['step']}/{st['total_steps']}, "
                          f"heartbeat {time.time() - st['heartbeat']:.0f}s ago")
                    return True
            r = colab("download", "-s", sess, f"{out}/train.log", f"{d}/t.log",
                      check=False, quiet=True)
            if r.returncode == 0:
                lines = Path(f"{d}/t.log").read_text().splitlines()
                starts = [i for i, l in enumerate(lines) if l.startswith(RUN_MARKER)]
                mine = lines[starts[-1]:] if starts else []
                if any(l.startswith("loop exited") for l in mine):
                    print("the loop exited before training; last lines of train.log:")
                    print(redact("\n".join(mine[-15:])))
                    return False
            time.sleep(30)
    print(f"no heartbeat within {wait_minutes} minutes; inspect train.log:\n"
          f"  colab download -s {sess} {out}/train.log ./train.log")
    return False


# ── commands ────────────────────────────────────────────────────────
def _record(name: str, a, **more) -> dict:
    LAUNCHES.mkdir(parents=True, exist_ok=True)
    f = LAUNCHES / f"{name}.json"
    rec = json.loads(f.read_text()) if f.exists() else {"relaunches": 0}
    rec.update({"encoder": a.encoder, "run_name": name, "session": a.session,
                "hf_repo": a.hf_repo, "extra": a.extra,
                "hub_data": getattr(a, "hub_data", None), **more})
    f.write_text(json.dumps(rec, indent=1))
    return rec


def _reads_gold(extra) -> bool:
    return any(x == "--gold-data" or x.startswith("--gold-data=") for x in extra)


def cmd_launch(a) -> int:
    spec, name = encoders.get(a.encoder), run_name(a)
    _record(name, a, launched_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
    sess = prepare(a.session or session(name), token=bool(a.hf_repo),
                   hub_data=getattr(a, "hub_data", None), gold=_reads_gold(a.extra))
    out = f"{VM_RUNS}/{name}"
    argv = ["--encoder", spec.name, "--run-name", name, "--out", out, *a.extra]
    if a.hf_repo:
        argv += ["--hf-repo", a.hf_repo]
    else:
        print("WARNING: no --hf-repo; checkpoints die with the VM")
    if not start(sess, out, argv):
        return 1
    print(f"watch:  uv run python -m v6.train.colab status --run-name {name}"
          + (f" --session {a.session}" if a.session else "")
          + (f" --hf-repo {a.hf_repo}" if a.hf_repo else ""))
    return 0


SWEEP_DIR = RUNS_DIR / "sweeps"
SWEEP_METRICS = ("composite", "pos", "las", "ner_f1", "srl_role_f1", "cls_f1")


def _vm_status(sess: str, out: str) -> dict | None:
    with tempfile.TemporaryDirectory() as d:
        r = colab("download", "-s", sess, f"{out}/status.json", f"{d}/s.json",
                  check=False, quiet=True)
        return json.loads(Path(f"{d}/s.json").read_text()) if r.returncode == 0 else None


def cmd_sweep(a) -> int:
    """Learning-rate sweep for one encoder on one VM (OPERATIONS.md §4.2).

    Sets the VM up once, runs each rate under its own run name -- so no run
    resumes another's weights -- waits for each to finish, records the dev
    results in ``v6/runs/sweeps/<encoder>.json``, and releases the VM. No hub
    mirror by default: a sweep run is short, its output is a score, and losing
    one costs a rerun, not a checkpoint.
    """
    spec = encoders.get(a.encoder)
    lrs = [float(x) for x in a.lrs.split(",")]
    sess = a.session or session(f"sweep-{spec.name}")
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"-{a.tag}" if a.tag else ""
    results_f = SWEEP_DIR / f"{spec.name}{suffix}.json"
    results = json.loads(results_f.read_text()) if results_f.exists() else {}
    sha = sh(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], quiet=True).stdout.strip()
    def run_name_for(lr):
        return f"{spec.name}-lr{lr:g}{suffix}"

    todo = [lr for lr in lrs if a.rerun or results.get(
        run_name_for(lr), {}).get("state") != "done"]
    for lr in lrs:
        if lr not in todo:
            print(f"{run_name_for(lr)}: already done, skipping (--rerun to repeat)")
    if todo:
        prepare(sess, token=bool(a.hf_repo))
    rc, retries = 0, a.retries
    try:
        queue = list(todo)
        while queue:
            lr = queue.pop(0)
            name = run_name_for(lr)
            out = f"{VM_RUNS}/{name}"
            argv = ["--encoder", spec.name, "--run-name", name, "--out", out,
                    "--encoder-lr", f"{lr:g}", "--max-steps", str(a.steps),
                    "--eval-every", str(a.eval_every), "--dev-limit", str(a.dev_limit),
                    "--log-every", "20", *a.extra]
            if a.hf_repo:
                argv += ["--hf-repo", a.hf_repo]
            if not start(sess, out, argv):
                results[name] = {"lr": lr, "state": "failed to start", "sha": sha}
                rc = 1
                continue
            st, lost = None, False
            while True:
                time.sleep(60)
                st = _vm_status(sess, out) or st
                if st and st["state"] in TERMINAL:
                    break
                if st and st["state"] in ("training", "evaluating") and ensure_holder(sess, out):
                    print(f"{name}: holder re-attached", flush=True)
                # Colab reclaims VMs server-side without warning: on the first
                # sweep two of three A100s vanished 25 minutes in. Notice within
                # a poll rather than waiting out a stale heartbeat.
                if sess not in colab("sessions", check=False, quiet=True).stdout:
                    lost = True
                    break
                if st and time.time() - st["heartbeat"] > STALE_MINUTES * 60:
                    # A VM can stop answering while Colab still lists it: one
                    # DeBERTa check went silent at step 560 and stayed listed
                    # for 15 minutes. Dead is dead; recover it the same way.
                    print(f"{name}: STALE heartbeat (VM unreachable or run hung)", flush=True)
                    lost = True
                    break
            if lost:
                print(f"{name}: VM {sess} was lost at step "
                      f"{(st or {}).get('step', '?')}", flush=True)
                if retries > 0:
                    retries -= 1
                    print(f"  allocating a fresh VM and retrying this rate "
                          f"({a.retries - retries}/{a.retries})", flush=True)
                    release(sess, check=False, quiet=True)
                    prepare(sess, token=bool(a.hf_repo))
                    queue.insert(0, lr)
                    continue
                results[name] = {"lr": lr, "sha": sha, "state": "vm lost",
                                 "steps": (st or {}).get("step")}
                results_f.write_text(json.dumps(results, indent=1))
                print(f"  no retries left; stopping this sweep", flush=True)
                rc = 1
                break
            ev = (st or {}).get("last_eval") or {}
            results[name] = {
                "lr": lr, "sha": sha, "state": (st or {}).get("state"),
                "reason": (st or {}).get("reason"), "steps": (st or {}).get("step"),
                "best": (st or {}).get("best"), "nonfinite_steps": (st or {}).get("nonfinite_steps"),
                "final_head_loss": (st or {}).get("head_loss"),
                "final_eval": ev}
            results_f.write_text(json.dumps(results, indent=1))
            print(f"{name}: {results[name]['state']} at step {results[name]['steps']}; "
                  + " ".join(f"{k} {ev.get(k)}" for k in SWEEP_METRICS), flush=True)
    finally:
        if not a.keep:
            _kill_holder(sess)
            release(sess, check=False)
            print(f"released {sess}")
    print(f"\n{spec.name}{suffix} sweep ({a.steps} steps, dev {a.dev_limit} windows):")
    print(f"  {'lr':>8s} " + " ".join(f"{k:>12s}" for k in SWEEP_METRICS) + "  state")
    for name, r in sorted(results.items(), key=lambda kv: kv[1]["lr"]):
        ev = r.get("final_eval") or {}
        print(f"  {r['lr']:>8g} " + " ".join(f"{ev.get(k, float('nan')):>12.4f}" for k in SWEEP_METRICS)
              + f"  {r['state']}" + (f" ({r['reason']})" if r.get("reason") else ""))
    return rc


def cmd_probe(a) -> int:
    """The A100 fit check, run synchronously: batch size, gradient
    checkpointing and bf16 are measured, not assumed."""
    spec, name = encoders.get(a.encoder), run_name(a)
    # The token only when the probe reads the hub: --init from a run there.
    sess = prepare(a.session or session(name), token="--init" in a.extra,
                   hub_data=a.hub_data, gold=_reads_gold(a.extra))
    out = f"{VM_RUNS}/{name}-probe"
    argv = ["--encoder", spec.name, "--out", out, "--probe", str(a.steps), *a.extra]
    code = START.format(repo=VM_REPO, out=out, argv=argv, RUN_MARKER=RUN_MARKER)
    vm_exec(sess, code, timeout=3600, check=False)
    # ``colab exec`` can return on its client timeout while the cell runs on
    # (featurising a large source alone takes ~20 minutes on a Colab CPU):
    # read train.log until the probe reports, fails, or an hour has passed.
    deadline, lines = time.time() + 3600, []
    while True:
        with tempfile.TemporaryDirectory() as d:
            got = colab("download", "-s", sess, f"{out}/train.log", f"{d}/train.log",
                        quiet=True, check=False)
            p = Path(f"{d}/train.log")
            lines = p.read_text().splitlines() if got is not None and p.exists() else lines
        # train.log is appended across runs; report only the latest.
        starts = [i for i, l in enumerate(lines) if l.startswith(RUN_MARKER)]
        lines = lines[starts[-1]:] if starts else lines
        done = "BENCH" if "--bench" in a.extra else "PROBE"
        if any(l.startswith(done) or "Traceback" in l or "Error" in l for l in lines) \
                or time.time() > deadline:
            break
        time.sleep(60)
    if not any(l.startswith("PROBE") for l in lines):
        print("no PROBE line; last lines of train.log:")
        print("\n".join(lines[-15:]))
    for l in lines:
        if "probe step" in l or l.startswith(("PROBE", "BENCH", "probe batches")) or "Error" in l:
            print(l)
    if not a.keep:
        release(sess, check=False)          # a probe's VM bills until released
        print(f"released {sess} (--keep to reuse it)")
    return 0


def _read_status(a, name: str) -> tuple[dict | None, str]:
    out = f"{VM_RUNS}/{name}"
    with tempfile.TemporaryDirectory() as d:
        r = colab("download", "-s", a.session or session(name), f"{out}/status.json",
                  f"{d}/s.json", check=False, quiet=True)
        if r.returncode == 0 and Path(f"{d}/s.json").exists():
            return json.loads(Path(f"{d}/s.json").read_text()), "vm"
        if a.hf_repo:
            from huggingface_hub import hf_hub_download
            try:
                p = hf_hub_download(a.hf_repo, f"{name}/status.json",
                                    local_dir=d, force_download=True)
                return json.loads(Path(p).read_text()), "hf mirror"
            except Exception:                               # noqa: BLE001
                pass
    return None, ""


def cmd_status(a) -> int:
    rc = 0
    names = ([a.run_name] if a.run_name else [a.encoder] if a.encoder
             else ["deberta-v3-large", "ettin-400m", "ettin-1b"])
    for n in names:
        st, src = _read_status(a, n)
        if st is None:
            print(f"{n}: no status (VM gone and no HF mirror, or not started)")
            rc = 1
            continue
        age = (time.time() - st.get("heartbeat", 0)) / 60
        stale = age > STALE_MINUTES and st.get("state") not in ("done",)
        rc |= stale
        ev = st.get("last_eval") or {}
        print(f"{n} [{src}]: {st['state']}{'  ** STALE **' if stale else ''} "
              f"step {st['step']}/{st['total_steps']} ep {st['epoch']} "
              f"loss {st.get('loss')} heartbeat {age:.1f}m ago, "
              f"eta {st.get('eta_minutes')}m"
              + (f"  reason: {st['reason']}" if st.get("reason") else ""))
        print(f"   grad norm {st.get('grad_norm')} lr {st.get('lr')} "
              f"non-finite {st.get('nonfinite_steps', 0)} "
              f"(streak {st.get('nonfinite_streak', 0)}) disk free {st.get('disk_free_gb')} GB")
        if st.get("head_loss"):
            print("   heads: " + " ".join(f"{k} {v}" for k, v in st["head_loss"].items()))
        if ev:
            print(f"   dev: composite {ev.get('composite')} (best {st.get('best')} at "
                  f"{st.get('best_step')}) pos {ev.get('pos')} las {ev.get('las')} "
                  f"ner {ev.get('ner_f1')} srl {ev.get('srl_role_f1')} cls {ev.get('cls_f1')}")
        print(f"   memory: {st.get('memory')}")
    return rc


# ── control ─────────────────────────────────────────────────────────
def _put_flag(sess: str, name: str, flag: str, text: str) -> None:
    with tempfile.NamedTemporaryFile("w", delete=False) as f:
        f.write(text)
    try:
        upload(sess, f.name, f"{VM_RUNS}/{name}/{flag}")
    finally:
        os.unlink(f.name)


def cmd_checkpoint(a) -> int:
    name = run_name(a)
    _put_flag(a.session or session(name), name, "CHECKPOINT", "")
    print(f"{name}: checkpoint requested; the loop saves at its next step")
    return 0


def cmd_stop(a) -> int:
    """Checkpoint and exit cleanly. ``colab stop`` alone tears the VM down
    under the loop and loses up to one save interval."""
    name = run_name(a)
    sess = a.session or session(name)
    _put_flag(sess, name, "STOP", a.reason)
    print(f"{name}: stop requested ({a.reason})")
    if not a.release:
        return 0
    deadline = time.time() + a.timeout * 60
    while time.time() < deadline:
        time.sleep(30)
        # The hub's copy is the one that matters: the loop mirrors its final
        # state only after latest.pt has uploaded.
        state = (_hf_state(a, name) if a.hf_repo
                 else ((_read_status(a, name)[0] or {}).get("state")))
        if state in TERMINAL:
            print(f"{name}: {state}; checkpoint is on the hub; releasing {sess}")
            release(sess)
            return 0
    print(f"{name}: not stopped after {a.timeout} minutes; VM left running")
    return 1


def _hf_state(a, name: str) -> str | None:
    from huggingface_hub import hf_hub_download
    with tempfile.TemporaryDirectory() as d:
        try:
            p = hf_hub_download(a.hf_repo, f"{name}/status.json", local_dir=d,
                                force_download=True)
            return json.loads(Path(p).read_text()).get("state")
        except Exception:                                   # noqa: BLE001
            return None


# ── watch ───────────────────────────────────────────────────────────
def observe(prev: dict | None, st: dict | None, alive: bool | None,
            now: float) -> tuple[list[str], bool]:
    """What changed between two polls of one run, and whether it needs a
    relaunch. Pure, so the rules can be tested without a VM.

    ``prev`` and ``st`` are status dicts (``st`` None if unreadable);
    ``alive`` is whether the run's Colab session exists (None if unknown).
    """
    msgs = []
    if st is None:
        return (["no status: not started, or VM gone with no hub mirror"]
                if prev is not None or alive is False else []), False
    state = st.get("state")
    terminal = state in TERMINAL
    age = (now - st.get("heartbeat", 0)) / 60
    stale = not terminal and age > STALE_MINUTES
    p = prev or {}
    if state != p.get("state"):
        msgs.append(f"state {p.get('state', '-')} -> {state}"
                    + (f" ({st['reason']})" if st.get("reason") else ""))
    if stale and not p.get("_stale"):
        msgs.append(f"STALE: no heartbeat for {age:.0f} minutes (dead, not slow)")
    if alive is False and not terminal and p.get("_alive") is not False:
        msgs.append("VM GONE: the Colab session no longer exists")
    nf, pnf = st.get("nonfinite_steps", 0), p.get("nonfinite_steps", 0)
    if nf > pnf:
        msgs.append(f"NON-FINITE: {nf - pnf} step(s) skipped "
                    f"(streak {st.get('nonfinite_streak', 0)})")
    if st.get("best", -1) > p.get("best", -1) and st.get("best", -1) >= 0:
        msgs.append(f"new best {st['best']:.4f} at step {st.get('best_step')}")
    disk = st.get("disk_free_gb")
    if disk is not None and disk < 25 and not (p.get("disk_free_gb") or 99) < 25:
        msgs.append(f"LOW DISK: {disk} GB free; latest.pt saves will be refused")
    peak = (st.get("memory") or {}).get("gpu_peak")
    ppeak = (p.get("memory") or {}).get("gpu_peak") or 0
    if peak and peak > 37 and ppeak <= 37:
        msgs.append(f"GPU PEAK {peak} GB of 40: little headroom")
    relaunch = not terminal and (stale or alive is False)
    return msgs, relaunch


def cmd_watch(a) -> int:
    names = a.runs or ["deberta-v3-large", "ettin-400m", "ettin-1b"]
    prev: dict[str, dict | None] = {n: None for n in names}
    relaunched: dict[str, int] = {n: 0 for n in names}
    hinted: set[str] = set()         # say "needs a relaunch" once, not every poll
    grace_until: dict[str, float] = {}
    live = set(names)
    while live:
        sessions = colab("sessions", check=False, quiet=True).stdout
        now = time.time()
        for n in sorted(live):
            rec_f = LAUNCHES / f"{n}.json"
            rec = json.loads(rec_f.read_text()) if rec_f.exists() else {}
            sess = rec.get("session") or session(n)
            alive = sess in sessions if sessions else None
            a.run_name, a.session = n, rec.get("session")
            st, src = _read_status(a, n)
            msgs, relaunch = observe(prev[n], st, alive, now)
            stamp = time.strftime("%H:%M")
            for m in msgs:
                print(f"{stamp} {n}: {m}", flush=True)
            if st is not None:
                st["_stale"] = (now - st.get("heartbeat", 0)) / 60 > STALE_MINUTES
                st["_alive"] = alive
                prev[n] = st
            if (st and st.get("state") in ("training", "evaluating") and alive
                    and ensure_holder(sess, f"{VM_RUNS}/{n}")):
                print(f"{stamp} {n}: holder re-attached", flush=True)
            if st and st.get("state") in TERMINAL:
                print(f"{stamp} {n}: finished watching ({st['state']})", flush=True)
                live.discard(n)
                continue
            if not relaunch:
                hinted.discard(n)
            elif now < grace_until.get(n, 0):
                pass        # a relaunched VM needs ~15 min before its first heartbeat
            elif a.relaunch:
                if relaunched[n] >= a.max_relaunches or not rec:
                    if n not in hinted:
                        print(f"{stamp} {n}: needs a relaunch, but "
                              + (f"{a.max_relaunches} already spent" if rec else
                                 f"there is no launch record in {LAUNCHES}")
                              + "; relaunch it by hand", flush=True)
                        hinted.add(n)
                else:
                    relaunched[n] += 1
                    print(f"{stamp} {n}: RELAUNCHING ({relaunched[n]}/{a.max_relaunches})",
                          flush=True)
                    if alive:
                        release(sess, check=False)   # a wedged kernel
                    ns = argparse.Namespace(encoder=rec["encoder"], run_name=n,
                                            session=rec.get("session"),
                                            hf_repo=rec.get("hf_repo"),
                                            extra=rec.get("extra") or [],
                                            hub_data=rec.get("hub_data"))
                    try:
                        cmd_launch(ns)
                        _record(n, ns, relaunches=rec.get("relaunches", 0) + 1)
                    except SystemExit as exc:
                        print(f"{stamp} {n}: relaunch failed: {exc}", flush=True)
                    grace_until[n] = time.time() + a.relaunch_grace * 60
            elif n not in hinted:
                print(f"{stamp} {n}: needs a relaunch: uv run python -m v6.train.colab "
                      f"launch --encoder {rec.get('encoder', '<encoder>')} --run-name {n}",
                      flush=True)
                hinted.add(n)
        if a.once or not live:
            break
        time.sleep(a.interval * 60)
    return 0


def cmd_queue(a) -> int:
    """Full runs one after another on a single A100 (OPERATIONS.md §4.3).

    For each encoder: launch it (its own ``kniv-v6-<encoder>`` VM, hub mirror
    on), supervise it until it ends -- re-attaching a holder that drops, and
    relaunching from the hub's ``latest.pt`` on a fresh VM if the VM is lost
    or goes stale, up to ``--max-relaunches`` -- then release that VM and
    start the next. Only this queue's own VMs are ever stopped.

    A run that fails on its own (non-finite streak, exception) is reported
    and skipped: it needs a person, and the next encoder can use the time.
    A run stopped with ``colab.py stop`` ends the queue.
    """
    names = [n.strip() for n in a.encoders.split(",") if n.strip()]
    suffix = f"-{a.suffix}" if a.suffix else ""
    for n in names:
        encoders.get(n)
    if not a.hf_repo:
        raise SystemExit("queue needs --hf-repo: full runs must survive a lost VM")
    if not os.environ.get(TOKEN_ENV):
        print(f"WARNING: {TOKEN_ENV} is not set; the local HF login will be copied to VMs")
    outcome = {}
    for enc in names:
        n = f"{enc}{suffix}"              # the run name: keys the VM, out dir, hub prefix
        sess = session(n)
        launch_args = argparse.Namespace(encoder=enc, run_name=n, session=None,
                                         hf_repo=a.hf_repo, extra=list(a.extra),
                                         hub_data=(a.hub_data or "").replace("{encoder}", enc)
                                         or None)
        print(f"\n=== {n}: launching on {sess}", flush=True)
        relaunches = 0

        def try_launch() -> bool:
            # A VM whose setup times out (pip, auth, upload) is released and
            # counted as not started, so the relaunch path below retries it
            # instead of the whole queue dying with the VM still billing.
            try:
                return cmd_launch(launch_args) == 0
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                print(f"{n}: launch failed ({type(exc).__name__}); releasing {sess}", flush=True)
                release(sess, check=False)
                return False
        started = try_launch()
        state = None
        while True:
            if not started:
                lost = True
            else:
                time.sleep(a.poll * 60)
                st, src = _read_status(argparse.Namespace(session=None, hf_repo=a.hf_repo), n)
                state = (st or {}).get("state")
                if state in TERMINAL:
                    print(f"{n}: {state} at step {st['step']}/{st['total_steps']}, best "
                          f"{st.get('best')}" + (f" ({st['reason']})" if st.get("reason") else ""),
                          flush=True)
                    break
                alive = sess in colab("sessions", check=False, quiet=True, timeout=120).stdout
                stale = bool(st) and time.time() - st.get("heartbeat", 0) > STALE_MINUTES * 60
                if alive and st and state in ("training", "evaluating") and ensure_holder(
                        sess, f"{VM_RUNS}/{n}"):
                    print(f"{n}: holder re-attached", flush=True)
                lost = not alive or stale
                if not lost:
                    continue
                print(f"{n}: VM {'gone' if not alive else 'stale'} at step "
                      f"{(st or {}).get('step', '?')}", flush=True)
            if relaunches >= a.max_relaunches:
                print(f"{n}: {a.max_relaunches} relaunches spent; leaving it for a person",
                      flush=True)
                state = "abandoned"
                break
            relaunches += 1
            print(f"{n}: relaunching from the hub's latest.pt ({relaunches}/{a.max_relaunches})",
                  flush=True)
            _kill_holder(sess)
            release(sess, check=False, quiet=True)
            started = try_launch()
        outcome[n] = state
        _kill_holder(sess)
        release(sess, check=False, quiet=True)
        print(f"{n}: released {sess}", flush=True)
        if state == "stopped":
            print("queue ends: the run was stopped by request", flush=True)
            break
    print("\nqueue finished: " + ", ".join(f"{k} {v}" for k, v in outcome.items()), flush=True)
    return 0 if all(v == "done" for v in outcome.values()) else 1


# ── post-training jobs on a VM ──────────────────────────────────────
EVAL_DATA = ["benchmarks", "crossner", "fewnerd", "fewrel", "litbank", "prepared/propbank-full",
             "ud-english-ewt", "wikidata", "re-docred/train_revised.json",
             "re-docred/dev_revised.json", "re-docred/test_revised.json",
             "re-docred/rel_info_desc.json", "re-docred/rel_info.json",
             "prepared/kniv-deberta-cascade/srl_train.json",
             "prepared/kniv-deberta-cascade/srl_dev.json",
             "prepared/kniv-deberta-cascade/srl_test.json", "trex/property_counts.json",
             "gum/repo/dep", "v6-eval/m3_negation.json", "v6-eval/m4_business.json"]

POST_PIP = ["conllu>=4.5", "pandas"]     # seqeval no longer builds on Colab; v6 does not use it
SGD_REVISION = "a8029ad8c12e13cdbfefc2f649e245fa135bc98a"
POST_JOBS = {
    "srlft": "python -m v6.train.srl_finetune --run {run} --out-run {run}-srlft --data full",
    "hft": "python -m v6.train.head_finetune --run {run}-srlft --out-run {run}-ft",
    # the v7 teachers' heads: predicate-aware SRL roles + MLP predicates, then a BiLSTM NER
    # (eval-run = the base name of the outputs: {ev}-srlc, {ev}-hft)
    "srlc": "python -m v6.train.srl_finetune --run {run} --out-run {ev}-srlc --pred-hidden 512 --role-ctx 384",
    "hftl": "python -m v6.train.head_finetune --run {ev}-srlc --out-run {ev}-hft --stages tag,ner,dep"
            " --ner-lstm 256 --ner-source gold --ner-train 100000",
    "gold": "python -m v6.train.gold_eval --runs {ev} --benchmarks {bench}",
    "zs": "python -m v6.train.zs_protocol --runs {ev}",
    "span": "python -m v6.train.span_eval --runs {ev} --describe --calibrate-on crossner_politics",
    "rb": "python -m v6.train.rel_breakdown --runs {ev}",
    "err": "python -m v6.train.error_analysis --run {ev} --part relations --out /content/err-{ev}.json",
    "kd": "python -m v6.train.kd_teacher dump --run {ev} --upload",
    "st": "python -m v6.train.student_targets dump --run {ev} --release release/{ev} --shard {bench} --upload",
    # type-variety span targets (student_targets types)
    "stt": "python -m v6.train.student_targets dump --run {ev} --release release/{ev} --shard {bench}"
           " --windows data/v6-corpus/student_windows_types.jsonl --name student-targets-types --upload",
    # the teacher-corpus caches from the run's hubdata manifest, then the head fine-tune
    "attr": "python -m v6.train.hubdata pull --manifest manifest-{ev}.json --match knowledge-teacher"
            " && python -m v6.train.attr_finetune --run {ev}",
    # plan r4 V1: the fact verifier over a finished run (data/v6-corpus/verifier_v1.json)
    "ver": "python -m v6.train.verifier train --run {ev} --out-run {ev}-ver1 --upload",
    # plan r4 review step 3: V1c, both judges, hedge kinds, long windows (data/v6-corpus/verifier_v1c.json)
    "ver1c": "python -m v6.train.verifier train --run {ev} --out-run {ev}-ver1c --data verifier_v1c.json --upload",
    # plan r4 D: the DeBERTa teacher's V1c-form verifier; half the batch for DeBERTa's disentangled attention
    "ver1cd": "python -m v6.train.verifier train --run {ev} --out-run {ev}-ver1c --data verifier_v1c.json --batch 16 --upload",
    # plan r4 V2: the shared-pass verifier on V1c's data; the probe runs the longest batches first and stops
    "ver2probe": "python -m v6.train.verifier2 train --run {ev} --out-run {ev}-ver2probe --probe 40",
    "ver2": "python -m v6.train.verifier2 train --run {ev} --out-run {ev}-ver2 --upload",
    # plan r4 V3: the list verifier; prep writes the extractor's lists with V1c's probabilities (uploaded),
    # the probe runs the longest batches first, the pilot reads the uploaded lists
    "ver3prep": "python -m v6.train.verifier3 prep --run {ev} --limit 1 > /content/prep-warm.log 2>&1;"
                " for k in 0 1 2 3; do python -m v6.train.verifier3 prep --run {ev} --shard $k --shards 4"
                " > /content/prep-$k.log 2>&1 & done; wait; tail -n 2 /content/prep-*.log;"
                " python -m v6.train.verifier3 prep --run {ev} --out-run {ev}-ver3 --shards 4 --merge --upload",
    "ver3probe": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3 --probe 40",
    "ver3": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3 --upload",
    # plan r4 readiness C: the full V3 run, V1c's data plus the judged news training texts, the pilot's lists
    "ver3f": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3f --data verifier_v3full.json"
             " --lists-run {ev}-ver3 --candidates 760000 --upload",
    # plan r4 decision 17: the DeBERTa teacher's V3-form verifier, V3f's data and settings, its own lists and V1c-form soft targets
    "ver3dprep": "python -m v6.train.verifier3 prep --run {ev} --data verifier_v3full.json --limit 1 > /content/prep-warm.log 2>&1;"
                 " for k in 0 1 2 3; do python -m v6.train.verifier3 prep --run {ev} --data verifier_v3full.json --shard $k --shards 4"
                 " > /content/prep-$k.log 2>&1 & done; wait; tail -n 2 /content/prep-*.log;"
                 " python -m v6.train.verifier3 prep --run {ev} --data verifier_v3full.json --out-run {ev}-ver3f --shards 4 --merge --upload",
    "ver3dprobe": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3f --data verifier_v3full.json --probe 40",
    # DeBERTa: four prep processes do not fit on 40 GB (each held ~20 GiB); two with a smaller queue,
    # any shard that still fails rerun alone, then the probe and the full run at batch 16
    "ver3dprep2": "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;"
                  " python -m v6.train.verifier3 prep --run {ev} --data verifier_v3full.json --limit 1 > /content/prep-warm.log 2>&1;"
                  " for k in 0 1; do python -m v6.train.verifier3 prep --run {ev} --data verifier_v3full.json --shard $k --shards 2"
                  " --queue 1024 > /content/prep-$k.log 2>&1 & done; wait;"
                  " for k in 0 1; do [ -f data/v6-corpus/verifier_v3_lists-{ev}.part$k.json ] || python -m v6.train.verifier3 prep"
                  " --run {ev} --data verifier_v3full.json --shard $k --shards 2 --queue 1024 > /content/prep-$k-retry.log 2>&1; done;"
                  " tail -n 2 /content/prep-*.log;"
                  " python -m v6.train.verifier3 prep --run {ev} --data verifier_v3full.json --out-run {ev}-ver3f --shards 2 --merge --upload",
    "ver3dprobe16": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3f --data verifier_v3full.json --probe 40 --batch 16",
    "ver3fd": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3f --data verifier_v3full.json"
              " --candidates 760000 --upload",
    "ver3fd16": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3f --data verifier_v3full.json"
                " --candidates 760000 --batch 16 --upload",
    # DeBERTa lists, third form: two shards on half the memory each (a record that does not fit splits its
    # schema), resume points every 2,000 records, a sequential retry that resumes any shard that stopped
    "ver3dprep3": "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;"
                  " python -m v6.train.verifier3 prep --run {ev} --data verifier_v3full.json --limit 1 > /content/prep-warm.log 2>&1;"
                  " for k in 0 1; do python -m v6.train.verifier3 prep --run {ev} --data verifier_v3full.json --shard $k --shards 2"
                  " --queue 1024 --mem-fraction 0.48 > /content/prep-$k.log 2>&1 & done; wait;"
                  " for t in 1 2; do for k in 0 1; do [ -f data/v6-corpus/verifier_v3_lists-{ev}.part$k.json ] || python -m"
                  " v6.train.verifier3 prep --run {ev} --data verifier_v3full.json --shard $k --shards 2 --queue 1024"
                  " > /content/prep-$k-retry$t.log 2>&1; done; done;"
                  " grep -hE 'prep done|skipped|Error' /content/prep-*.log | cut -c1-400;"
                  " python -m v6.train.verifier3 prep --run {ev} --data verifier_v3full.json --out-run {ev}-ver3f --shards 2 --merge --upload",
    # v8 tiny student's V3-form verifier: V3f's data, lists and settings on the student's frozen base, a fresh
    # adapter and head (a student has no V1c-form verifier to start from)
    "ver3s": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3s --data verifier_v3full.json"
             " --lists-from ultrabert-380m-v8p3-d123 --lists-run ultrabert-380m-v8p3-d123-ver3 --warm none"
             " --candidates 760000 --upload",
    # the student verifier, second try: the adapter started from the student's relation adapter (V1's start),
    # at V3f's learning rates and at 4x them (a fresh head; ver3s plateaued at 0.756)
    "ver3s2": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3sr --data verifier_v3full.json"
              " --lists-from ultrabert-380m-v8p3-d123 --lists-run ultrabert-380m-v8p3-d123-ver3 --warm rel"
              " --candidates 760000 --upload;"
              " python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3sr4 --data verifier_v3full.json"
              " --lists-from ultrabert-380m-v8p3-d123 --lists-run ultrabert-380m-v8p3-d123-ver3 --warm rel"
              " --lr 2e-4 --head-lr 8e-4 --candidates 760000 --upload",
    # the student verifier, third try: distillation. Both teachers' V3f verifiers score every training
    # candidate (labelled and the lists' members) into {ev}-ver3kd; the student trains on their mean
    # probabilities (kd: share of the labelled loss), at ver3sr4's start and learning rates
    "ver3kd": "python -m v6.train.verifier3 teach --run ultrabert-380m-v8p3-d123 --teacher-ver ultrabert-380m-v8p3-d123-ver3f"
              " --data verifier_v3full.json --lists-from ultrabert-380m-v8p3-d123 --lists-run ultrabert-380m-v8p3-d123-ver3"
              " --batch 16 --out-run {ev}-ver3kd --upload &&"
              " python -m v6.train.verifier3 teach --run deberta-v3-large-v8p3-d123 --teacher-ver deberta-v3-large-v8p3-d123-ver3f"
              " --data verifier_v3full.json --lists-from ultrabert-380m-v8p3-d123 --lists-run ultrabert-380m-v8p3-d123-ver3"
              " --batch 16 --out-run {ev}-ver3kd --upload &&"
              " python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3kd --data verifier_v3full.json"
              " --lists-from ultrabert-380m-v8p3-d123 --lists-run ultrabert-380m-v8p3-d123-ver3 --warm rel"
              " --lr 2e-4 --head-lr 8e-4 --teacher-soft ultrabert-380m-v8p3-d123-ver3f,deberta-v3-large-v8p3-d123-ver3f"
              " --kd 0.5 --soft-weight 1.0 --candidates 760000 --upload;"
              " python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3kd8 --teach-run {ev}-ver3kd"
              " --data verifier_v3full.json --lists-from ultrabert-380m-v8p3-d123 --lists-run ultrabert-380m-v8p3-d123-ver3"
              " --warm rel --lr 2e-4 --head-lr 8e-4 --teacher-soft ultrabert-380m-v8p3-d123-ver3f,deberta-v3-large-v8p3-d123-ver3f"
              " --kd 0.8 --soft-weight 1.0 --candidates 1500000 --upload",
    # the student verifier, fourth try: the full form (a copy of the student's encoder whose transformer layers
    # train, embeddings and pooling shared; ver3kd8 at 0.816 / 0.729 was the frozen form's ceiling), at two
    # encoder learning rates
    "ver3ff": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3ff --data verifier_v3full.json --lists-from ultrabert-380m-v8p3-d123 --lists-run ultrabert-380m-v8p3-d123-ver3 --warm rel --lr 2e-4 --head-lr 8e-4 --teacher-soft ultrabert-380m-v8p3-d123-ver3f,deberta-v3-large-v8p3-d123-ver3f --teach-run {ev}-ver3kd --kd 0.8 --soft-weight 1.0 --candidates 1500000 --full --enc-lr 5e-5 --upload;"
              " python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3ff1 --data verifier_v3full.json --lists-from ultrabert-380m-v8p3-d123 --lists-run ultrabert-380m-v8p3-d123-ver3 --warm rel --lr 2e-4 --head-lr 8e-4 --teacher-soft ultrabert-380m-v8p3-d123-ver3f,deberta-v3-large-v8p3-d123-ver3f --teach-run {ev}-ver3kd --kd 0.8 --soft-weight 1.0 --candidates 1500000 --full --enc-lr 1e-4 --upload",
    # the student verifier on the student's own candidates: the tiny's relation pass builds the lists (its
    # -ver3ff1 routes them as deployed: 3.4x UltraBERT's per record, mostly false), both teachers' V3f score them,
    # and the full form trains on them (on 80 judged dev texts -ver3ff1 kept 0.47 GPT-6 precision at 0.6)
    # teacher upgrade T2 (docs/kniv-v8-teacher-upgrade-plan.md): UltraBERT's V3f retrained on both teachers'
    # V3f mean probabilities (the files job ver3kd wrote over UltraBERT's lists) in place of V1c's, with a
    # conversation slice in every reading; learning rates 1x, 2x, 4x of V3f's at 300k candidates each
    "ver3gsweep": " ; ".join(
        f"python -m v6.train.verifier3 train --run {{ev}} --out-run {{ev}}-ver3g{m}x  --data verifier_v3full.json --lists-run {{ev}}-ver3 --teach-run ettin-17m-s-v8f3t-ver3kd --teacher-soft ultrabert-380m-v8p3-d123-ver3f,deberta-v3-large-v8p3-d123-ver3f --kd 0.8 --soft-weight 1.0 --held-conv 300"
        f" --lr {5e-5 * m:g} --head-lr {2e-4 * m:g} --candidates 300000 --eval-every 50000 --upload"
        for m in (1, 2, 4)),
    # the full run at the sweep's rate (4x: at 300k candidates 0.915 / 0.870 / conversations 0.923, against
    # 1x 0.910 / 0.858 / 0.918 and 2x 0.915 / 0.863 / 0.920), V3f's length
    "ver3g": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3g  --data verifier_v3full.json --lists-run {ev}-ver3 --teach-run ettin-17m-s-v8f3t-ver3kd --teacher-soft ultrabert-380m-v8p3-d123-ver3f,deberta-v3-large-v8p3-d123-ver3f --kd 0.8 --soft-weight 1.0 --held-conv 300"
             " --lr 2e-4 --head-lr 8e-4 --candidates 760000 --upload",
    # T2 for DeBERTa: both teachers' V3f score DeBERTa's own lists, then its V3f retrains on their mean at
    # UltraBERT's swept 4x rates (no sweep of its own: the GPU budget), batch 16 as its V3f
    "ver3gd": "python -m v6.train.verifier3 teach --run ultrabert-380m-v8p3-d123 --teacher-ver ultrabert-380m-v8p3-d123-ver3f"
              " --data verifier_v3full.json --lists-from {ev} --lists-run {ev}-ver3f --batch 16 --out-run {ev}-ver3g --upload &&"
              " python -m v6.train.verifier3 teach --run {ev} --teacher-ver {ev}-ver3f"
              " --data verifier_v3full.json --lists-from {ev} --lists-run {ev}-ver3f --batch 16 --out-run {ev}-ver3g --upload &&"
              " python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3g --data verifier_v3full.json"
              " --lists-run {ev}-ver3f --teach-run {ev}-ver3g"
              " --teacher-soft ultrabert-380m-v8p3-d123-ver3f,{ev}-ver3f --kd 0.8 --soft-weight 1.0 --held-conv 300"
              " --lr 2e-4 --head-lr 8e-4 --candidates 760000 --batch 16 --upload",
    "ver3own": "python -m v6.train.verifier3 prep --run {ev} --route-ver {ev}-ver3ff1 --data verifier_v3full.json"
               " --out-run {ev}-ver3own --upload &&"
               " python -m v6.train.verifier3 teach --run ultrabert-380m-v8p3-d123 --teacher-ver ultrabert-380m-v8p3-d123-ver3f"
               " --data verifier_v3full.json --lists-from {ev} --lists-run {ev}-ver3own --batch 16 --out-run {ev}-ver3own --upload &&"
               " python -m v6.train.verifier3 teach --run deberta-v3-large-v8p3-d123 --teacher-ver deberta-v3-large-v8p3-d123-ver3f"
               " --data verifier_v3full.json --lists-from {ev} --lists-run {ev}-ver3own --batch 16 --out-run {ev}-ver3own --upload &&"
               " python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3own --data verifier_v3full.json"
               " --lists-from {ev} --lists-run {ev}-ver3own --teach-run {ev}-ver3own --warm rel --lr 2e-4 --head-lr 8e-4"
               " --teacher-soft ultrabert-380m-v8p3-d123-ver3f,deberta-v3-large-v8p3-d123-ver3f --kd 0.8 --soft-weight 1.0"
               " --candidates 2000000 --full --enc-lr 1e-4 --upload",
    # teacher upgrade T5: both teachers' final V3g verifiers score the tiny's own lists (-ver3own's), the
    # soft targets a V3g-taught tiny verifier would train on (files in {ev}-ver3owng)
    "ver3teachg": "python -m v6.train.verifier3 teach --run ultrabert-380m-v8p3-d123 --teacher-ver ultrabert-380m-v8p3-d123-ver3g"
                  " --data verifier_v3full.json --lists-from {ev} --lists-run {ev}-ver3own --batch 16 --out-run {ev}-ver3owng --upload &&"
                  " python -m v6.train.verifier3 teach --run deberta-v3-large-v8p3-d123 --teacher-ver deberta-v3-large-v8p3-d123-ver3g"
                  " --data verifier_v3full.json --lists-from {ev} --lists-run {ev}-ver3own --batch 16 --out-run {ev}-ver3owng --upload",
    # T5: the tiny's own-candidate verifier retrained as -ver3own, on the teachers' V3g soft targets
    # (ver3teachg's files) in place of V3f's
    "ver3owng": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3owng --data verifier_v3full.json"
                " --lists-from {ev} --lists-run {ev}-ver3own --teach-run {ev}-ver3owng --warm rel --lr 2e-4 --head-lr 8e-4"
                " --teacher-soft ultrabert-380m-v8p3-d123-ver3g,deberta-v3-large-v8p3-d123-ver3g --kd 0.8 --soft-weight 1.0"
                " --candidates 2000000 --full --enc-lr 1e-4 --upload",
    # the tiny's own-candidate verifier again, conversations 3x and negation weighted 4 (M3: first-person
    # turns and negated facts), read on a held conversation slice too; lists and teacher files from -ver3own
    "ver3conv": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3conv --data verifier_v3full.json"
                " --lists-from {ev} --lists-run {ev}-ver3own --teach-run {ev}-ver3own --warm rel --lr 2e-4 --head-lr 8e-4"
                " --teacher-soft ultrabert-380m-v8p3-d123-ver3f,deberta-v3-large-v8p3-d123-ver3f --kd 0.8 --soft-weight 1.0"
                " --candidates 2000000 --full --enc-lr 1e-4 --conv-repeat 3 --neg-weight 4 --held-conv 300 --upload",
    # plan r4 stage 6: v8 teacher labels, probe on both teachers: one process on a spread of each set, then two
    # processes side by side (throughput and memory decide the processes per VM and the VMs)
    "tlprobe": "for R in ultrabert-380m-v8p3-d123 deberta-v3-large-v8p3-d123; do"
               " python -m v6.train.teacher_labels dump --run $R --set student --shard 0/390 --name tl-probe 2>&1 | grep -E '^  [0-9]|wrote|Error' | tail -3;"
               " python -m v6.train.teacher_labels dump --run $R --set s4 --shard 0/75 --name tl-probe 2>&1 | grep -E '^  [0-9]|Error' | tail -1;"
               " python -m v6.train.teacher_labels dump --run $R --set news --shard 0/34 --name tl-probe 2>&1 | grep -E '^  [0-9]|Error' | tail -1;"
               " for k in 1 2; do python -m v6.train.teacher_labels dump --run $R --set student --shard $k/390 --name tl-probe"
               " > /content/tl-$k.log 2>&1 & done; wait; tail -n 2 /content/tl-1.log /content/tl-2.log | grep -E '^  [0-9]|Error'; done",
    # the full teacher labels (probe 2026-11-17): UltraBERT three processes, DeBERTa two on half the memory each
    "tlu": "PYTHON=python bash v6/train/teacher_labels.sh {ev} 3 24 0.32",
    "tld": "PYTHON=python bash v6/train/teacher_labels.sh {ev} 2 24 0.48",
    # teacher upgrade T5: the stored labels through each teacher's V3g (verifier passes and the plain pass only)
    "tlru": "PYTHON=python bash v6/train/teacher_labels_rescore.sh {ev} {ev}-ver3g 3 24 0.32",
    "tlrd": "PYTHON=python bash v6/train/teacher_labels_rescore.sh {ev} {ev}-ver3g 2 24 0.48",
    # the XL fix readings: DeBERTa's graft d123t and UltraBERT at span_boost 1.5, four groups side by side
    "xlfix": "PYTHON=python bash v6/train/xlfix_vm.sh",
    # v8 knowledge stage for a v7.1 student (the tiny's -v8f3 recipe; v6/train/v8_student.sh), run {ev} on
    # encoder {bench} (vast post --eval-run RUN --benchmarks ENCODER), caches pulled from the data repo
    "v8stu": "PYTHON=python bash v6/train/v8_student.sh train {ev} {bench}",
    # the same with the label encoder and adapter frozen too (they embed the relation descriptions): for a student
    # whose v7.1 zero-shot transfer the trained label path loses (the small); caches of run {run}
    "v8stu-lf": "PYTHON=python FREEZE=label_enc.,label_lora.,span.,mix.ent_span. MANIFEST={run} bash v6/train/v8_student.sh train {ev} {bench}",
    # v8 student verifier, the tiny's final form in one chain (run {ev} = the student's -v8f3t graft, batch {bench}):
    # 1. a routing verifier, full form, on UltraBERT d123's lists with the teachers' V3f probabilities on them (the
    #    tiny's -ver3kd files: they do not depend on the student); 2. the student's own lists, routed by it; 3. both
    #    teachers' V3g verifiers over those lists; 4. the final verifier on its own candidates and the V3g targets
    "v3stu": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3ff1 --data verifier_v3full.json"
             " --lists-from ultrabert-380m-v8p3-d123 --lists-run ultrabert-380m-v8p3-d123-ver3 --warm rel --lr 2e-4 --head-lr 8e-4"
             " --teacher-soft ultrabert-380m-v8p3-d123-ver3f,deberta-v3-large-v8p3-d123-ver3f --teach-run ettin-17m-s-v8f3t-ver3kd"
             " --kd 0.8 --soft-weight 1.0 --candidates 1500000 --full --enc-lr 1e-4 --batch {bench} --upload &&"
             " python -m v6.train.verifier3 prep --run {ev} --route-ver {ev}-ver3ff1 --data verifier_v3full.json"
             " --out-run {ev}-ver3own --upload &&"
             " python -m v6.train.verifier3 teach --run ultrabert-380m-v8p3-d123 --teacher-ver ultrabert-380m-v8p3-d123-ver3g"
             " --data verifier_v3full.json --lists-from {ev} --lists-run {ev}-ver3own --batch 16 --out-run {ev}-ver3owng --upload &&"
             " python -m v6.train.verifier3 teach --run deberta-v3-large-v8p3-d123 --teacher-ver deberta-v3-large-v8p3-d123-ver3g"
             " --data verifier_v3full.json --lists-from {ev} --lists-run {ev}-ver3own --batch 16 --out-run {ev}-ver3owng --upload &&"
             " python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3owng --data verifier_v3full.json"
             " --lists-from {ev} --lists-run {ev}-ver3own --teach-run {ev}-ver3owng --warm rel --lr 2e-4 --head-lr 8e-4"
             " --teacher-soft ultrabert-380m-v8p3-d123-ver3g,deberta-v3-large-v8p3-d123-ver3g --kd 0.8 --soft-weight 1.0"
             " --candidates 2000000 --full --enc-lr 1e-4 --batch {bench} --upload",
    # W5t: a student's -ver3owng recipe (the v3stu job's last step) on verifier_v3biz.json (v3full + the template
    # business conversations, v6/bizconv_tpl.py), their labels at full weight, seen twice per epoch; {bench}: batch
    "v3biz": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3biz --data verifier_v3biz.json"
             " --lists-from {ev} --lists-run {ev}-ver3own --teach-run {ev}-ver3owng --warm rel --lr 2e-4 --head-lr 8e-4"
             " --teacher-soft ultrabert-380m-v8p3-d123-ver3g,deberta-v3-large-v8p3-d123-ver3g --kd 0.8 --soft-weight 1.0"
             " --candidates 2000000 --full --enc-lr 1e-4 --batch {bench} --nosoft-full --repeat-prefix w5t: --repeat-n 2"
             " --upload",
    # the tiny's -ver3own recipe (V3f teachers, its own lists and teach files) on the same data
    "v3biztiny": "python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3biz --data verifier_v3biz.json"
                 " --lists-from {ev} --lists-run {ev}-ver3own --teach-run {ev}-ver3own --warm rel --lr 2e-4 --head-lr 8e-4"
                 " --teacher-soft ultrabert-380m-v8p3-d123-ver3f,deberta-v3-large-v8p3-d123-ver3f --kd 0.8 --soft-weight 1.0"
                 " --candidates 2000000 --full --enc-lr 1e-4 --batch {bench} --nosoft-full --repeat-prefix w5t: --repeat-n 2"
                 " --upload",
    # W5t gate: a student with its -ver3biz verifier, speaker facts through it (KNIV_VER_SPEAKERS=verifier), the
    # article trim: M1 (500 short texts, verified down to p 0.05), CoNLL04 end to end, M3 hand set at 0.6; outputs
    # as {ev}/bizgate-outputs.tar.gz ({bench}: extra environment, e.g. KNIV_DROP_PROFORMS=0)
    "bizgate": "export {bench}; export KNIV_TRIM_DET=1 KNIV_VERIFIER={ev}-ver3biz KNIV_VER_SPEAKERS=verifier;"
               " touch /content/bizgate.start;"
               " KNIV_VER_THRESHOLD=0.05 python -m v6.eval.m1_precision predict --run {ev} --short 500 --configs ver --tag=-bizgate &&"
               " KNIV_VER_THRESHOLD=0.05 python -m v6.eval.m1_precision predict --run {ev} --set conll04 --configs ver --tag=-c4bizgate &&"
               " KNIV_VER_THRESHOLD=0.6 python -m v6.eval.m3_negation predict --run {ev} --set hand --device cuda &&"
               " find v6/runs -type f -newer /content/bizgate.start ! -name '*.pt' > /content/bizgate-files.txt &&"
               " tar czf /content/bizgate-outputs.tar.gz -T /content/bizgate-files.txt &&"
               " python -c \"import os; from huggingface_hub import HfApi; HfApi(token=os.environ['HF_TOKEN']).upload_file("
               "path_or_fileobj='/content/bizgate-outputs.tar.gz', path_in_repo='{ev}/bizgate-outputs.tar.gz',"
               " repo_id='dragonscale-ai/kniv-v6-runs'); print('uploaded bizgate outputs')\"",
    # a v8 student's release-gate predictions (v6/train/gate_vm.sh): run {ev}, its -ver3owng verifier, v7.1 run {bench}
    "gate": "PYTHON=python bash v6/train/gate_vm.sh {ev} {ev}-ver3owng {bench}",
    # M3 (hand set) and M4 for the three v7.1 students as they shipped (no verifier, no article trim): the baselines
    # of the v8 students' gates; outputs as {ev}/base34-outputs.tar.gz
    "base34": "touch /content/b34.start; for B in ettin-32m-s30-coref ettin-68m-s30-coref modernbert-base-nerkd; do"
              " python -m v6.eval.m3_negation predict --run $B --set hand --device cuda;"
              " python -m v6.eval.m4_business score --run $B --device cuda; done;"
              " find v6/runs -type f -newer /content/b34.start > /content/b34-files.txt;"
              " tar czf /content/b34.tar.gz -T /content/b34-files.txt;"
              " python -c \"import os; from huggingface_hub import HfApi; HfApi(token=os.environ['HF_TOKEN']).upload_file("
              "path_or_fileobj='/content/b34.tar.gz', path_in_repo='{ev}/base34-outputs.tar.gz', repo_id='dragonscale-ai/kniv-v6-runs'); print('uploaded base34')\"",
    # M1 again with pro-form-only entities dropped (drop_proforms), the v8 run {ev} with its verifier: the rule's effect
    "gatepro": "KNIV_DROP_PROFORMS=1 KNIV_TRIM_DET=1 KNIV_VERIFIER={ev}-ver3owng KNIV_VER_THRESHOLD=0.05 python -m v6.eval.m1_precision"
               " predict --run {ev} --short 500 --configs ver --tag=-gatepro && python -c \"import os; from huggingface_hub import HfApi;"
               " HfApi(token=os.environ['HF_TOKEN']).upload_file(path_or_fileobj='v6/runs/m1-precision/preds-{ev}-gatepro.pkl',"
               " path_in_repo='{ev}/preds-gatepro.pkl', repo_id='dragonscale-ai/kniv-v6-runs'); print('uploaded gatepro')\"",
    # M1 for run {ev} under the settings in {bench} (environment assignments, e.g. KNIV_VER_FLOOR=1.5), the v8
    # release's settings otherwise (article trim, its -ver3owng verifier down to p 0.05); predictions as
    # {ev}/preds-{run}.pkl on the runs repo
    "m1var": "export {bench}; KNIV_TRIM_DET=1 KNIV_VERIFIER=${{KNIV_VERIFIER:-{ev}-ver3owng}} KNIV_VER_THRESHOLD=0.05 python -m"
             " v6.eval.m1_precision predict --run {ev} --short 500 --configs ver --tag=-{run} && python -c \"import os;"
             " from huggingface_hub import HfApi; HfApi(token=os.environ['HF_TOKEN']).upload_file(path_or_fileobj="
             "'v6/runs/m1-precision/preds-{ev}-{run}.pkl', path_in_repo='{ev}/preds-{run}.pkl', repo_id='dragonscale-ai/kniv-v6-runs');"
             " print('uploaded {run}')\"",
    # typed entities, learned against flat type prior (the v7.1 medium and large releases' setting), paired
    "spanflat": "python -m v6.eval.span_runs --runs ettin-68m-v8f3t,ettin-68m-v8f3tf;"
                " python -m v6.eval.span_runs --runs modernbert-base-v8f3t,modernbert-base-v8f3tf",
    "gatethr": "PYTHON=python GATE_ONLY=thr bash v6/train/gate_vm.sh {ev} {ev}-ver3owng {bench}",
    # the XL release fix (2026-11-23): the stage 4 windows and the news training texts relabelled with the teachers
    # as released (their entity step reads those texts end to end): UltraBERT at span_boost 1.5 (its calibration),
    # DeBERTa's span-head graft with v8b's route; two shard processes at 0.45 of the GPU each
    # (four at 0.2 ran out of memory on the stage 4 windows); set teacher-labels-v8g-fix
    "tlfix": "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;"
             " for T in 'ultrabert-380m-v8p3-d123 ultrabert-380m-v8p3-d123-ver3g auto'"
             " 'deberta-v3-large-v8p3-d123t-span deberta-v3-large-v8p3-d123-ver3g deberta-v3-large-v8b'; do set -- $T;"
             " python -m v6.train.teacher_labels dump --run $1 --ver $2 --route $3 --set s4 --shard 0/8 --limit 1"
             " --name tl-warm > /content/tl-warm.log 2>&1;"
             " for k in 0 1 2 3 4 5 6 7; do python -m v6.train.teacher_labels dump --run $1 --ver $2 --route $3 --set s4"
             " --shard $k/8 --name teacher-labels-v8g-fix --upload --skip-done --mem-fraction 0.45 > /content/tl-$1-s4-$k.log 2>&1 &"
             " if [ $((k % 2)) = 1 ]; then wait; fi; done; wait;"
             " for k in 0 1; do python -m v6.train.teacher_labels dump --run $1 --ver $2 --route $3 --set news --shard $k/2"
             " --name teacher-labels-v8g-fix --upload --skip-done --mem-fraction 0.45 > /content/tl-$1-news-$k.log 2>&1 & done; wait;"
             " grep -hE 'uploaded|Error|Traceback' /content/tl-$1-*.log | cut -c1-200; done",
    # the probe at batch 16 with at most 7,000 padded subwords per batch, then the full run only if its peak is under 34 GiB
    "ver3fd16t": "python -c \"import json,sys; d=json.load(open('data/v6-corpus/verifier_v3_lists-{ev}.json'));"
                 " n=len(d['extra']); print('lists', n, 'records'); sys.exit(0 if n > 30000 else 1)\" &&"
                 " python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3f --data verifier_v3full.json --probe 60"
                 " --batch 16 --max-tokens 7000 2>&1 | tee /content/probe.log | grep -v '^step [0-9]* seen' &&"
                 " python -c \"import re,sys; m=re.search(r'probe done: .*peak ([0-9.]+) GiB', open('/content/probe.log').read());"
                 " print('probe peak', m and m.group(1)); sys.exit(0 if m and float(m.group(1)) <= 34 else 1)\" &&"
                 " python -m v6.train.verifier3 train --run {ev} --out-run {ev}-ver3f --data verifier_v3full.json"
                 " --candidates 760000 --batch 16 --max-tokens 7000 --upload",
}
POST_LINES = r"^  [0-9][0-9,]*/|^eval \d|^prep|^teach|^teachers|order check|done: best|probe done|training passes|best \(step|training examples|margins above|ERR |gum_coref|rel_offsets|wrote|uploaded|items in|macro F1|Few-NERD|held-out|dev before|\* best|Error|Traceback"

POST_START = r'''
import json, os, subprocess, sys
out = "{out}"
os.makedirs(out, exist_ok=True)
open(f"{{out}}/run.sh", "w").write({script!r}.replace("python -m ", sys.executable + " -m "))
json.dump({{"state": "running"}}, open(f"{{out}}/status.json", "w"))
subprocess.Popen(["bash", f"{{out}}/run.sh"], cwd="{repo}", start_new_session=True,
                 stdout=open(f"{{out}}/post.log", "w"), stderr=subprocess.STDOUT)
print("post jobs started")
'''


def eval_bundle() -> Path:
    """The evaluation and fine-tuning data the training bundle leaves out."""
    paths = [DATA_DIR / p for p in EVAL_DATA if (DATA_DIR / p).exists()]
    sig = hashlib.sha1("|".join(f"{p}:{sum(f.stat().st_size for f in ([p] if p.is_file() else p.rglob('*')) if f.is_file())}"
                                for p in paths).encode()).hexdigest()[:10]
    out = BUNDLE / f"evaldata-{sig}.tar.gz"
    if not out.exists():
        BUNDLE.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out, "w:gz") as t:
            for p in paths:
                t.add(p, arcname=str(p.relative_to(REPO)))
    return out


def cmd_post(a) -> int:
    """After a run: the SRL and linguistic head fine-tunes and the full gold
    evaluation on an A100, checkpoints uploaded as <run>-srlft / <run>-ft,
    the scorecard printed here; the VM is released at the end."""
    run = a.run_name
    jobs = [j for j in a.jobs.split(",") if j]
    bad = [j for j in jobs if j not in POST_JOBS]
    if bad:
        raise SystemExit(f"unknown post jobs {bad}; known: {', '.join(POST_JOBS)}")
    sess = a.session or f"kniv-v6-{run}-post"
    out = f"/content/post/{run}"
    prepare(sess, token=True)
    ev = eval_bundle()
    upload_big(sess, ev, f"/content/{ev.name}")
    r = vm_exec(sess, f"""
import subprocess, sys, tarfile
# The evaluations' own dependencies (UD and PropBank readers, span scoring).
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *{POST_PIP!r}],
                   capture_output=True, text=True)
if r.returncode:
    raise SystemExit("pip failed:\\n" + r.stderr[-2000:])
with tarfile.open("/content/{ev.name}") as t:
    t.extractall("{VM_REPO}", filter="data")
# The SGD dialogue-act benchmark reads the HF cache (gold.sgd_cls.SNAP): the
# parquet revision the corpus was collected from.
from huggingface_hub import snapshot_download
snapshot_download("google-research-datasets/schema_guided_dstc8", repo_type="dataset",
                  revision="{SGD_REVISION}", allow_patterns=["dialogues/test/*"])
import conllu
print("eval data unpacked")
""", timeout=900)
    # colab exec exits 0 even when the cell raises: trust only the marker.
    if "eval data unpacked" not in (r.stdout or ""):
        colab("stop", "-s", sess, check=False)
        raise SystemExit("post setup failed on the VM (VM released):\n" + (r.stdout or "")[-2000:]
                         + (r.stderr or "")[-2000:])
    lines = ["set -o pipefail", 'export HF_TOKEN="$(cat /content/.hf_token)"', "ok=1"]
    for j in jobs:
        cmd = POST_JOBS[j].format(run=run, ev=a.eval_run or f"{run}-ft", bench=a.benchmarks)
        lines.append(f'echo "=== {j} $(date +%H:%M)"; {cmd} || ok=0')
    lines.append(f'if [ $ok = 1 ]; then s=done; else s=failed; fi; '
                 f'echo "{{\\"state\\": \\"$s\\"}}" > {out}/status.json')
    vm_exec(sess, POST_START.format(out=out, repo=VM_REPO, script="\n".join(lines) + "\n"))
    ensure_holder(sess, out)
    print(f"{run}: post jobs {', '.join(jobs)} running on {sess}", flush=True)
    state = "running"
    with tempfile.TemporaryDirectory() as d:
        while state == "running":
            time.sleep(a.poll * 60)
            r = colab("download", "-s", sess, f"{out}/status.json", f"{d}/s.json",
                      check=False, quiet=True)
            if r.returncode == 0:
                state = json.loads(Path(f"{d}/s.json").read_text()).get("state", "running")
            elif sess not in colab("sessions", check=False, quiet=True).stdout:
                print(f"{sess} is gone; post jobs lost", flush=True)
                return 1
        local = RUNS_DIR / "post" / f"{run}.log"
        local.parent.mkdir(parents=True, exist_ok=True)
        colab("download", "-s", sess, f"{out}/post.log", str(local), check=False, quiet=True)
    if local.exists():
        import re
        for ln in local.read_text(errors="replace").splitlines():
            if ln.startswith("===") or re.search(POST_LINES, ln):
                print(ln[:240], flush=True)
    print(f"{run}: post jobs {state}; log {local}", flush=True)
    _kill_holder(sess)
    if not a.keep:
        colab("stop", "-s", sess, check=False)
    return 0 if state == "done" else 1


def cmd_orphans(a) -> int:
    """List VMs Colab has allocated that no local session tracks.

    Some may belong to other projects on the same account, or to the Colab web
    UI: this lists, it never stops anything. One of ours that the CLI dropped
    after an expired token bills until released from the Colab web UI
    (Runtime > Manage sessions)."""
    r = sh([_cli_python(), str(HOLDER), "--orphans"], quiet=True, timeout=120)
    lines = r.stdout.strip().splitlines()
    if lines:
        print("VMs on this account with no local session (may be another project's):")
        print("\n".join(f"  {l}" for l in lines))
    else:
        print("no untracked VMs")
    return 1 if lines else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("launch", "probe", "status", "stop", "checkpoint"):
        p = sub.add_parser(name)
        p.add_argument("--encoder", required=name in ("launch", "probe"),
                       choices=list(encoders.ENCODERS))
        p.add_argument("--hf-repo", default=HF_REPO,
                       help=f"checkpoint mirror (default {HF_REPO}); '' disables it")
        p.add_argument("--run-name", help="default: the encoder name; keys the VM, "
                       "output dir and HF prefix, so name every sweep run distinctly")
        p.add_argument("--session", help="reuse this Colab session instead of "
                       "kniv-v6-<run-name>")
        if name == "probe":
            p.add_argument("--steps", type=int, default=10)
            p.add_argument("--keep", action="store_true", help="leave the VM running")
        if name in ("launch", "probe"):
            p.add_argument("--hub-data", help="hubdata manifest (features/manifest-<run>.json "
                           "name): the VM downloads prepared data instead of building it")
            p.add_argument("extra", nargs=argparse.REMAINDER,
                           help="passed through to v6.train.loop, after --")
        if name == "stop":
            p.add_argument("--reason", default="requested from colab.py stop")
            p.add_argument("--release", action="store_true",
                           help="after the hub shows the run stopped, release the VM")
            p.add_argument("--timeout", type=float, default=30.0, help="minutes")
    s = sub.add_parser("sweep")
    s.add_argument("--encoder", required=True, choices=list(encoders.ENCODERS))
    s.add_argument("--lrs", required=True, help="comma-separated encoder learning rates")
    s.add_argument("--steps", type=int, default=400)
    s.add_argument("--eval-every", type=int, default=100)
    s.add_argument("--dev-limit", type=int, default=500)
    s.add_argument("--hf-repo", default="", help="mirror sweep runs to the hub (off by default)")
    s.add_argument("--session")
    s.add_argument("--keep", action="store_true", help="do not release the VM at the end")
    s.add_argument("--rerun", action="store_true", help="repeat rates already done")
    s.add_argument("--tag", default="",
                   help="suffix for run names and the results file, e.g. s1000 for a "
                        "longer-horizon check; without it, runs of the same rate collide")
    s.add_argument("--retries", type=int, default=2,
                   help="fresh VMs to allocate if Colab reclaims the current one")
    s.add_argument("extra", nargs=argparse.REMAINDER, help="passed to v6.train.loop, after --")
    sub.add_parser("orphans", help="VMs allocated on Colab that no local session tracks")
    q = sub.add_parser("queue", help="full runs one after another on one A100")
    q.add_argument("--encoders", default="deberta-v3-large,ettin-1b,ettin-400m")
    q.add_argument("--hf-repo", default=HF_REPO)
    q.add_argument("--poll", type=float, default=2.0, help="minutes between status checks")
    q.add_argument("--max-relaunches", type=int, default=3)
    q.add_argument("--hub-data", help="hubdata manifest; '{encoder}' in it is replaced by "
                   "each queued encoder's name")
    q.add_argument("--suffix", default="", help="run name = <encoder>-<suffix>; "
                   "without it a variant would resume the baseline's checkpoint")
    q.add_argument("extra", nargs=argparse.REMAINDER, help="passed to v6.train.loop, after --")
    pp = sub.add_parser("post", help="SRL + head fine-tunes and full gold eval of a "
                        "finished run, on an A100")
    pp.add_argument("--run-name", required=True)
    pp.add_argument("--jobs", default=",".join(POST_JOBS),
                    help=f"comma-separated, in order (default all: {','.join(POST_JOBS)})")
    pp.add_argument("--eval-run", help="the checkpoint the evaluations read (default <run>-ft, "
                    "what srlft + hft produce); the run itself after a knowledge-only pass")
    pp.add_argument("--benchmarks", default="ud,ner,srl,srl_full,cls,litbank,redocred",
                    help="gold_eval benchmarks for the gold job")
    pp.add_argument("--session")
    pp.add_argument("--poll", type=float, default=5.0, help="minutes between status checks")
    pp.add_argument("--keep", action="store_true", help="leave the VM running")
    w = sub.add_parser("watch")
    w.add_argument("runs", nargs="*", help="run names (default: the three encoders)")
    w.add_argument("--hf-repo", default=HF_REPO)
    w.add_argument("--interval", type=float, default=10.0, help="minutes between polls")
    w.add_argument("--once", action="store_true")
    w.add_argument("--relaunch", action="store_true",
                   help="restart a run whose VM died or went stale (spends compute units)")
    w.add_argument("--max-relaunches", type=int, default=3)
    w.add_argument("--relaunch-grace", type=float, default=40.0,
                   help="minutes after a relaunch before the run may be judged dead again")
    a = ap.parse_args()
    for k in ("run_name", "session", "extra"):
        if not hasattr(a, k):
            setattr(a, k, None if k != "extra" else [])
    if a.cmd in ("stop", "checkpoint") and not (a.run_name or a.encoder):
        ap.error("--run-name or --encoder is required")
    if getattr(a, "extra", None) and a.extra[:1] == ["--"]:
        a.extra = a.extra[1:]
    return {"launch": cmd_launch, "probe": cmd_probe, "status": cmd_status,
            "stop": cmd_stop, "checkpoint": cmd_checkpoint, "watch": cmd_watch,
            "sweep": cmd_sweep, "orphans": cmd_orphans, "queue": cmd_queue,
            "post": cmd_post}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
