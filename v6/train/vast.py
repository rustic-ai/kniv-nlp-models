"""Post jobs on a rented vast.ai GPU, for when Colab has none to give.

    python -m v6.train.vast post --run-name <run> --jobs <job>[,<job>] --eval-run <ev>
    python -m v6.train.vast ours                  # our instances (label kniv-v6-*) and what they cost
    python -m v6.train.vast stop --run-name <run> # destroy the run's instance

The same bundles, setup and POST_JOBS as ``colab post``: the committed code,
the corpus bundle and the evaluation data go up over ssh, the jobs run under
the VM's own shell (they outlive the ssh connection) and write
``status.json``, and the launcher polls it, fetches ``post.log`` and destroys
the instance. Every instance this launcher creates is labelled
``kniv-v6-<run>-post``; it touches no others. The HF token reaches the VM on
ssh's stdin into a 0600 file, never in a command line.

Needs the ``vastai`` CLI with its API key, and this machine's ssh key on the
vast.ai account (instances take the account's keys when they are created).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import time

from ..config import RUNS_DIR
from . import colab as C

OURS = C.OURS
KNOWN_HOSTS = RUNS_DIR / "vast" / "known_hosts"
IMAGE = "pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime"
# Offers worth renting: one GPU, a host that keeps its machines up, enough
# memory for the teacher passes (Colab's high-memory A100 has 83 GB), and a
# fast link for the half-gigabyte corpus bundle.
QUERY = ("num_gpus=1 reliability>=0.99 cpu_ram>=64 disk_space>={disk} inet_down>=500 "
         "inet_up>=200 cuda_vers>=12.8 rentable=true verified=true direct_port_count>=1")
# Colab preinstalls these and the code relies on some of them (DeBERTa's tokenizer
# conversion needs protobuf); the PyTorch image has none of them.
VAST_PIP = ["protobuf", "pyyaml", "datasets", "accelerate", "scipy", "scikit-learn", "pandas"]
GPUS = {"A100": "gpu_name in [A100_SXM4,A100_PCIE]", "H100": "gpu_name in [H100_SXM,H100_PCIE,H100_NVL]",
        "L40S": "gpu_name=L40S"}


def vast(*args: str, check: bool = True, timeout: float = 120) -> subprocess.CompletedProcess:
    return C.sh(["vastai", *args], check=check, timeout=timeout, quiet=True)


def vast_json(*args: str):
    r = vast(*args, "--raw")
    return json.loads(r.stdout)


def label(run: str) -> str:
    return f"{OURS}{run}-post"


def ours() -> list[dict]:
    return [i for i in vast_json("show", "instances") if (i.get("label") or "").startswith(OURS)]


def find(run: str) -> dict | None:
    return next((i for i in ours() if i.get("label") == label(run)), None)


def destroy(iid: int) -> None:
    vast("destroy", "instance", str(iid), "-y", check=False)
    for _ in range(12):
        if not any(i["id"] == iid for i in ours()):
            print(f"instance {iid} destroyed", flush=True)
            return
        time.sleep(10)
    print(f"instance {iid} still listed after destroy; check `vastai show instances`", flush=True)


class Box:
    """ssh / scp to one instance."""

    def __init__(self, iid: int):
        self.iid = iid
        url = vast("ssh-url", str(iid)).stdout.strip()
        m = re.match(r"ssh://(\w+)@([^:]+):(\d+)", url)
        if not m:
            raise SystemExit(f"no ssh url for instance {iid}: {url!r}")
        self.user, self.host, self.port = m.groups()
        KNOWN_HOSTS.parent.mkdir(parents=True, exist_ok=True)
        self.opts = ["-o", "StrictHostKeyChecking=accept-new", "-o", f"UserKnownHostsFile={KNOWN_HOSTS}",
                     "-o", "ServerAliveInterval=30", "-o", "ConnectTimeout=20", "-o", "BatchMode=yes"]

    def ssh(self, cmd: str, input: str | None = None, timeout: float = 600, check: bool = True):
        r = subprocess.run(["ssh", *self.opts, "-p", self.port, f"{self.user}@{self.host}", cmd],
                           input=input, capture_output=True, text=True, timeout=timeout)
        if check and r.returncode:
            raise SystemExit(f"ssh failed ({r.returncode}) on {cmd[:60]!r}:\n{C.redact(r.stderr[-2000:])}")
        return r

    def put(self, local, remote: str, timeout: float = 3600) -> None:
        for attempt in range(4):
            r = subprocess.run(["scp", *self.opts, "-P", self.port, str(local), f"{self.user}@{self.host}:{remote}"],
                               capture_output=True, text=True, timeout=timeout)
            if r.returncode == 0:
                return
            print(f"scp {local} failed (try {attempt + 1}): {r.stderr.strip()[-300:]}", flush=True)
            time.sleep(20)
        raise SystemExit(f"could not upload {local}")

    def get(self, remote: str, local) -> bool:
        r = subprocess.run(["scp", *self.opts, "-P", self.port, f"{self.user}@{self.host}:{remote}", str(local)],
                           capture_output=True, text=True, timeout=600)
        return r.returncode == 0

    def python(self, code: str, timeout: float = 1800) -> subprocess.CompletedProcess:
        """Run Python on the VM from stdin (nothing in the command line)."""
        return self.ssh("cd /content && python -", input=code, timeout=timeout, check=False)


def rent(a) -> int:
    """The cheapest acceptable offer; the next one if it does not come up."""
    q = f"{GPUS[a.gpu]} {QUERY.format(disk=a.disk)} dph_total<={a.max_dph}"
    if a.country:
        q += f" geolocation in [{a.country}]"
    offers = vast_json("search", "offers", q, "-o", "dph_total")
    if not offers:
        raise SystemExit(f"no {a.gpu} offers under ${a.max_dph}/h matching: {q}")
    for o in offers[:8]:
        print(f"renting offer {o['id']}: {o['gpu_name']} {o['gpu_ram'] / 1024:.0f} GB, "
              f"${o['dph_total']:.3f}/h, {o.get('geolocation')}, reliability {o.get('reliability2', 0):.3f}", flush=True)
        out = vast("create", "instance", str(o["id"]), "--image", IMAGE, "--disk", str(a.disk),
                   "--ssh", "--direct", "--label", label(a.run_name), "--cancel-unavail", "--raw", check=False)
        try:
            r = json.loads(out.stdout)
        except json.JSONDecodeError:        # --cancel-unavail answers in text when the offer is gone
            print(f"create refused: {(out.stdout or out.stderr).strip()[:160]}", flush=True)
            continue
        iid = r.get("new_contract")
        if not iid:
            print(f"create failed: {r}", flush=True)
            continue
        t0 = time.time()
        while time.time() - t0 < a.boot_minutes * 60:
            i = next((x for x in ours() if x["id"] == iid), None)
            st = (i or {}).get("actual_status")
            # a listed offer whose GPU is taken: the instance waits stopped, its start queued, and
            # never comes up ("Required resources are currently unavailable"); give up on it early
            if st != "running" and (i or {}).get("intended_status") == "stopped" and time.time() - t0 > 120:
                print(f"instance {iid}: the host's GPU is taken (instance left stopped); next offer", flush=True)
                break
            if st == "running":
                try:
                    box = Box(iid)
                    if box.ssh("nvidia-smi --query-gpu=name --format=csv,noheader", check=False,
                               timeout=60).returncode == 0:
                        print(f"instance {iid} up after {time.time() - t0:.0f}s", flush=True)
                        return iid
                except (SystemExit, subprocess.TimeoutExpired):
                    pass
            time.sleep(20)
        else:
            print(f"instance {iid} not reachable after {a.boot_minutes} min; destroying it", flush=True)
        destroy(iid)
    raise SystemExit("no offer came up")


EVAL_SETUP = r'''
import subprocess, sys, tarfile
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *{pip!r}], capture_output=True, text=True)
if r.returncode:
    raise SystemExit("pip failed:\n" + r.stderr[-2000:])
with tarfile.open("/content/{ev}") as t:
    t.extractall("{repo}", filter="data")
import os
os.environ["HF_TOKEN"] = open("/content/.hf_token").read().strip()
from huggingface_hub import snapshot_download
snapshot_download("google-research-datasets/schema_guided_dstc8", repo_type="dataset",
                  revision="{sgd}", allow_patterns=["dialogues/test/*"])
import conllu
print("eval data unpacked")
'''


def cmd_post(a) -> int:
    jobs = [j for j in a.jobs.split(",") if j]
    bad = [j for j in jobs if j not in C.POST_JOBS]
    if bad:
        raise SystemExit(f"unknown post jobs {bad}; known: {', '.join(C.POST_JOBS)}")
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("HF_TOKEN is not set (the jobs upload to the runs repo)")
    have = find(a.run_name)
    if have and not a.reuse:
        raise SystemExit(f"{label(a.run_name)} already exists; `--reuse` to queue on it, or `vast stop` first")
    if a.reuse and not have:
        raise SystemExit(f"no instance labelled {label(a.run_name)} to reuse")
    code, data, sha = C.build_bundles()
    ev = C.eval_bundle()
    iid = have["id"] if have else rent(a)
    out = f"/content/post/{a.run_name}" + (f".{'+'.join(jobs)}" if a.reuse else "")
    ok = False
    try:
        box = Box(iid)
        if a.reuse:
            # queued behind the instance's running jobs: only the new code goes up (the jobs
            # already running have imported theirs), and the script waits for them to end
            box.put(code, f"/content/{code.name}")
            r = box.python(f"import tarfile; tarfile.open('/content/{code.name}').extractall('{C.VM_REPO}', filter='data'); print('code unpacked')")
            if "code unpacked" not in r.stdout:
                raise SystemExit("code update failed on the VM:\n" + C.redact((r.stdout + r.stderr)[-2000:]))
            print(f"reusing instance {iid}; code {sha} unpacked", flush=True)
        else:
            box.ssh("mkdir -p /content/post")
            box.ssh("umask 077; cat > /content/.hf_token", input=os.environ["HF_TOKEN"])
            for b in (code, data, ev):
                t = time.time()
                box.put(b, f"/content/{b.name}")
                print(f"uploaded {b.name} ({b.stat().st_size >> 20} MB) in {time.time() - t:.0f}s", flush=True)
            setup = C.SETUP.format(repo=C.VM_REPO, code=f"/content/{code.name}", data=f"/content/{data.name}",
                                   pip=C.PIP + VAST_PIP, gpu=a.gpu, hub_data="")
            r = box.python(setup)
            if r.returncode or '"gpu"' not in r.stdout:
                raise SystemExit("setup failed on the VM:\n" + C.redact((r.stdout + r.stderr)[-3000:]))
            print("vm:", r.stdout.strip().splitlines()[-1], flush=True)
            r = box.python(EVAL_SETUP.format(pip=C.POST_PIP, ev=ev.name, repo=C.VM_REPO, sgd=C.SGD_REVISION))
            if "eval data unpacked" not in r.stdout:
                raise SystemExit("eval setup failed on the VM:\n" + C.redact((r.stdout + r.stderr)[-3000:]))
            print("eval data unpacked", flush=True)
        lines = ["set -o pipefail", 'export HF_TOKEN="$(cat /content/.hf_token)"', "ok=1"]
        if a.reuse:
            lines.append(f'while grep -ls \'"running"\' /content/post/*/status.json | grep -v "^{out}/" >/dev/null; '
                         f'do sleep 60; done; echo "=== earlier jobs ended $(date +%H:%M)"')
        for j in jobs:
            cmd = C.POST_JOBS[j].format(run=a.run_name, ev=a.eval_run or f"{a.run_name}-ft", bench=a.benchmarks)
            lines.append(f'echo "=== {j} $(date +%H:%M)"; {cmd} || ok=0')
        lines.append(f'if [ $ok = 1 ]; then s=done; else s=failed; fi; '
                     f'echo "{{\\"state\\": \\"$s\\"}}" > {out}/status.json')
        r = box.python(C.POST_START.format(out=out, repo=C.VM_REPO, script="\n".join(lines) + "\n"))
        if "post jobs started" not in r.stdout:
            raise SystemExit("could not start the jobs:\n" + C.redact((r.stdout + r.stderr)[-2000:]))
        print(f"{a.run_name}: post jobs {', '.join(jobs)} running on vast instance {iid} (code {sha})", flush=True)
        state, seen, fails = "running", 0, 0
        while state == "running":
            time.sleep(a.poll * 60)
            try:
                r = box.ssh(f"cat {out}/status.json; echo; wc -l < {out}/post.log; "
                            f"grep -aE {shlex.quote(C.POST_LINES)} {out}/post.log | tail -n +1", timeout=120, check=False)
            except subprocess.TimeoutExpired:
                r = None
            if r is None or r.returncode:
                fails += 1
                if not any(i["id"] == iid for i in ours()):
                    print(f"instance {iid} is gone; post jobs lost", flush=True)
                    return 1
                if fails * a.poll >= 30:
                    print(f"instance {iid} unreachable for {fails * a.poll:.0f} min; left running for a look", flush=True)
                    iid = None
                    return 1
                continue
            fails = 0
            head, _, rest = r.stdout.partition("\n")
            try:
                state = json.loads(head).get("state", "running")
            except json.JSONDecodeError:
                pass
            new = rest.strip().splitlines()[1:]
            for ln in new[seen:]:
                print(ln[:240], flush=True)
            seen = max(seen, len(new))
        local = RUNS_DIR / "post" / f"{a.run_name}.log"
        local.parent.mkdir(parents=True, exist_ok=True)
        box.get(f"{out}/post.log", local)
        print(f"{a.run_name}: post jobs {state}; log {local}", flush=True)
        ok = state == "done"
        return 0 if ok else 1
    finally:
        if iid is not None and not a.keep:
            destroy(iid)


def cmd_ours(a) -> int:
    for i in ours():
        print(f"{i['id']} {i.get('label')} {i.get('gpu_name')} {i.get('actual_status')} "
              f"${i.get('dph_total', 0):.3f}/h up {(time.time() - (i.get('start_date') or time.time())) / 3600:.2f} h")
    return 0


def cmd_stop(a) -> int:
    i = find(a.run_name)
    if not i:
        print(f"no instance labelled {label(a.run_name)}")
        return 0
    destroy(i["id"])
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="vast")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("post", help="post jobs on a rented vast.ai GPU")
    pp.add_argument("--run-name", required=True)
    pp.add_argument("--jobs", required=True)
    pp.add_argument("--eval-run")
    pp.add_argument("--benchmarks", default="ud,ner,srl,srl_full,cls,litbank,redocred")
    pp.add_argument("--gpu", default="A100", choices=sorted(GPUS))
    pp.add_argument("--max-dph", type=float, default=1.2, help="most dollars per hour to pay")
    pp.add_argument("--disk", type=int, default=100, help="GB")
    pp.add_argument("--country", default="US", help="host countries, comma-separated codes; empty for any")
    pp.add_argument("--boot-minutes", type=float, default=15)
    pp.add_argument("--poll", type=float, default=2.0, help="minutes between status checks")
    pp.add_argument("--keep", action="store_true", help="leave the instance running")
    pp.add_argument("--reuse", action="store_true",
                    help="queue the jobs on the run's existing instance, after the jobs running there")
    sub.add_parser("ours")
    s = sub.add_parser("stop")
    s.add_argument("--run-name", required=True)
    a = ap.parse_args()
    return {"post": cmd_post, "ours": cmd_ours, "stop": cmd_stop}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
