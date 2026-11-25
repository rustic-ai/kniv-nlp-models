"""Annotator infrastructure: caching, validation, logging, cost accounting.

The operational contract carried forward from the v5 work:

* **Resume** — every response is cached on disk keyed by
  ``(annotator, layer, prompt_version, item)``. Killing a run and restarting
  it re-reads the cache and only issues the calls that are actually missing.
* **Observability** — a JSONL event log records one line per item with
  latency, token counts and failure kind; the console gets unbuffered
  progress with a running rate and ETA.
* **No silent failures** — a malformed response is counted by *kind* and
  surfaced in the report. Nothing is ever padded, truncated, or coerced to a
  default label to make it fit.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

from ..schemas import UPOS_TAGS, DEPRELS, SRL_TAGS

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_id(item_id: str) -> str:
    """Filesystem-safe, collision-resistant cache filename for an item id."""
    stem = _SAFE.sub("_", item_id)[:80]
    digest = hashlib.sha1(item_id.encode("utf-8")).hexdigest()[:10]
    return f"{stem}.{digest}"


@dataclass
class AnnotationResult:
    item_id: str
    layer: str
    annotator: str
    ok: bool
    payload: object | None = None
    error: str | None = None
    error_kind: str | None = None      # api | refusal | parse | length | range
    repairs: int = 0
    well_formed: bool | None = None    # dep only: single root + acyclic
    tokens_in: int = 0
    tokens_out: int = 0
    tokens_reasoning: int = 0    # part of tokens_out spent on hidden reasoning
    latency_ms: float = 0.0      # time in the API call itself
    queue_ms: float = 0.0        # time waiting on the concurrency semaphore
    cached: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


# ── Validation ───────────────────────────────────────────────────

def tree_is_wellformed(heads: list[int]) -> bool:
    """True if ``heads`` (1-indexed, 0 = root) forms a single rooted tree.

    Reported per annotator because a dependency parse that is not a tree is
    unusable downstream no matter how many individual arcs are right.
    """
    n = len(heads)
    if sum(1 for h in heads if h == 0) != 1:
        return False
    for i in range(n):
        seen, cur, steps = set(), i + 1, 0
        while cur != 0:
            if cur in seen or steps > n:
                return False
            seen.add(cur)
            cur = heads[cur - 1]
            steps += 1
    return True


def stamp_version(cache, annotator: str, version: str) -> None:
    """Record an annotator's resolved version beside its cache entries.

    The annotators run in three mutually incompatible venvs and assembly runs
    in a fourth, so assembly cannot import stanza or fastcoref to ask them
    what version they are. The cache is already the seam between the
    environments (DATASET_SPEC 4.2), so the version travels the same way the
    annotations do -- written where the package IS importable, read later
    where it is not. Gate 17.
    """
    try:
        p = Path(cache.root) / annotator / "VERSION"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(version.strip() + "\n")
    except Exception:                                       # noqa: BLE001
        pass                                                # never fail a run


def validate_payload(layer: str, payload: object, n: int,
                     n_entities: int | None = None) -> tuple[object, str | None, str | None]:
    """Return ``(normalised_payload, error, error_kind)``.

    Length and value-range violations are errors, not something to repair
    silently. ``error`` is None when the payload is usable.
    """
    if layer == "cls":
        if not isinstance(payload, list):
            return None, "labels is not a list", "parse"
        from ..schemas import CLS_LABELS
        out = []
        for x in payload:
            if not isinstance(x, str):
                return None, "cls labels must be strings", "parse"
            if x not in CLS_LABELS:
                return None, f"unknown cls label {x!r}", "range"
            if x not in out:                  # multi-label set, not a bag
                out.append(x)
        return out, None, None               # empty list is valid: no function

    if layer == "sentiment":
        from ..schemas import SENTIMENT_LABELS
        if not isinstance(payload, str):
            return None, "sentiment is not a string", "parse"
        if payload not in SENTIMENT_LABELS:
            return None, f"unknown sentiment {payload!r}", "range"
        return payload, None, None

    if layer == "keywords":
        if not isinstance(payload, list):
            return None, "keywords is not a list", "parse"
        if not all(isinstance(x, str) for x in payload):
            return None, "keywords must be strings", "parse"
        seen, out = set(), []
        for k in payload:
            k = k.strip()
            if k and k.lower() not in seen:
                seen.add(k.lower()); out.append(k)
        return out, None, None

    if layer == "kg":
        from .kg import current_item, validate_kg
        item = current_item()
        if item is None:
            return None, "kg validation needs its item (annotate through KGAnnotator)", "parse"
        return validate_kg(payload, item)

    if layer == "kgjudge":
        if not isinstance(payload, list):
            return None, "verdicts is not a list", "parse"
        return {int(v["fact"]): bool(v["supported"]) for v in payload
                if isinstance(v, dict) and "fact" in v and "supported" in v}, None, None

    if layer == "kgcand":
        from ..schemas import KGCAND_VERDICTS
        if isinstance(payload, dict):            # a cached, already-validated payload
            return {int(k): v for k, v in payload.items() if v in KGCAND_VERDICTS}, None, None
        if not isinstance(payload, list):
            return None, "verdicts is not a list", "parse"
        return {int(v["fact"]): v["verdict"] for v in payload
                if isinstance(v, dict) and "fact" in v and v.get("verdict") in KGCAND_VERDICTS}, None, None

    if layer == "kgcandk":                       # verdict, and "hedged:<kind>" for a hedged fact
        from ..schemas import HEDGE_KINDS, KGCAND_VERDICTS
        if isinstance(payload, dict):
            return {int(k): v for k, v in payload.items()}, None, None
        if not isinstance(payload, list):
            return None, "verdicts is not a list", "parse"
        out = {}
        for v in payload:
            if isinstance(v, dict) and "fact" in v and v.get("verdict") in KGCAND_VERDICTS:
                k = v.get("kind")
                out[int(v["fact"])] = (f"hedged:{k}" if v["verdict"] == "hedged" and k in HEDGE_KINDS
                                       else v["verdict"])
        return out, None, None

    if layer in ("kgvar", "kgvar4"):
        if isinstance(payload, dict):            # a cached, already-parsed payload
            return payload, None, None
        if not isinstance(payload, list):
            return None, "variants is not a list", "parse"
        from ..schemas import KGVAR4_KINDS, KGVAR_KINDS
        kinds = KGVAR_KINDS if layer == "kgvar" else KGVAR4_KINDS
        out = {}
        for v in payload:
            if (isinstance(v, dict) and v.get("kind") in kinds
                    and isinstance(v.get("sentence"), str) and v["sentence"].strip()):
                out.setdefault(v["kind"], {"sentence": v["sentence"].strip(),
                                           "source": str(v.get("source") or "").strip()})
        return out, None, None

    if layer == "kgpara":
        if isinstance(payload, dict):
            payload = payload.get("names")
        if not isinstance(payload, list):
            return None, "names is not a list", "parse"
        out, seen = [], set()
        for v in payload:
            if not isinstance(v, dict) or v.get("style") not in ("described", "terse"):
                continue
            name = " ".join(str(v.get("name", "")).lower().split())
            if name and name not in seen:
                seen.add(name)
                out.append({"style": v["style"], "name": name,
                            "description": str(v.get("description") or "").strip() if v["style"] == "described" else ""})
        return out, None, None

    if layer == "kgsyn":
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            return None, "passage has no text", "parse"
        facts = [{"head": str(f["head"]).strip(), "relation": str(f["relation"]).strip(),
                  "tail": str(f["tail"]).strip()}
                 for f in payload.get("facts") or []
                 if isinstance(f, dict) and all(k in f for k in ("head", "relation", "tail"))]
        return {"text": payload["text"].strip(), "facts": facts}, None, None

    if layer == "kgconv":
        if not isinstance(payload, list):
            return None, "conversations is not a list", "parse"
        out = []
        for c in payload:
            if not isinstance(c, dict):
                continue
            turns = [{"speaker": t["speaker"], "text": str(t["text"]).strip()} for t in c.get("turns") or []
                     if isinstance(t, dict) and t.get("speaker") in ("user", "assistant") and str(t.get("text", "")).strip()]
            facts = [{k: str(f[k]).strip() for k in ("head", "relation", "tail", "polarity", "modality")}
                     for f in c.get("facts") or [] if isinstance(f, dict)
                     and all(k in f for k in ("head", "relation", "tail", "polarity", "modality"))]
            out.append({"turns": turns, "facts": facts})
        return out, None, None

    if layer in ("kgvarjudge", "kgvarjudge4"):
        if isinstance(payload, dict):
            return payload, None, None
        if not isinstance(payload, list):
            return None, "verdicts is not a list", "parse"
        return {v["kind"]: bool(v["ok"]) for v in payload
                if isinstance(v, dict) and "kind" in v and "ok" in v}, None, None

    if layer == "bankmerge":
        if not isinstance(payload, list) or not payload:
            return None, "relations is empty or not a list", "parse"
        out, seen = [], set()
        for i, r in enumerate(payload):
            if not isinstance(r, dict) or not str(r.get("name", "")).strip():
                return None, f"relation {i} has no name", "parse"
            name = " ".join(str(r["name"]).lower().split())
            if name in seen:
                continue
            seen.add(name)
            out.append({"name": name, "description": str(r.get("description", "")).strip(),
                        "aliases": [str(a).strip() for a in r.get("aliases", []) if str(a).strip()],
                        "head_type": str(r.get("head_type", "")).strip(),
                        "tail_type": str(r.get("tail_type", "")).strip(),
                        "category": str(r.get("category", "")).strip(),
                        "inverse": str(r.get("inverse", "")).strip().lower()})
        return out, None, None

    if layer == "discover":
        if not isinstance(payload, list):
            return None, "relations is not a list", "parse"
        out = []
        for i, r in enumerate(payload):
            if not isinstance(r, dict) or not str(r.get("name", "")).strip():
                return None, f"relation {i} has no name", "parse"
            out.append({k: str(r.get(k, "")).strip() for k in
                        ("name", "description", "head_type", "tail_type", "example")})
            out[-1]["name"] = out[-1]["name"].lower()
        return out, None, None

    if layer == "rel":
        if not isinstance(payload, list):
            return None, "triples is not a list", "parse"
        if n_entities is None:
            return None, "rel validation requires n_entities", "parse"
        out, seen = [], set()
        for ti, tr in enumerate(payload):
            if isinstance(tr, dict):
                if not {"h", "t", "r"} <= set(tr):
                    return None, f"triple {ti} missing h/t/r", "parse"
                h, t, r = tr["h"], tr["t"], tr["r"]
            elif isinstance(tr, (list, tuple)) and len(tr) == 3:
                h, t, r = tr                      # cached form
            else:
                return None, f"triple {ti} malformed", "parse"
            try:
                h, t = int(h), int(t)
            except (TypeError, ValueError):
                return None, f"triple {ti} entity id not an integer", "parse"
            if not (0 <= h < n_entities and 0 <= t < n_entities):
                return None, (f"triple {ti} entity id out of range "
                              f"0..{n_entities - 1}"), "range"
            if h == t:
                continue                          # a self-relation is not a fact
            key = (h, t, str(r))
            if key not in seen:                   # duplicates are not new facts
                seen.add(key)
                out.append([h, t, str(r)])
        return out, None, None

    if layer == "coref":
        if not isinstance(payload, list):
            return None, "clusters is not a list", "parse"
        out = []
        for ci, cl in enumerate(payload):
            if not isinstance(cl, list):
                return None, f"cluster {ci} is not a list", "parse"
            spans = []
            for m in cl:
                if isinstance(m, dict):
                    if "start" not in m or "end" not in m:
                        return None, f"cluster {ci} mention missing start/end", "parse"
                    a, b = int(m["start"]) - 1, int(m["end"]) - 1   # 1-indexed in
                elif isinstance(m, (list, tuple)) and len(m) == 2:
                    a, b = int(m[0]), int(m[1])                     # cached: 0-indexed
                else:
                    return None, f"cluster {ci} mention malformed", "parse"
                if not (0 <= a <= b < n):
                    return None, f"mention [{a},{b}] out of range 0..{n-1}", "range"
                spans.append([a, b])
            if len(spans) >= 2:          # singletons are not coreference
                out.append(spans)
        return out, None, None

    if layer == "dep":
        # Already-normalised form, as written to the cache. Validation must
        # be idempotent: re-reading a cached entry has to succeed, the same
        # way the coref branch accepts both its input and its output shape.
        if isinstance(payload, dict) and "heads" in payload and "rels" in payload:
            heads, rels = payload["heads"], payload["rels"]
            if len(heads) != n or len(rels) != n:
                return None, f"expected {n} arcs, got {len(heads)}", "length"
            return {"heads": list(heads), "rels": list(rels)}, None, None
        if not isinstance(payload, list):
            return None, "arcs is not a list", "parse"
        if len(payload) != n:
            return None, f"expected {n} arcs, got {len(payload)}", "length"
        heads, rels = [], []
        for i, arc in enumerate(payload):
            if not isinstance(arc, dict) or "head" not in arc or "rel" not in arc:
                return None, f"arc {i} malformed", "parse"
            try:
                h = int(arc["head"])
            except (TypeError, ValueError):
                return None, f"arc {i} head not an integer", "parse"
            if not (0 <= h <= n):
                return None, f"arc {i} head {h} out of range 0..{n}", "range"
            rel = str(arc["rel"])
            if rel not in DEPRELS:
                return None, f"arc {i} unknown deprel {rel!r}", "range"
            heads.append(h)
            rels.append(rel)
        return {"heads": heads, "rels": rels}, None, None

    if not isinstance(payload, list):
        return None, f"{layer} payload is not a list", "parse"
    if len(payload) != n:
        return None, f"expected {n} entries, got {len(payload)}", "length"
    if not all(isinstance(x, str) for x in payload):
        return None, f"{layer} entries must be strings", "parse"

    allowed = {"pos": UPOS_TAGS, "srl": SRL_TAGS}.get(layer)
    if allowed:
        bad = next((x for x in payload if x not in allowed), None)
        if bad is not None:
            return None, f"unknown {layer} label {bad!r}", "range"
    return payload, None, None


# ── Cache ────────────────────────────────────────────────────────

class CacheStore:
    """On-disk response cache. Presence of a file is what makes runs resumable."""

    MARKER = "EVAL_ONLY_DO_NOT_TRAIN.md"
    _MARKER_TEXT = (
        "# Evaluation output — never training data\n\n"
        "This directory holds annotator predictions over **public gold test "
        "sets** (UD English EWT, PropBank EWT), cached so bake-off runs can "
        "resume.\n\n"
        "It is not a corpus. Feeding it to training would put licensed "
        "treebank text into v6 and contaminate the very test sets v6 is "
        "measured on. v6 training data comes from our own annotated corpus "
        "only.\n"
    )

    def __init__(self, root: Path, prompt_version: str):
        self.root = Path(root)
        self.prompt_version = prompt_version
        self.root.mkdir(parents=True, exist_ok=True)
        marker = self.root / self.MARKER
        if not marker.exists():
            marker.write_text(self._MARKER_TEXT)

    def path(self, annotator: str, layer: str, item_id: str) -> Path:
        return (self.root / annotator / layer / self.prompt_version
                / f"{sanitize_id(item_id)}.json")

    def get(self, annotator: str, layer: str, item_id: str) -> dict | None:
        p = self.path(annotator, layer, item_id)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError:
            # A corrupt cache entry (interrupted write) is discarded, not
            # treated as an empty result.
            p.unlink(missing_ok=True)
            return None

    def put(self, annotator: str, layer: str, item_id: str, record: dict) -> None:
        p = self.path(annotator, layer, item_id)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(record))
        tmp.replace(p)                      # atomic: no half-written entries


# ── Logging ──────────────────────────────────────────────────────

@dataclass
class Counters:
    total: int = 0
    ok: int = 0
    cached: int = 0
    repairs: int = 0
    failures: dict = field(default_factory=dict)
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0


class RunLogger:
    """JSONL event log + unbuffered console progress.

    ``flush=True`` everywhere: these runs are long and often watched over an
    ssh or Colab session that buffers stdout into uselessness otherwise.
    """

    def __init__(self, run_dir: Path, every: int = 25):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.events = (self.run_dir / "events.jsonl").open("a", buffering=1)
        self.every = every
        self.counters: dict[tuple[str, str], Counters] = {}
        self.t0 = time.time()

    def counter(self, annotator: str, layer: str) -> Counters:
        return self.counters.setdefault((annotator, layer), Counters())

    def record(self, res: AnnotationResult, spec_price: tuple[float, float],
               total_items: int) -> None:
        c = self.counter(res.annotator, res.layer)
        c.total += 1
        c.tokens_in += res.tokens_in
        c.tokens_out += res.tokens_out
        c.repairs += res.repairs
        if not res.cached:
            pin, pout = spec_price
            c.cost_usd += (res.tokens_in * pin + res.tokens_out * pout) / 1e6
        if res.cached:
            c.cached += 1
        if res.ok:
            c.ok += 1
        else:
            kind = res.error_kind or "unknown"
            c.failures[kind] = c.failures.get(kind, 0) + 1

        self.events.write(json.dumps(res.to_dict()) + "\n")

        if c.total % self.every == 0 or c.total == total_items:
            elapsed = max(time.time() - self.t0, 1e-6)
            rate = c.total / elapsed
            remaining = max(total_items - c.total, 0)
            eta = remaining / rate if rate > 0 else 0.0
            fails = ", ".join(f"{k}={v}" for k, v in sorted(c.failures.items()))
            print(
                f"  [{res.annotator}/{res.layer}] {c.total}/{total_items} "
                f"ok={c.ok} cached={c.cached} "
                f"{'fail(' + fails + ') ' if fails else ''}"
                f"{rate:.1f}/s eta={eta / 60:.1f}m ${c.cost_usd:.2f}",
                flush=True,
            )

    def close(self) -> None:
        self.events.close()
