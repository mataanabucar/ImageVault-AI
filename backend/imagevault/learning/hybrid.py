"""Hybrid vision intelligence (v0.5.0): the local vision model as an additional evidence provider.

The fast layer (SigLIP2 embeddings, detector, OCR, metadata, taxonomy, reference learning: ``ai/hierarchy.py``) stays
the trusted classifier. The vision model only *observes*: image kind, visible content, broad domain, specific
category, attributes, alternatives. ImageVault *resolves* destinations deterministically from those observations,
the trusted result, detector / OCR evidence, reference examples and human decisions (``resolve``).

Modes
  fast      existing behaviour; no vision-model calls
  balanced  escalate uncertain, conflicting or insufficiently supported classifications
  deep      analyse every eligible image

Bounded reasoning passes per image (each cached, see ``visual_observations``):
  1 staged   independent: evidence + image kind + broad domain + alternative, then the specific category with the
             domain fixed (``methods.staged``)
  2 focused  closed multiple-choice decision tree (``methods.focused``), only when pass 1 disagrees with the trusted
             result, the trusted classifier abstained, or the evidence contradicts pass 1
  3 verify   forced choice between the competing destinations in both option orders; person check when needed
  4 hi-res   pass 1 again on a 1024 px rendering of the local original (read-only; cloud-only files refused)
             for cases still unresolved
then ``resolve`` produces a supported proposal or abstains (``unresolved``, queued for group review).

Self-reported confidence is stored but never used. Proposals are versioned per run and stay separate from the
trusted classifier until a person activates a completed run (``activate``); rollback re-evaluates from cached
evidence. Human decisions (confirmed calibration labels with a destination) always win; strict person rules are
never overridden by a teacher observation.
"""
from __future__ import annotations

import hashlib
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..db.database import transaction, utcnow
from ..jobs.context import JobContext
from ..jobs.registry import register
from . import acceptance as A
from . import data as LD
from . import methods as M
from . import teacher as T

HYBRID_VERSION = "hybrid-v1"
ACTIVE_KEY = "hybrid_active_run"
MODES = ("fast", "balanced", "deep")
HIRES_SIDE = 1024
REF_SIM = 0.92                 # a human reference this close that names another destination blocks a correction
PERSON_BLOCK_ROOTS = A.NO_PERSON_ROOTS | {"art", "garment_products"}
DEFAULTS = {
    "mode": "balanced",
    "scope": {"kind": "library"},
    "order": "diverse",        # when the scope exceeds max_images: k-center diverse subset, else content id
    "teacher": {"backend": "llama.cpp", "url": "http://127.0.0.1:8791", "model": "Qwen3-VL-4B-Instruct-Q4_K_M"},
    "budgets": {"max_images": 250, "max_verifications": 400, "max_hires": 40, "max_runtime_s": 4 * 3600,
                "ram_mb": 14000, "min_free_ram_mb": 1500, "vram_mb": 7800},
    "parallel": "auto",        # or an int (1..8); always capped by the server's slots and memory headroom
    "hires": True,
    "chunk": 16,
    "focused": "auto",         # "always": run the focused pass on every image (method comparison)
    # Frozen-configuration inference on held-out evaluation images (and their duplicate groups). They are flagged
    # 'evaluation_only', never shown for group review and never used to choose rules. Default: excluded entirely.
    "include_protected": False,
}


def config_with_defaults(cfg: dict | None) -> dict:
    out = json.loads(json.dumps(DEFAULTS))
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update({a: b for a, b in v.items() if b is not None})
        elif v is not None:
            out[k] = v
    if out["mode"] not in MODES:
        raise ValueError(f"unknown mode {out['mode']}")
    return out


def method_version(method: str) -> str:
    return f"{M.METHODS_VERSION}/{T.PROMPT_VERSION}" if method in ("staged", "focused") else T.VERIFY_PROMPT_VERSION


# ----------------------------------------------------------------------------- observation cache
def cached(conn, hashes: dict[int, str], model: str) -> dict[int, dict[str, dict]]:
    """content_id -> {cache_key: observation} for currently valid observations (same hash, model, versions)."""
    out: dict[int, dict[str, dict]] = {}
    by_hash: dict[str, list[int]] = {}
    for c, h in hashes.items():
        by_hash.setdefault(h, []).append(c)
    if not by_hash:
        return out
    for h, method, ver, res, src, ok, oj, broad, node, sec in conn.execute(
            "SELECT content_hash, method, method_version, resolution, image_source, ok, observation_json, broad, node, "
            "seconds FROM visual_observations WHERE model=? AND content_hash IN (SELECT value FROM json_each(?))",
            (model, json.dumps(list(by_hash)))):
        base = method.split(":", 1)[0]
        if ver != method_version(base):
            continue
        ob = {"method": method, "resolution": res, "image_source": src, "ok": bool(ok), "broad": broad,
              "node": node, "seconds": sec, **json.loads(oj), "cached": True}
        for c in by_hash[h]:
            out.setdefault(c, {})[_key(method, res)] = ob
    return out


def _key(method: str, resolution: int) -> str:
    return f"{method}@{'hi' if resolution > 600 else 'th'}"


def store(conn, rows: list[tuple[int, str, dict]], model: str, runtime: str) -> None:
    now = utcnow()
    conn.executemany(
        """INSERT INTO visual_observations(content_id,content_hash,model,runtime,method,method_version,resolution,
                image_source,ok,observation_json,broad,node,seconds,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(content_hash,model,method,method_version,resolution) DO UPDATE SET ok=excluded.ok,
                observation_json=excluded.observation_json, broad=excluded.broad, node=excluded.node,
                seconds=excluded.seconds, runtime=excluded.runtime, created_at=excluded.created_at""",
        [(c, h, model, runtime, o["method"], method_version(o["method"].split(":", 1)[0]), o["resolution"],
          o["image_source"], int(o["ok"]), json.dumps({k: v for k, v in o.items() if k not in _COLS}),
          o.get("broad"), o.get("node"), o.get("seconds"), now) for c, h, o in rows])


_COLS = {"method", "resolution", "image_source", "ok", "broad", "node", "seconds", "cached"}


# ----------------------------------------------------------------------------- images
def original_jpeg(conn, cid: int, max_side: int = HIRES_SIDE) -> tuple[bytes | None, str]:
    """Largest local original through the safety layer (read-only, cloud-only refused, never hydrated);
    EXIF orientation applied in memory only."""
    from PIL import Image, ImageOps
    from .. import safety
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except Exception:  # noqa: BLE001
        pass
    reason = "no local file"
    for (path,) in conn.execute("SELECT path FROM files WHERE content_id=? AND status NOT IN ('missing','error') "
                                "ORDER BY size DESC", (cid,)):
        try:
            with safety.open_source_readonly(path) as fh:
                data = fh.read()
            with Image.open(io.BytesIO(data)) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((max_side, max_side))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=90)
                return buf.getvalue(), "original"
        except Exception as e:  # noqa: BLE001  (cloud-only, unreadable, unsupported)
            reason = f"{type(e).__name__}: {str(e)[:80]}"
    return None, reason


# ----------------------------------------------------------------------------- passes
def _obs_from_label(method: str, lab: dict | None, trace: dict, sec: float, res: int, src: str) -> dict:
    ob = {"method": method, "resolution": res, "image_source": src, "ok": lab is not None, "seconds": round(sec, 2),
          "broad": lab["broad_domain"] if lab else None, "node": lab["destination"] if lab else None}
    if lab:
        ob.update({"specific": lab.get("specific_category"), "attributes": lab.get("attributes") or {},
                   "image_kind": lab.get("image_kind") or (trace or {}).get("kind"),
                   "visible_content": lab.get("visible_content"), "evidence": (lab.get("evidence") or [])[:4],
                   "alternative": ((trace or {}).get("stage1") or {}).get("alternative")
                   if isinstance((trace or {}).get("stage1"), dict) else None,
                   "self_reported_confidence": lab.get("confidence"),     # stored for audit, never used
                   "uncertain_fields": lab.get("uncertain_fields") or [],
                   "not_applicable_fields": lab.get("not_applicable_fields") or []})
        if (trace or {}).get("subject"):
            ob["subject"] = trace["subject"]
    else:
        ob["error"] = str((trace or {}).get("error") or (trace or {}).get("stage1") or "no valid answer")[:300]
    return ob


def escalation_reason(pred: dict | None) -> str | None:
    """Balanced mode: why the trusted result needs the vision model (None = well supported)."""
    if not pred:
        return "no trusted result"
    if pred.get("status") == "ambiguous" or not pred.get("root"):
        return "trusted classifier abstained"
    if pred.get("person_conflict"):
        return "conflicting person evidence"
    if pred.get("root_candidate") and pred["root_candidate"] not in (pred["root"], "review"):
        return "semantic candidate differs from the decision"
    if pred.get("status") == "broad":
        return "broad only (no specific destination)"
    s = sorted((pred.get("root_scores") or {}).values(), reverse=True)
    if len(s) >= 2 and s[0] - s[1] < 0.08:
        return "low margin between domains"
    if A.person_evidence(pred) == "uncertain" and pred.get("root") in PERSON_BLOCK_ROOTS:
        return "uncertain person evidence"
    return None


def contradictions(ob: dict | None, pred: dict | None) -> list[str]:
    """Explicit conflicts between a vision observation and the detector / OCR / semantic evidence."""
    if not ob or not ob.get("ok") or not pred:
        return []
    out = []
    pe = A.person_evidence(pred)
    tp = A.teacher_says_person({"attributes": ob.get("attributes") or {}})
    if pe == "confident" and tp == "no":
        out.append("detector found a person; the vision model saw none")
    if tp == "yes" and pe == "none" and not (pred.get("faces") or 0):
        out.append("vision model saw a person; detectors found none")
    if ob.get("broad") in ("screens", "documents") and not pred.get("ocr"):
        out.append("text-like domain without OCR text")
    kind = ob.get("image_kind")
    if kind in M.KIND_TO_DOMAIN and ob.get("broad") not in (M.KIND_TO_DOMAIN[kind], "graphics_marketing", "art"):
        out.append(f"image kind '{kind}' but domain '{ob.get('broad')}'")
    return out


class Analyzer:
    """Runs the bounded passes for one image. Thread-safe: one shared HTTP client, counters under a lock."""

    def __init__(self, backend, budgets: dict, hires: bool, original, focused: str = "auto"):
        self.be, self.budgets, self.hires, self.original = backend, budgets, hires, original
        self.always_focused = focused == "always"
        self.lock = threading.Lock()
        self.calls = {"staged": 0, "focused": 0, "verify_pair": 0, "verify_person": 0, "hires": 0}

    def _take(self, kind: str, limit_key: str) -> bool:
        with self.lock:
            used = self.calls["verify_pair"] + self.calls["verify_person"] if limit_key == "max_verifications" \
                else self.calls["hires"]
            if used >= int(self.budgets[limit_key]):
                return False
            self.calls[kind] += 1
            return True

    def _run(self, method: str, image: bytes, res: int, src: str) -> dict:
        t0 = time.perf_counter()
        try:
            lab, trace = M.METHODS[method](self.be, image)
        except Exception as e:  # noqa: BLE001
            lab, trace = None, {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        with self.lock:
            self.calls["staged" if method == "staged" else "focused"] += 1
        return _obs_from_label(method, lab, trace, time.perf_counter() - t0, res, src)

    def analyze(self, cid: int, thumb: bytes, pred: dict | None, have: dict[str, dict], human_node: str | None,
                refs) -> tuple[dict[str, dict], dict]:
        """Returns (new observations by cache key, resolution)."""
        new: dict[str, dict] = {}
        obs = dict(have)

        def get(method, image=thumb, res=448, src="thumbnail"):
            k = _key(method, res)
            if k not in obs:
                obs[k] = new[k] = self._run(method, image, res, src)
            return obs[k]

        staged = get("staged")
        tr = (pred or {}).get("root") if (pred or {}).get("status") != "ambiguous" else None
        if staged.get("ok") and (self.always_focused or staged["broad"] != tr or contradictions(staged, pred)
                                 or escalation_reason(pred) in ("trusted classifier abstained",
                                                                "broad only (no specific destination)")):
            get("focused")
        self._verify(thumb, pred, obs, new)
        res = resolve(pred, obs, human_node, refs.get(cid) if refs else None)
        if res["decision"] == "unresolved" and self.hires and _key("staged", HIRES_SIDE) not in obs \
                and self._take("hires", "max_hires"):
            hi, why = self.original(cid)
            if hi is None:
                obs[_key("staged", HIRES_SIDE)] = new[_key("staged", HIRES_SIDE)] = {
                    "method": "staged", "resolution": HIRES_SIDE, "image_source": "original", "ok": False,
                    "broad": None, "node": None, "seconds": 0, "error": f"no local original ({why})"}
            else:
                get("staged", hi, HIRES_SIDE, "original")
                self._verify(thumb, pred, obs, new)
                res = resolve(pred, obs, human_node, refs.get(cid) if refs else None)
        return new, res

    def _verify(self, image: bytes, pred: dict | None, obs: dict, new: dict) -> None:
        prim = primary(obs)
        if not prim:
            return
        cands = competing(prim, obs.get(_key("focused", 448)), pred)
        if len(cands) == 2:
            a, b = sorted(cands)
            k = _key(f"verify_pair:{a}|{b}", 448)
            if k not in obs and self._take("verify_pair", "max_verifications"):
                t0 = time.perf_counter()
                try:
                    v = T.verify_pair(self.be, image, a, b)
                    ok = True
                except Exception as e:  # noqa: BLE001
                    v, ok = {"error": str(e)[:200]}, False
                obs[k] = new[k] = {"method": f"verify_pair:{a}|{b}", "resolution": 448, "image_source": "thumbnail",
                                   "ok": ok, "broad": None, "node": v.get("winner"),
                                   "seconds": round(time.perf_counter() - t0, 2), **v}
        k = _key("verify_person", 448)
        if pred and k not in obs and A.checks_needed({"broad_domain": prim["broad"],
                                                      "attributes": prim.get("attributes") or {}}, pred)["person"] \
                and self._take("verify_person", "max_verifications"):
            t0 = time.perf_counter()
            try:
                v, ok = T.verify_person(self.be, image), True
            except Exception as e:  # noqa: BLE001
                v, ok = {"error": str(e)[:200]}, False
            obs[k] = new[k] = {"method": "verify_person", "resolution": 448, "image_source": "thumbnail", "ok": ok,
                               "broad": None, "node": None, "seconds": round(time.perf_counter() - t0, 2), **v}


def primary(obs: dict) -> dict | None:
    """The independent structured observation: the hi-res staged pass when it succeeded, else the thumbnail one."""
    for k in (_key("staged", HIRES_SIDE), _key("staged", 448)):
        o = obs.get(k)
        if o and o.get("ok"):
            return o
    return None


def competing(prim: dict, foc: dict | None, pred: dict | None) -> set[str]:
    """The two destinations a forced-choice check should decide between (empty when nothing competes)."""
    tnode = (pred or {}).get("node") if (pred or {}).get("status") != "ambiguous" else None
    tnode = tnode if tnode and tnode != "review" else None
    if tnode and LD.root_of(tnode) != prim["broad"]:
        return {prim["node"], tnode}
    if foc and foc.get("ok") and foc["broad"] != prim["broad"]:
        return {prim["node"], foc["node"]}
    if not tnode and (pred or {}).get("root_candidate") and pred["root_candidate"] not in (prim["broad"], "review"):
        return {prim["node"], pred["root_candidate"]}
    return set()


# ----------------------------------------------------------------------------- deterministic resolution
def resolve(pred: dict | None, obs: dict, human_node: str | None = None, ref: dict | None = None) -> dict:
    """Combine trusted result + observations into {decision, proposed_node, teacher_node, reason, contradictions,
    alternatives, candidate_node}. Pure and deterministic; ignores self-reported confidence."""
    pred = pred or {}
    tdecided = pred.get("status") != "ambiguous" and bool(pred.get("root"))
    tnode = (pred.get("node") if tdecided else None) or None
    troot = pred.get("root") if tdecided else None
    prim = primary(obs)
    foc = obs.get(_key("focused", 448))
    foc = foc if foc and foc.get("ok") else None
    out = {"trusted_node": tnode, "teacher_node": prim["node"] if prim else None, "candidate_node": None,
           "contradictions": contradictions(prim, pred), "alternatives": [], "human_node": human_node}
    if prim:
        alts = {prim.get("alternative"), foc["node"] if foc and foc["node"] != prim["node"] else None,
                pred.get("root_candidate") if pred.get("root_candidate") not in (None, "review", troot) else None}
        out["alternatives"] = sorted(a for a in alts if a and a != prim["broad"] and a != prim["node"])

    def done(decision, node, reason, candidate=None):
        out.update(decision=decision, proposed_node=node, reason=reason, candidate_node=candidate)
        return out

    if not prim:
        return done("keep", tnode, "no valid vision observation; trusted result kept")
    sb, snode = prim["broad"], prim["node"]
    # strict person rules: a teacher observation never overrides them
    pe = A.person_evidence(pred)
    tp = A.teacher_says_person({"attributes": prim.get("attributes") or {}})
    pv = (obs.get(_key("verify_person", 448)) or {}).get("answer")
    if sb in PERSON_BLOCK_ROOTS and sb != troot and (pred.get("person_conflict") or (pe == "confident" and tp != "yes")):
        return done("blocked", tnode, "strict person evidence: a confident person detection or person conflict is "
                                      "never overridden by the vision model", snode)
    if sb in PERSON_BLOCK_ROOTS and sb != troot and pv == "yes":
        return done("blocked", tnode, "person check: a real person is visible", snode)
    if sb == "other":
        return done("keep", tnode, "vision model found no specific domain")
    methods_agree = foc is not None and foc["broad"] == sb
    node_agree = foc is not None and foc["node"] == snode
    pair = next((o for k, o in obs.items() if k.startswith("verify_pair:") and o.get("ok") and o.get("consistent")),
                None)
    pair_win = (pair or {}).get("winner")
    ref_conflict = bool(ref and ref["sim"] >= REF_SIM and LD.root_of(ref["node"]) != sb)
    if troot and sb == troot:
        if pred.get("status") == "broad" and "/" in (snode or "") and (foc is None or node_agree):
            return done("refine", snode, "vision model agrees on the domain and supports a specific destination")
        return done("confirm", tnode, "vision model agrees with the trusted classifier")
    blockers = [c for c in out["contradictions"] if not c.startswith("vision model saw a person")]
    if not troot:                                           # trusted classifier abstained
        if methods_agree and not ref_conflict and not blockers:
            node = snode if node_agree else sb
            return done("fill", node, "trusted classifier abstained; independent and focused passes agree")
        why = "passes disagree" if foc and not methods_agree else "focused pass missing" if not foc else \
            "contradicting evidence" if blockers else "a close human reference names another destination"
        return done("unresolved", None, f"trusted classifier abstained; {why}", snode)
    # the vision model disagrees with a decided trusted result
    if methods_agree and pair_win and LD.root_of(pair_win) == sb and not ref_conflict and not blockers:
        node = snode if node_agree else sb
        return done("correct", node, "independent and focused passes agree and the forced choice (both orders) "
                                     "prefers the vision model's destination")
    why = ("forced choice preferred the trusted destination" if pair_win and LD.root_of(pair_win) != sb else
           "forced choice inconsistent between option orders" if pair and not pair_win else
           "passes disagree" if foc and not methods_agree else "contradicting evidence" if blockers else
           "a close human reference names another destination" if ref_conflict else "insufficient support")
    return done("unresolved", tnode, f"vision model disagrees ({snode} vs {tnode}); {why}", snode)


def references(conn, ids: list[int], emb: np.ndarray, id_list: list[int]) -> dict[int, dict]:
    """Nearest human-confirmed destination (cosine) for each id, excluding itself."""
    hum = {h.content_id: h.node for h in LD.human_labels(conn) if h.node and h.node != "review"}
    idx = {c: i for i, c in enumerate(ids)}
    hv = [c for c in hum if c in idx]
    if not hv:
        return {}
    H = emb[[idx[c] for c in hv]]
    out = {}
    for c in id_list:
        if c not in idx:
            continue
        s = H @ emb[idx[c]]
        for j in np.argsort(-s)[:2]:
            if hv[j] != c:
                out[c] = {"content_id": hv[j], "node": hum[hv[j]], "sim": float(s[j])}
                break
    return out


def human_nodes(conn, ids: list[int]) -> dict[int, str]:
    from ..ai import manual_decisions as MD
    return {c: d["node"] for c, d in MD.load(conn, ids).items() if d.get("provenance", "human") != "ai_assisted"}


# ----------------------------------------------------------------------------- resources
class Resources:
    """System RAM / llama-server working set / GPU memory, with peaks; drives adaptive parallelism."""

    def __init__(self, budgets: dict):
        self.b = budgets
        self.peak = {"llama_ws_mb": 0, "llama_private_mb": 0, "self_rss_mb": 0, "gpu_used_mb": 0,
                     "min_available_mb": None}
        self.samples: list[dict] = []

    def sample(self) -> dict:
        s = {"t": round(time.time(), 1)}
        try:
            import psutil
            vm = psutil.virtual_memory()
            s["available_mb"] = int(vm.available / 2**20)
            s["self_rss_mb"] = int(psutil.Process().memory_info().rss / 2**20)
            for p in psutil.process_iter(["name"]):
                if (p.info.get("name") or "").lower().startswith("llama-server"):
                    mi = p.memory_info()
                    s["llama_ws_mb"] = int(mi.rss / 2**20)
                    s["llama_private_mb"] = int(getattr(mi, "private", mi.vms) / 2**20)
                    break
        except Exception:  # noqa: BLE001
            pass
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            s["gpu_used_mb"] = int(pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20)
        except Exception:  # noqa: BLE001
            pass
        for k in ("llama_ws_mb", "llama_private_mb", "self_rss_mb", "gpu_used_mb"):
            if k in s:
                self.peak[k] = max(self.peak[k], s[k])
        if "available_mb" in s:
            m = self.peak["min_available_mb"]
            self.peak["min_available_mb"] = s["available_mb"] if m is None else min(m, s["available_mb"])
        self.samples.append(s)
        self.samples = self.samples[-400:]
        return s

    def workers(self, s: dict, current: int, cap: int) -> tuple[int, str | None]:
        """Adaptive parallelism: halve under memory pressure, grow back when there is headroom.
        Returns (workers, stop_reason)."""
        b = self.b
        if s.get("llama_ws_mb", 0) + s.get("self_rss_mb", 0) > float(b["ram_mb"]):
            return current, "ram_budget"
        if s.get("gpu_used_mb", 0) > float(b["vram_mb"]):
            return current, "vram_budget"
        avail = s.get("available_mb")
        if avail is not None and avail < float(b["min_free_ram_mb"]):
            if current <= 1:
                return 1, "memory_pressure"
            return max(1, current // 2), None
        if avail is not None and avail > 2 * float(b["min_free_ram_mb"]) and current < cap:
            return current + 1, None
        return current, None


def server_info(backend) -> dict:
    """Slots and build of the running llama-server (needs the API key)."""
    try:
        r = backend.client.get(backend.url + "/props", timeout=3)
        p = r.json() if r.status_code == 200 else {}
    except Exception:  # noqa: BLE001
        p = {}
    build = p.get("build_info") or ""
    return {"slots": int(p.get("total_slots") or 1), "runtime": f"llama.cpp {build}".strip(),
            "model_path": p.get("model_path")}


# ----------------------------------------------------------------------------- store
def create_run(conn, cfg: dict, job_id: int | None = None) -> int:
    now = utcnow()
    with transaction(conn):
        cur = conn.execute("INSERT INTO hybrid_runs(job_id,mode,status,phase,config_json,progress_json,created_at,"
                           "updated_at) VALUES (?,?,?,?,?,?,?,?)", (job_id, cfg["mode"], "running", "init",
                                                                   json.dumps(cfg), "{}", now, now))
    return int(cur.lastrowid)


def update_run(conn, run_id: int, **fields) -> None:
    sets, args = [], []
    for k, v in fields.items():
        sets.append(f"{k}=?")
        args.append(json.dumps(v) if k.endswith("_json") else v)
    sets.append("updated_at=?")
    args += [utcnow(), run_id]
    with transaction(conn):
        conn.execute(f"UPDATE hybrid_runs SET {', '.join(sets)} WHERE id=?", args)


def get_run(conn, run_id: int) -> dict | None:
    r = conn.execute("SELECT id,job_id,mode,status,phase,config_json,progress_json,summary_json,created_at,updated_at,"
                     "activated_at,deactivated_at FROM hybrid_runs WHERE id=?", (run_id,)).fetchone()
    if not r:
        return None
    keys = ("id", "job_id", "mode", "status", "phase", "config", "progress", "summary", "created_at", "updated_at",
            "activated_at", "deactivated_at")
    d = dict(zip(keys, r))
    for k in ("config", "progress", "summary"):
        d[k] = json.loads(d[k]) if d[k] else None
    return d


def save_proposals(conn, run_id: int, rows: list[tuple[int, dict, dict, int]]) -> None:
    """rows: (content_id, pred, resolution, passes)."""
    now = utcnow()
    conn.executemany(
        """INSERT INTO hybrid_proposals(run_id,content_id,trusted_node,trusted_status,teacher_node,proposed_node,decision,
               reason,evidence_json,passes,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(run_id,content_id) DO UPDATE SET trusted_node=excluded.trusted_node,
               trusted_status=excluded.trusted_status, teacher_node=excluded.teacher_node,
               proposed_node=excluded.proposed_node, decision=excluded.decision, reason=excluded.reason,
               evidence_json=excluded.evidence_json, passes=excluded.passes, updated_at=excluded.updated_at""",
        [(run_id, c, (p or {}).get("node"), (p or {}).get("status"), r.get("teacher_node"), r.get("proposed_node"),
          r["decision"], r.get("reason"), json.dumps(r.get("evidence") or {}), n, now) for c, p, r, n in rows])


# ----------------------------------------------------------------------------- scope / selection
def scope_ids(conn, scope: dict, model: str, teacher_model: str) -> list[int]:
    from .agent import scope_ids as base_scope
    kind = scope.get("kind", "library")
    if kind == "new":
        ids = base_scope(conn, {"kind": "library"}, model, teacher_model)
        have = {r[0] for r in conn.execute(
            "SELECT c.id FROM contents c JOIN visual_observations v ON v.content_hash=c.blake3 "
            "WHERE v.model=? AND v.method='staged' AND v.method_version=? AND v.ok=1",
            (teacher_model, method_version("staged")))}
        return [c for c in ids if c not in have]
    if kind == "nodes":
        nodes = list(scope.get("nodes") or [])
        keep = {r[0] for r in conn.execute(
            "SELECT content_id FROM hierarchy_results WHERE sub_key IN (SELECT value FROM json_each(?)) "
            "OR root_key IN (SELECT value FROM json_each(?))", (json.dumps(nodes), json.dumps(nodes)))}
        ids = base_scope(conn, {"kind": "library"}, model, teacher_model)
        return [c for c in ids if c in keep]
    return base_scope(conn, scope, model, teacher_model)


def select(ids: list[int], all_ids: list[int], emb: np.ndarray, n: int, order: str) -> list[int]:
    if len(ids) <= n:
        return ids
    if order != "diverse":
        return ids[:n]
    idx = {c: i for i, c in enumerate(all_ids)}
    sub = [c for c in ids if c in idx]
    picks = LD.kcenter(emb[[idx[c] for c in sub]], n)
    return [sub[i] for i in picks]


# ----------------------------------------------------------------------------- the job
class HybridAgent:
    def __init__(self, conn, ctx: JobContext, data_dir: Path, cfg: dict, run_id: int | None = None):
        self.conn, self.ctx, self.data_dir = conn, ctx, Path(data_dir)
        self.cfg = config_with_defaults(cfg)
        self.run_id = run_id or create_run(conn, self.cfg, getattr(ctx, "job_id", None) or None)
        self.progress = (get_run(conn, self.run_id) or {}).get("progress") or {}
        self.res = Resources(self.cfg["budgets"])
        self.backend = None

    def _phase(self, phase: str, **extra) -> None:
        self.progress.update(extra)
        self.progress["phase"] = phase
        update_run(self.conn, self.run_id, phase=phase, progress_json=self.progress)

    def run(self) -> dict:
        conn, cfg = self.conn, self.cfg
        t_start = time.time()
        timings: dict[str, float] = {}
        t = time.time()
        update_run(conn, self.run_id, status="running")
        self._phase("select")
        emb_model = LD.model_name(conn)
        all_ids, emb = LD.embeddings(conn, model=emb_model)
        prot = LD.protected_ids(conn, all_ids, emb)
        tmodel = cfg["teacher"].get("model", "Qwen3-VL-4B-Instruct-Q4_K_M")
        scoped = [c for c in scope_ids(conn, cfg["scope"], emb_model, tmodel)
                  if cfg.get("include_protected") or c not in prot]
        self.protected = prot
        preds = LD.existing_predictions(conn)
        mode = cfg["mode"]
        if mode == "balanced":
            esc = {c: escalation_reason(preds.get(c)) for c in scoped}
            eligible = [c for c in scoped if esc[c]]
        else:
            esc, eligible = {}, list(scoped)
        chosen = select(eligible, all_ids, emb, int(cfg["budgets"]["max_images"]), cfg["order"]) \
            if mode != "fast" else []
        humans = human_nodes(conn, scoped)
        refs = references(conn, all_ids, emb, chosen) if chosen else {}
        timings["select"] = round(time.time() - t, 2)
        self.progress.update(scope=len(scoped), protected_excluded=len(prot), eligible=len(eligible),
                             selected=len(chosen), done=0, cached=0, analyzed=0, failures=0, decisions={})
        # untouched images in scope: the trusted result is kept (fast mode: all of them)
        keep = [c for c in scoped if c not in set(chosen)]
        with transaction(conn):
            save_proposals(conn, self.run_id, [(c, preds.get(c), {
                "decision": "keep", "proposed_node": (preds.get(c) or {}).get("node"),
                "reason": "fast mode: trusted result" if mode == "fast" else "well supported; not escalated",
                "evidence": {"human_node": humans.get(c)}}, 0) for c in keep])
        self.progress["kept_without_teacher"] = len(keep)
        stop = None
        if chosen:
            stop = self._analyze(chosen, preds, humans, refs, timings)
        t = time.time()
        self._phase("summarize")
        summary = summarize(conn, self.run_id)
        summary.update(stop_reason=stop or "completed", timings=timings, runtime_s=round(time.time() - t_start, 1),
                       resources={"peak": self.res.peak, "samples": self.res.samples[-60:]},
                       escalation=dict(_count(v for v in esc.values() if v)) if esc else None,
                       hybrid_version=HYBRID_VERSION, never_activated_automatically=True)
        timings["summarize"] = round(time.time() - t, 2)
        status = "completed" if stop in (None, "max_runtime") else "stopped"
        update_run(conn, self.run_id, status=status, phase="done", progress_json=self.progress, summary_json=summary)
        return summary

    def _analyze(self, chosen, preds, humans, refs, timings) -> str | None:
        conn, cfg = self.conn, self.cfg
        t = time.time()
        self._phase("teacher")
        self.backend = T.LlamaCppBackend(cfg["teacher"]["url"], cfg["teacher"]["model"], timeout=300)
        info = server_info(self.backend)
        self.progress["runtime"] = info
        model = cfg["teacher"]["model"]
        hashes = {c: h for c, h in conn.execute(
            "SELECT id, blake3 FROM contents WHERE id IN (SELECT value FROM json_each(?))", (json.dumps(chosen),))}
        paths = LD.thumb_paths(conn, self.data_dir, chosen)
        db_lock = threading.Lock()

        def original(cid):
            with db_lock:
                from ..db.database import connect
                c2 = connect(self.ctx.db_path) if getattr(self.ctx, "db_path", None) else conn
                try:
                    return original_jpeg(c2, cid)
                finally:
                    if c2 is not conn:
                        c2.close()
        an = Analyzer(self.backend, cfg["budgets"], bool(cfg["hires"]), original, cfg.get("focused", "auto"))
        cap = info["slots"] if cfg["parallel"] == "auto" else max(1, min(int(cfg["parallel"]), info["slots"]))
        workers = cap
        stop = None
        chunk = int(cfg["chunk"])
        started = time.time()
        chosen_set = set(chosen)                         # resume: chosen images with a proposal are done
        done_ids = {r[0] for r in conn.execute("SELECT content_id FROM hybrid_proposals WHERE run_id=?",
                                               (self.run_id,)) if r[0] in chosen_set}
        todo = [c for c in chosen if c not in done_ids]
        self.progress["done"] = len(chosen) - len(todo)
        for i in range(0, len(todo), chunk):
            self.ctx.check()
            if time.time() - started > float(cfg["budgets"]["max_runtime_s"]):
                stop = "max_runtime"
                break
            s = self.res.sample()
            workers, stop = self.res.workers(s, workers, cap)
            if stop:
                break
            part = [c for c in todo[i:i + chunk] if c in paths]
            have = cached(conn, {c: hashes[c] for c in part}, model)
            thumbs = {}
            for c in part:
                try:
                    thumbs[c] = T.thumb_jpeg(Path(paths[c]))
                except Exception:  # noqa: BLE001
                    pass

            def one(c):
                return c, an.analyze(c, thumbs[c], preds.get(c), have.get(c, {}), humans.get(c), refs)
            with ThreadPoolExecutor(workers) as ex:
                results = list(ex.map(one, [c for c in part if c in thumbs]))
            rows, props = [], []
            for c, (new, r) in results:
                rows += [(c, hashes[c], o) for o in new.values()]
                passes = len([k for k in (have.get(c, {}) | new) if not k.startswith("verify_person")])
                ev = {"human_node": r.get("human_node"), "contradictions": r.get("contradictions"),
                      "alternatives": r.get("alternatives"), "candidate_node": r.get("candidate_node"),
                      "observations": {k: _brief(o) for k, o in (have.get(c, {}) | new).items()},
                      "escalation": escalation_reason(preds.get(c)), "reference": refs.get(c),
                      "cached_keys": sorted(have.get(c, {})), "new_keys": sorted(new),
                      "evaluation_only": c in self.protected}
                props.append((c, preds.get(c), {**r, "evidence": ev}, passes))
                self.progress["cached"] = self.progress.get("cached", 0) + (0 if new else 1)
                self.progress["analyzed"] = self.progress.get("analyzed", 0) + (1 if new else 0)
                prim = primary(have.get(c, {}) | new)
                self.progress["failures"] = self.progress.get("failures", 0) + (0 if prim else 1)
                d = self.progress.setdefault("decisions", {})
                d[r["decision"]] = d.get(r["decision"], 0) + 1
            with transaction(conn):
                store(conn, rows, model, info["runtime"])
                save_proposals(conn, self.run_id, props)
            self.progress["done"] = self.progress.get("done", 0) + len(part)
            self.progress.update(calls=dict(an.calls), workers=workers, memory=s,
                                 images_per_minute=round(60 * self.progress["done"] / max(1, time.time() - started), 1))
            self._phase("teacher")
            self.ctx.progress(self.progress["done"], len(chosen), stage="hybrid",
                              message=f"{self.progress['done']}/{len(chosen)} images, {workers} parallel")
            self.ctx.checkpoint({"run_id": self.run_id})
        timings["teacher"] = round(time.time() - t, 2)
        self.progress["calls"] = dict(an.calls)
        return stop


def _brief(o: dict) -> dict:
    keep = ("method", "resolution", "image_source", "ok", "broad", "node", "seconds", "image_kind", "specific",
            "visible_content", "evidence", "alternative", "attributes", "winner", "consistent", "answer", "answers",
            "error", "cached", "subject", "self_reported_confidence")
    return {k: o[k] for k in keep if k in o}


def _count(it):
    from collections import Counter
    return Counter(it)


def summarize(conn, run_id: int) -> dict:
    rows = conn.execute("SELECT content_id, trusted_node, teacher_node, proposed_node, decision, review_state, "
                        "evidence_json, passes, review_node FROM hybrid_proposals WHERE run_id=?", (run_id,)).fetchall()
    dec = _count(r[4] for r in rows)
    changed = [r for r in rows if r[4] in ("fill", "correct", "refine") and r[3] and r[3] != r[1]]
    trans = _count(f"{r[1] or 'Needs review'} -> {r[3]}" for r in changed)
    by_node_before = _count((r[1] or "review") for r in rows)
    by_node_after = _count(effective_node(r[1], r[3], r[4], r[5], r[8], json.loads(r[6]).get("human_node")) or "review"
                           for r in rows)
    return {"images": len(rows), "decisions": dict(dec), "proposed_changes": len(changed),
            "transitions": dict(trans.most_common(40)), "before": dict(by_node_before), "after": dict(by_node_after),
            "teacher_passes": sum(r[7] for r in rows)}


# ----------------------------------------------------------------------------- activation
CHANGING = ("fill", "correct", "refine")


def effective_node(trusted, proposed, decision, review_state, review_node, human_node, include_auto=True):
    """What the organization would use if the run were active."""
    if human_node:
        return human_node
    if review_state in ("rejected", "excluded"):
        return trusted
    if review_state in ("approved", "corrected") and review_node:
        return review_node
    if review_state == "approved" and proposed:
        return proposed
    if include_auto and decision in CHANGING and proposed:
        return proposed
    return trusted


def active_run_id(conn) -> int | None:
    r = conn.execute("SELECT value_json FROM settings WHERE key=?", (ACTIVE_KEY,)).fetchone()
    return (json.loads(r[0]) or {}).get("run_id") if r else None


def planned_changes(conn, run_id: int, include_auto: bool = True) -> list[tuple[int, str, str | None, str]]:
    """(content_id, node, trusted_node, why) for every proposal that would change the organization."""
    out = []
    for cid, tn, pn, dec, rs, rn, ej in conn.execute(
            "SELECT content_id, trusted_node, proposed_node, decision, review_state, review_node, evidence_json "
            "FROM hybrid_proposals WHERE run_id=?", (run_id,)):
        ev = json.loads(ej)
        if ev.get("human_node"):
            continue                                  # human decisions are applied by manual_decisions, untouched
        node = effective_node(tn, pn, dec, rs, rn, None, include_auto)
        if node and node != "review" and node != tn:
            out.append((int(cid), node, tn, f"{rs if rs != 'auto' else dec}"))
    return out


def _overlay(conn, run_id: int) -> dict:
    from ..ai.hierarchy import NODES, ensure_taxonomy
    cfg = (get_run(conn, run_id) or {}).get("config") or {}
    changes = [c for c in planned_changes(conn, run_id, bool(cfg.get("activation_include_auto", True)))
               if c[1] in NODES]
    humans = human_nodes(conn, [c[0] for c in changes])      # decisions made after the run also win
    changes = [c for c in changes if c[0] not in humans]
    nodes = ensure_taxonomy(conn)
    tax_ids = json.dumps(list(nodes.values()))
    now = utcnow()
    with transaction(conn):
        for cid, node, _tn, why in changes:
            row = conn.execute("SELECT root_key, sub_key, status, reason, result_json FROM hierarchy_results "
                               "WHERE content_id=?", (cid,)).fetchone()
            if not row:
                continue
            res = json.loads(row[4])
            root = node.split("/", 1)[0]
            sub = node if "/" in node else None
            res["hybrid_overlay"] = {"run_id": run_id, "previous": {"root": row[0], "sub": row[1], "status": row[2],
                                                                     "reason": row[3]}, "why": why, "applied_at": now}
            res["root"], res["sub"], res["status"] = root, sub, "specific" if sub else "broad"
            reason = f"Hybrid analysis run #{run_id} ({why}); was {row[1] or row[0] or 'Needs review'}"
            conn.execute("UPDATE hierarchy_results SET root_key=?, sub_key=?, status=?, reason=?, result_json=?, "
                         "updated_at=? WHERE content_id=?", (root, sub, res["status"], reason,
                                                             json.dumps(res, separators=(",", ":")), now, cid))
            conn.execute("""DELETE FROM content_categories WHERE source='hier' AND state='auto' AND content_id=?
                            AND category_id IN (SELECT value FROM json_each(?))""", (cid, tax_ids))
            conn.executemany("""INSERT INTO content_categories(content_id,category_id,score,source,state,updated_at)
                                VALUES (?,?,?,'hier','auto',?) ON CONFLICT(content_id,category_id) DO NOTHING""",
                             [(cid, nodes[k], None, now) for k in (root, sub) if k])
    return {"changed": len(changes)}


def activation_block(conn, run: dict) -> str | None:
    """Why a run may not be activated (None = allowed). Both the run AND its job must have completed: a cancel that
    lands after the last image still marks the job cancelled, and an interrupted job must never activate."""
    if run["status"] not in ("completed", "rolled_back", "active"):
        return f"only completed runs can be activated (run #{run['id']} is {run['status']})"
    if run.get("job_id"):
        j = conn.execute("SELECT state FROM jobs WHERE id=?", (run["job_id"],)).fetchone()
        if j is None or j[0] != "completed":
            return f"run #{run['id']}'s job is {j[0] if j else 'missing'}; only completed jobs can be activated"
    return None


def activate(conn, run_id: int) -> dict:
    run = get_run(conn, run_id)
    if not run:
        raise LookupError("run not found")
    why = activation_block(conn, run)
    if why:
        raise PermissionError(why)
    from . import activation as LA
    if LA.active_model_id(conn):                      # one experimental overlay at a time
        LA.rollback(conn)
    prev = active_run_id(conn)
    now = utcnow()
    with transaction(conn):
        if prev and prev != run_id:
            conn.execute("UPDATE hybrid_runs SET status='rolled_back', deactivated_at=? WHERE id=?", (now, prev))
        conn.execute("DELETE FROM settings WHERE key=?", (ACTIVE_KEY,))
    from ..ai import hierarchy as H
    H.evaluate(conn, need_model=False)                # clean trusted rows first (cached evidence only)
    with transaction(conn):
        conn.execute("INSERT OR REPLACE INTO settings(key,value_json) VALUES (?,?)",
                     (ACTIVE_KEY, json.dumps({"run_id": run_id, "activated_at": now})))
        conn.execute("UPDATE hybrid_runs SET status='active', activated_at=?, deactivated_at=NULL WHERE id=?",
                     (now, run_id))
    out = _overlay(conn, run_id)
    return {"active": run_id, "previous": prev, **out, "archive_previews": "stale (preview again)"}


def rollback(conn) -> dict:
    rid = active_run_id(conn)
    now = utcnow()
    with transaction(conn):
        conn.execute("DELETE FROM settings WHERE key=?", (ACTIVE_KEY,))
        if rid:
            conn.execute("UPDATE hybrid_runs SET status='rolled_back', deactivated_at=? WHERE id=?", (now, rid))
    from ..ai import hierarchy as H
    H.evaluate(conn, need_model=False)
    return {"rolled_back": rid, "active": None}


def reapply_if_active(conn, content_ids=None) -> dict | None:
    rid = active_run_id(conn)
    if not rid:
        return None
    try:
        return _overlay(conn, rid)
    except Exception:  # noqa: BLE001  a broken overlay must never break re-evaluation
        return None


# ----------------------------------------------------------------------------- group review
GROUP_SIM = 0.80
MAX_GROUP = 60


def review_groups(conn, run_id: int, *, only_disagreements: bool = False, include_reviewed: bool = False,
                  limit: int = 60) -> dict:
    """Groups of proposals with the same proposed destination and similar appearance, with representatives
    and likely exceptions. Similar appearance never means duplicate; uninspected members stay unverified."""
    from .groups import _clusters
    rows = conn.execute("SELECT content_id, trusted_node, teacher_node, proposed_node, decision, review_state, "
                        "review_node, evidence_json FROM hybrid_proposals WHERE run_id=?", (run_id,)).fetchall()
    items = []
    for cid, tn, te, pn, dec, rs, rn, ej in rows:
        ev = json.loads(ej)
        if ev.get("human_node") or ev.get("evaluation_only") or dec in ("keep",):
            continue
        if not include_reviewed and rs != "auto":
            continue
        target = pn if dec in CHANGING or dec == "confirm" else ev.get("candidate_node") or te
        if not target:
            continue
        disagree = dec in ("unresolved", "blocked") or (target != tn)
        if only_disagreements and not disagree:
            continue
        items.append({"content_id": int(cid), "trusted_node": tn, "teacher_node": te, "target": target,
                      "decision": dec, "review_state": rs, "disagreement": disagree,
                      "contradictions": ev.get("contradictions") or [],
                      "visible": ((ev.get("observations") or {}).get("staged@th") or {}).get("visible_content")})
    if not items:
        return {"groups": [], "total": 0}
    ids, emb = LD.embeddings(conn, [i["content_id"] for i in items])
    idx = {c: k for k, c in enumerate(ids)}
    by_target: dict[str, list[dict]] = {}
    for it in items:
        if it["content_id"] in idx:
            by_target.setdefault(it["target"], []).append(it)
    groups = []
    for target, members in by_target.items():
        E = emb[[idx[m["content_id"]] for m in members]]
        clusters = _clusters(E, GROUP_SIM) if len(members) >= 3 else []
        used = {j for cl in clusters for j in cl}
        rest = [j for j in range(len(members)) if j not in used]
        parts = [cl for cl in clusters] + ([rest] if rest else [])
        for p_i, cl in enumerate(parts):
            for s in range(0, len(cl), MAX_GROUP):
                part = cl[s:s + MAX_GROUP]
                ms = [members[j] for j in part]
                C = E[part]
                cen = C.mean(axis=0)
                cen /= max(1e-9, float(np.linalg.norm(cen)))
                sims = C @ cen
                order = np.argsort(-sims)
                reps = [ms[j]["content_id"] for j in order[:8]]
                exc = [ms[j]["content_id"] for j in range(len(ms))
                       if ms[j]["decision"] in ("unresolved", "blocked") or ms[j]["contradictions"]
                       or float(sims[j]) < 0.70 or (ms[j]["teacher_node"] and ms[j]["teacher_node"] != target)]
                gid = "g" + hashlib.sha1(f"{run_id}:{target}:{sorted(m['content_id'] for m in ms)}".encode()
                                         ).hexdigest()[:10]
                groups.append({"id": gid, "target": target, "size": len(ms), "visual": p_i < len(clusters),
                               "members": [m["content_id"] for m in ms], "representatives": reps,
                               "exceptions": exc, "disagreements": sum(m["disagreement"] for m in ms),
                               "decisions": dict(_count(m["decision"] for m in ms)),
                               "trusted": dict(_count(m["trusted_node"] or "review" for m in ms)),
                               "examples": [{"content_id": m["content_id"], "visible": m["visible"],
                                             "trusted_node": m["trusted_node"], "decision": m["decision"],
                                             "contradictions": m["contradictions"]} for m in ms[:3]]})
    groups.sort(key=lambda g: (-g["disagreements"], -g["size"]))
    return {"groups": groups[:limit], "total": len(groups),
            "note": "Similar appearance is not duplication. Approving a group records a group decision; members "
                    "you did not inspect are not individually human-verified."}


def review(conn, run_id: int, members: list[int], action: str, *, node: str | None = None,
           exclude: list[int] | None = None, attributes: dict | None = None, group_id: str | None = None) -> dict:
    """Group review actions: approve | reject | correct | leave. Excluded members are marked 'excluded' (trusted
    result kept). Human decisions are never changed here."""
    from ..ai.hierarchy import NODES
    if action not in ("approve", "reject", "correct", "leave"):
        raise ValueError("unknown action")
    if action == "correct" and node not in NODES:
        raise ValueError("unknown destination")
    exclude = set(exclude or [])
    now = utcnow()
    state = {"approve": "approved", "reject": "rejected", "correct": "corrected", "leave": "auto"}[action]
    changed = 0
    with transaction(conn):
        for cid in members:
            r = conn.execute("SELECT decision, proposed_node, evidence_json FROM hybrid_proposals WHERE run_id=? AND "
                             "content_id=?", (run_id, cid)).fetchone()
            if not r or json.loads(r[2]).get("human_node"):
                continue
            ev = json.loads(r[2])
            info = json.dumps({"group": group_id, "action": action, "at": now, "attributes": attributes or {},
                               "provenance": "group_review", "individually_inspected": False})
            if cid in exclude:
                conn.execute("UPDATE hybrid_proposals SET review_state='excluded', review_node=NULL, review_json=?, "
                             "updated_at=? WHERE run_id=? AND content_id=?", (info, now, run_id, cid))
            else:
                rn = node if action == "correct" else (r[1] or ev.get("candidate_node")) if action == "approve" else None
                conn.execute("UPDATE hybrid_proposals SET review_state=?, review_node=?, review_json=?, updated_at=? "
                             "WHERE run_id=? AND content_id=?", (state, rn, info, now, run_id, cid))
            changed += 1
    return {"updated": changed, "excluded": len(exclude & set(members)), "state": state}


# ----------------------------------------------------------------------------- comparison against human labels
def compare(conn, run_ids: dict[str, int], ids: list[int] | None = None) -> dict:
    """Development diagnostics on human-verified learning labels (never the held-out split)."""
    hum = {h.content_id: h.node for h in LD.human_labels(conn) if h.node}
    out = {}
    for name, rid in run_ids.items():
        rows = {int(c): (tn, te, pn, dec, json.loads(ej)) for c, tn, te, pn, dec, ej in conn.execute(
            "SELECT content_id, trusted_node, teacher_node, proposed_node, decision, evidence_json FROM "
            "hybrid_proposals WHERE run_id=?", (rid,))}
        keys = [c for c in hum if c in rows and (ids is None or c in ids)]

        def score(pick):
            ans = {c: pick(rows[c]) for c in keys}
            answered = [c for c in keys if ans[c] and ans[c] != "review"]
            broad = sum(LD.root_of(ans[c]) == LD.root_of(hum[c]) for c in answered)
            exact = sum(ans[c] == hum[c] for c in answered)
            return {"n": len(keys), "answered": len(answered), "abstained": len(keys) - len(answered),
                    "broad_correct": broad, "exact_correct": exact,
                    "broad_precision": round(broad / max(1, len(answered)), 3)}
        out[name] = {"trusted": score(lambda r: r[0]),
                     "teacher_only": score(lambda r: r[1]),
                     "hybrid": score(lambda r: r[2] if r[3] in CHANGING + ("confirm", "keep", "blocked") else
                                     (r[0] if r[3] == "unresolved" and r[0] else None)),
                     "hybrid_strict": score(lambda r: r[2] if r[3] != "unresolved" else None)}
        corr, regr = [], []
        for c in keys:
            tn, te, pn, dec, _ = rows[c]
            if dec in CHANGING and pn != tn:
                (corr if LD.root_of(pn) == LD.root_of(hum[c]) else regr).append(c)
        out[name]["proposed_changes_on_labelled"] = {"correct": corr, "wrong": regr}
    return out


# ----------------------------------------------------------------------------- job
@register("hybrid")
def run_job(ctx: JobContext) -> None:
    from ..ai.models import manager, model_lock
    from ..db.database import connect
    conn = connect(ctx.db_path)
    agent = None
    try:
        params = dict(ctx.params or {})
        ck = ctx.get_checkpoint() or {}
        try:                                       # no other large GPU model alongside the vision server
            manager().unload_all()
        except Exception:  # noqa: BLE001
            pass
        with model_lock:
            agent = HybridAgent(conn, ctx, Path(ctx.db_path).parent, params.get("config") or {},
                                run_id=ck.get("run_id") or params.get("run_id"))
            ctx.checkpoint({"run_id": agent.run_id})
            agent.run()
    except Exception as exc:
        from ..jobs.context import JobCancelled
        if agent is not None:
            update_run(conn, agent.run_id, status="cancelled" if isinstance(exc, JobCancelled) else "failed",
                       phase="done", progress_json=agent.progress,
                       summary_json={"error": str(exc)[:500], **summarize(conn, agent.run_id)})
        raise
    finally:
        if agent is not None and agent.backend is not None:
            agent.backend.close()
        conn.close()
