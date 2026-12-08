"""Autonomous learning job (kind ``autolearn``): a deterministic, resumable state machine.

    init -> [select -> label -> verify -> accept -> train -> evaluate -> decide] x rounds -> done

Permitted operations only: read cached evidence, run the local teacher on app-owned thumbnails, write
teacher_labels / learning_labels / learning_models and the run row. It never writes calibration_items,
hierarchy_results, duplicate tables, archives or settings, and it never activates a model (activation is a
separate, explicit person action: learning/activation.py).

Termination: max rounds, max images, max runtime, RAM budget, plateau (no retained improvement), too few new
accepted labels, empty pool, cancel. Pause/cancel come from the job runner (ctx.check()).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from ..jobs.context import JobContext
from ..jobs.registry import register
from . import acceptance as A
from . import classifiers as C
from . import data as LD
from . import evaluation as E
from . import store as S
from . import teacher as T

STATES = ("init", "select", "label", "verify", "accept", "train", "evaluate", "decide", "done")

STRATEGIES = {
    "fast": {"first_round": 60, "per_round": 60, "verify_pairs": False,
             "algos": [("logreg_prior", {"l2": 10.0})]},
    "balanced": {"first_round": 100, "per_round": 150, "verify_pairs": True,
                 "algos": [("logreg_prior", {"l2": 10.0}), ("logreg_prior", {"l2": 3.0}), ("prototype", {})]},
    "deep": {"first_round": 150, "per_round": 200, "verify_pairs": True,
             "algos": [("logreg_prior", {"l2": 10.0}), ("logreg_prior", {"l2": 3.0}), ("logreg_prior", {"l2": 30.0}),
                       ("prototype", {}), ("knn", {"k": 7}), ("logreg", {"l2": 1.0})]},
}
INVOLVEMENT = {"minimal": {"min_confidence": "medium", "allow_teacher_verified": True},
               "balanced": {"min_confidence": "medium", "allow_teacher_verified": True},
               "careful": {"min_confidence": "high", "allow_teacher_verified": False}}
DEFAULTS = {
    "scope": {"kind": "library"},
    "strategy": "balanced",
    "teacher": {"backend": "transformers", "model": "Qwen/Qwen3-VL-2B-Instruct", "batch": 8},
    "budgets": {"max_images": 500, "max_rounds": 3, "max_runtime_s": 3 * 3600, "ram_mb": 12000, "vram_mb": 7000},
    "involvement": "balanced",
    "min_new_accepted": 10,
    "patience": 1,
    "max_churn": 0.15,
}
MAX_CLASS_LOSS = 1


def config_with_defaults(cfg: dict | None) -> dict:
    out = json.loads(json.dumps(DEFAULTS))
    for k, v in (cfg or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k].update(v)
        else:
            out[k] = v
    if out["strategy"] not in STRATEGIES:
        raise ValueError(f"unknown strategy {out['strategy']}")
    if out["involvement"] not in INVOLVEMENT:
        raise ValueError(f"unknown involvement {out['involvement']}")
    b = out["budgets"]
    b["max_images"] = max(1, min(int(b["max_images"]), 5000))
    b["max_rounds"] = max(1, min(int(b["max_rounds"]), 10))
    return out


# ----------------------------------------------------------------------------- scope
def scope_ids(conn, scope: dict, model: str, teacher_model: str) -> list[int]:
    kind = scope.get("kind", "library")
    ids = [r[0] for r in conn.execute("SELECT content_id FROM embeddings WHERE model=? ORDER BY content_id", (model,))]
    keep: set[int] | None = None
    if kind == "sources":
        args, q = [], "SELECT DISTINCT content_id FROM files WHERE content_id IS NOT NULL AND status<>'missing'"
        if scope.get("source_ids"):
            q += f" AND source_id IN ({','.join('?' * len(scope['source_ids']))})"
            args += [int(x) for x in scope["source_ids"]]
        if scope.get("folder"):
            q += " AND (lower(dir_path)=lower(?) OR lower(dir_path) LIKE lower(?) ESCAPE '\\')"
            f = str(scope["folder"]).rstrip("\\/")
            args += [f, f.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "\\%"]
        keep = {r[0] for r in conn.execute(q, args)}
    elif kind == "new":
        keep = set(ids) - {r[0] for r in conn.execute(
            "SELECT DISTINCT content_id FROM teacher_labels WHERE model=? AND prompt_version=? AND ok=1",
            (teacher_model, T.PROMPT_VERSION))}
    elif kind == "needs_review":
        keep = {r[0] for r in conn.execute("SELECT content_id FROM hierarchy_results WHERE status='ambiguous'")}
    elif kind == "domains":
        doms = list(scope.get("domains") or [])
        keep = {r[0] for r in conn.execute(
            f"SELECT content_id FROM hierarchy_results WHERE root_key IN ({','.join('?' * len(doms))})", doms)} if doms else set()
    elif kind == "conflicts":
        keep = {c for c, p in LD.existing_predictions(conn).items()
                if p["person_conflict"] or (p["root"] and p["root_candidate"] and p["root"] != p["root_candidate"])}
    elif kind == "ids":
        keep = {int(x) for x in scope.get("content_ids") or []}
    return ids if keep is None else [c for c in ids if c in keep]


# ----------------------------------------------------------------------------- helpers
class Budget:
    def __init__(self, cfg: dict, started: float):
        self.cfg, self.started = cfg["budgets"], started

    def runtime_exceeded(self) -> bool:
        return time.time() - self.started > float(self.cfg["max_runtime_s"])

    def ram_exceeded(self) -> bool:
        try:
            import psutil
            return psutil.Process().memory_info().rss / 2**20 > float(self.cfg["ram_mb"])
        except Exception:  # noqa: BLE001
            return False


def make_teacher(cfg: dict, models_dir: Path) -> T.TeacherBackend:
    t = cfg["teacher"]
    if t["backend"] == "llama.cpp":
        return T.LlamaCppBackend(t.get("url", "http://127.0.0.1:8791"), t.get("model", "Qwen3-VL-4B-Instruct-Q4_K_M"))
    if t["backend"] == "transformers":
        import os
        os.environ.setdefault("HF_HOME", str(models_dir / "hf"))
        cache = os.environ.get("IMAGEVAULT_TEACHER_HF")      # optional separate teacher weight cache (hub dir)
        return T.TransformersQwenBackend(t.get("model", "Qwen/Qwen3-VL-2B-Instruct"), cache_dir=cache)
    if t["backend"] == "replay":     # tests / offline re-analysis: labels from a JSONL benchmark file
        return ReplayTeacher(Path(t["path"]), t.get("model", "replay"))
    raise ValueError(f"unknown teacher backend {t['backend']}")


class ReplayTeacher(T.TeacherBackend):
    """Deterministic teacher backed by recorded outputs ({content_id, label, verify_pair?, verify_person?}).
    Used by tests and to re-run learning on recorded teacher output without GPU inference."""
    name = "replay"

    def __init__(self, path: Path, model_id: str):
        self.model_id = model_id
        self.rows = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                self.rows[int(r["content_id"])] = r
        self.current: int | None = None

    def for_content(self, cid: int) -> T.TeacherResult:
        r = self.rows.get(cid)
        if not r or not r.get("label"):
            return T.TeacherResult(False, None, "", "no recorded output")
        lab, err = T.validate({**r["label"], **(r["label"].get("attributes") or {})}) \
            if "attributes" in r["label"] else T.validate(r["label"])
        return T.TeacherResult(lab is not None, lab, json.dumps(r["label"])[:500], err, float(r.get("seconds", 0)))

    def recorded_verification(self, cid: int) -> dict:
        r = self.rows.get(cid) or {}
        out = {}
        if r.get("verify_pair"):
            out["pair"] = r["verify_pair"]
        if r.get("verify_person"):
            out["person"] = r["verify_person"]
        return out


def library_predict(space: E.Space, model, ids: list[int], classes: list[str], spec: E.ModelSpec,
                    preds: dict[int, dict]) -> dict[int, dict]:
    """Guarded candidate roots for ``ids``. Guards: abstain -> trusted; trusted person conflict -> trusted;
    confident person detection never moves into a no-person root."""
    out = {}
    for i in range(0, len(ids), 2048):
        chunk = ids[i:i + 2048]
        for cid, d in zip(chunk, E.predict(space, model, chunk, classes, spec)):
            p = preds.get(cid, {})
            trusted = p.get("root") or "review"
            root, guard = d.label, None
            if root == "review":
                root, guard = trusted, "abstained"
            elif p.get("person_conflict"):
                root, guard = trusted, "person_conflict"
            elif A.person_evidence(p) == "confident" and root in A.NO_PERSON_ROOTS | {"art"} \
                    and trusted not in A.NO_PERSON_ROOTS | {"art"}:
                root, guard = trusted, "confident_person"
            out[cid] = {"root": root, "trusted": trusted, "candidate_top": d.top, "p": round(d.p, 4),
                        "margin": round(d.margin, 4), "guard": guard}
    return out


def transitions(lib: dict[int, dict]) -> dict:
    changed = {c: v for c, v in lib.items() if v["root"] != v["trusted"]}
    pairs: dict[str, int] = {}
    for v in changed.values():
        key = f"{v['trusted']} -> {v['root']}"
        pairs[key] = pairs.get(key, 0) + 1
    person_moves = [c for c, v in changed.items() if v["guard"] is None and v["trusted"] in A.PERSON_ROOTS
                    and v["root"] in A.NO_PERSON_ROOTS]
    return {"changed": len(changed), "total": len(lib), "churn": round(len(changed) / max(1, len(lib)), 4),
            "transitions": dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:40]),
            "guards": {g: sum(v["guard"] == g for v in lib.values()) for g in ("abstained", "person_conflict",
                                                                               "confident_person")},
            "person_to_no_person": len(person_moves),
            "examples": {k: [c for c, v in changed.items() if f"{v['trusted']} -> {v['root']}" == k][:12]
                         for k in list(dict(sorted(pairs.items(), key=lambda kv: -kv[1])))[:10]}}


# ----------------------------------------------------------------------------- the job
class Agent:
    def __init__(self, conn, ctx: JobContext, data_dir: Path, models_dir: Path, config: dict, run_id: int | None = None,
                 teacher: T.TeacherBackend | None = None):
        self.conn, self.ctx, self.data_dir, self.models_dir = conn, ctx, Path(data_dir), Path(models_dir)
        self.cfg = config_with_defaults(config)
        self.strategy = STRATEGIES[self.cfg["strategy"]]
        self.inv = INVOLVEMENT[self.cfg["involvement"]]
        self.run_id = run_id or S.create_run(conn, self.cfg, getattr(ctx, "job_id", None))
        self._teacher = teacher
        self.started = time.time()
        self.budget = Budget(self.cfg, self.started)
        ck = ctx.get_checkpoint() or {}
        self.ck = ck if ck.get("run_id") == self.run_id else {"run_id": self.run_id, "state": "init", "round": 0,
                                                             "selected": [], "history": [], "retained": None,
                                                             "labelled": 0, "stale_rounds": 0}
        self.progress = {"teacher_labels": 0, "teacher_failures": 0, "accepted": 0, "rejected": 0, "unresolved": 0,
                         "by_provenance": {}, "disagreements": 0, "verifications": 0, "images_per_minute": None,
                         "teacher_seconds": 0.0}

    # -- plumbing
    @property
    def teacher(self) -> T.TeacherBackend:
        if self._teacher is None:
            from ..ai.models import model_lock
            with model_lock:
                self._teacher = make_teacher(self.cfg, self.models_dir)
        return self._teacher

    def _save(self, state: str, **summary) -> None:
        self.ck["state"] = state
        self.ctx.checkpoint(self.ck)
        fields = {"state": state, "round": self.ck["round"], "progress_json": self.progress}
        if summary:
            fields["summary_json"] = summary
        S.update_run(self.conn, self.run_id, **fields)

    def _load(self):
        self.model = LD.model_name(self.conn)
        self.ids, self.emb = LD.embeddings(self.conn, model=self.model)
        self.preds = LD.existing_predictions(self.conn)
        self.protected = LD.protected_ids(self.conn, self.ids, self.emb)
        self.humans = LD.human_labels(self.conn)
        self.space = E.Space(self.ids, self.emb, LD.dup_groups(self.conn),
                             {c: p["root_scores"] for c, p in self.preds.items()})
        from ..ai.hierarchy import ROOTS
        self.classes = list(ROOTS)
        self.anchors = {h.content_id: h.root for h in self.humans if h.content_id not in self.protected}
        self.trusted_eval = E.score({c: (self.preds.get(c, {}).get("root") or "review") for c in self.anchors},
                                    self.anchors)
        tm = self.cfg["teacher"].get("model", "")
        self.scope = [c for c in scope_ids(self.conn, self.cfg["scope"], self.model, tm)
                      if c not in self.protected and c not in self.anchors]

    # -- main loop
    def run(self) -> dict:
        self._load()
        b = self.cfg["budgets"]
        stop = None
        S.update_run(self.conn, self.run_id, status="running")
        self.ctx.log("info", "autolearn start", run_id=self.run_id, scope=len(self.scope),
                     anchors=len(self.anchors), protected=len(self.protected))
        while stop is None:
            self.ctx.check()
            if self.ck["round"] >= b["max_rounds"]:
                stop = "max_rounds"
                break
            if self.ck["labelled"] >= b["max_images"]:
                stop = "max_images"
                break
            if self.budget.runtime_exceeded():
                stop = "max_runtime"
                break
            if self.ck["state"] in ("init", "decide", "done"):
                self.ck["round"] += 1
                self.ck["selected"] = []
            rnd = self.ck["round"]
            if not self.ck["selected"]:
                self._save("select")
                self.ck["selected"] = self.select(rnd)
                if not self.ck["selected"]:
                    stop = "pool_exhausted"
                    break
            self._save("label")
            new = self.label(rnd)
            self._save("accept")
            accepted_new = self.accept(rnd)
            self._save("train")
            outcome = self.train_and_decide(rnd)
            self.ck["history"].append({"round": rnd, "selected": len(self.ck["selected"]), "labelled": new,
                                       "accepted_new": accepted_new, **outcome})
            self._save("decide")
            if outcome["retained"]:
                self.ck["stale_rounds"] = 0
            else:
                self.ck["stale_rounds"] += 1
            if self.ck["stale_rounds"] >= int(self.cfg["patience"]) and rnd >= 2:
                stop = "plateau"
            elif accepted_new < int(self.cfg["min_new_accepted"]) and rnd >= 2:
                stop = "insufficient_new_evidence"
            elif self.budget.ram_exceeded():
                stop = "ram_budget"
        summary = {"stop_reason": stop, "rounds": self.ck["history"], "retained_model": self.ck["retained"],
                   "trusted_baseline": self.trusted_eval.summary(), "anchors": len(self.anchors),
                   "protected": len(self.protected), "scope_images": len(self.scope),
                   "runtime_s": round(time.time() - self.started, 1)}
        self._save("done", **summary)
        S.update_run(self.conn, self.run_id, status="completed")
        return summary

    # -- states
    def select(self, rnd: int) -> list[int]:
        b = self.cfg["budgets"]
        done = {r[0] for r in self.conn.execute("SELECT DISTINCT content_id FROM teacher_labels WHERE run_id=?",
                                                (self.run_id,))}
        pool = [c for c in self.scope if c not in done]
        n = min(self.strategy["first_round"] if rnd == 1 else self.strategy["per_round"],
                b["max_images"] - self.ck["labelled"], len(pool))
        if n <= 0:
            return []
        idx = self.space.idx
        P = self.emb[[idx[c] for c in pool]]
        if rnd == 1 or not self.ck.get("retained"):
            # diversity: farthest from human anchors and from each other
            seeds = np.stack([self.emb[idx[c]] for c in self.anchors]) if self.anchors else None
            d = 1 - (P @ seeds.T).max(axis=1) if seeds is not None else np.ones(len(pool))
            chosen = []
            for _ in range(n):
                i = int(np.argmax(d))
                chosen.append(pool[i])
                d = np.minimum(d, 1 - P @ P[i])
                d[i] = -1
            return chosen
        # informative: low candidate margin or candidate/trusted disagreement, then diversity among the top 3n
        model, spec = self._retained_model()
        dec = E.predict(self.space, model, pool, self.classes, spec)
        score = np.array([(1 - x.margin) + (0.5 if x.top != (self.preds.get(c, {}).get("root") or "review") else 0)
                          for c, x in zip(pool, dec)])
        top = list(np.argsort(-score)[:3 * n])
        sub = P[top]
        d = np.ones(len(top))
        chosen = []
        for _ in range(min(n, len(top))):
            i = int(np.argmax(d + 0.25 * score[top]))
            chosen.append(pool[top[i]])
            d = np.minimum(d, 1 - sub @ sub[i])
            d[i] = -10
        return chosen

    def _cached_teacher(self, cids: list[int]) -> dict[int, dict]:
        """Reuse validated output of the same model + prompt for unchanged content (resume / repeat runs)."""
        tm = self.teacher.model_id
        hashes = S.content_hashes(self.conn, cids)
        out = {}
        for r in self.conn.execute(
                """SELECT content_id, content_hash, label_json, raw_text, seconds, verification_json FROM teacher_labels
                   WHERE ok=1 AND model=? AND prompt_version=? AND content_id IN (SELECT value FROM json_each(?))
                   ORDER BY id""", (tm, T.PROMPT_VERSION, json.dumps(cids))):
            if hashes.get(r[0]) == r[1]:
                out[r[0]] = {"content_id": r[0], "ok": True, "label": json.loads(r[2]), "raw": r[3] or "",
                             "error": None, "seconds": 0.0, "reused": True,
                             "verification": json.loads(r[5]) if r[5] else None}
        return out

    def label(self, rnd: int) -> int:
        sel = self.ck["selected"]
        have = {r[0] for r in self.conn.execute("SELECT content_id FROM teacher_labels WHERE run_id=? AND round=?",
                                                (self.run_id, rnd))}
        todo = [c for c in sel if c not in have]
        paths = LD.thumb_paths(self.conn, self.data_dir, todo) if todo else {}
        batch = int(self.cfg["teacher"].get("batch", 8))
        reuse = self._cached_teacher(todo) if todo else {}
        info = self.teacher.info()
        t0, n_done = time.time(), 0
        for i in range(0, len(todo), batch):
            self.ctx.check()
            if self.budget.runtime_exceeded():
                break
            chunk = todo[i:i + batch]
            rows = [reuse[c] for c in chunk if c in reuse]
            fresh = [c for c in chunk if c not in reuse and c in paths]
            if isinstance(self.teacher, ReplayTeacher):
                results = [self.teacher.for_content(c) for c in fresh]
            else:
                imgs = [T.thumb_jpeg(Path(paths[c])) for c in fresh]
                from ..ai.models import model_lock
                with model_lock:
                    results = self.teacher.classify_many(imgs)
            for c, r in zip(fresh, results):
                rows.append({"content_id": c, "ok": r.ok, "label": r.label, "raw": r.raw, "error": r.error,
                             "seconds": r.seconds})
                self.progress["teacher_seconds"] += r.seconds
            for c in chunk:
                if c not in paths and c not in reuse:
                    rows.append({"content_id": c, "ok": False, "label": None, "raw": "", "error": "no thumbnail",
                                 "seconds": 0})
            S.save_teacher(self.conn, self.run_id, rnd, info, rows)
            n_done += len(chunk)
            self.ck["labelled"] += len(chunk)
            self.progress["teacher_labels"] += sum(r["ok"] for r in rows)
            self.progress["teacher_failures"] += sum(not r["ok"] for r in rows)
            el = time.time() - t0
            self.progress["images_per_minute"] = round(60 * n_done / el, 1) if el > 0 else None
            self.ctx.progress(self.ck["labelled"], self.cfg["budgets"]["max_images"], stage=f"round {rnd}: teacher",
                              message=f"{n_done}/{len(todo)} images")
            self._save("label")
        return n_done

    def _verify(self, cid: int, label: dict, pred: dict, need: dict) -> dict:
        if isinstance(self.teacher, ReplayTeacher):
            rec = self.teacher.recorded_verification(cid)
            return {k: v for k, v in rec.items() if need.get(k)}
        out = {}
        paths = LD.thumb_paths(self.conn, self.data_dir, [cid])
        if cid not in paths:
            return out
        img = T.thumb_jpeg(Path(paths[cid]))
        from ..ai.models import model_lock
        with model_lock:
            if need.get("pair") and self.strategy["verify_pairs"]:
                other = pred.get("node") if pred.get("root") else pred.get("root_candidate")
                if other and other != "review":
                    out["pair"] = T.verify_pair(self.teacher, img, label["destination"], other)
            if need.get("person"):
                out["person"] = T.verify_person(self.teacher, img)
        return out

    def accept(self, rnd: int) -> int:
        rows = S.teacher_rows(self.conn, self.run_id, rnd)
        done = {r[0] for r in self.conn.execute("SELECT content_id FROM learning_labels WHERE run_id=? AND round=?",
                                                (self.run_id, rnd))}
        out, accepted = [], 0
        for r in rows:
            if r["content_id"] in done:
                continue
            self.ctx.check()
            cid, lab = r["content_id"], r["label"]
            pred = self.preds.get(cid, {})
            ver = r["verification"] or {}
            if lab:
                need = A.checks_needed(lab, pred)
                missing = {k: v for k, v in need.items() if v and k not in ver}
                if missing:
                    ver.update(self._verify(cid, lab, pred, missing))
                    self.progress["verifications"] += len(missing)
                    S.set_verification(self.conn, r["id"], ver)
                if need.get("pair"):
                    self.progress["disagreements"] += 1
            v = A.decide(lab, pred, ver, min_confidence=self.inv["min_confidence"])
            if v.provenance == "teacher_verified" and not self.inv["allow_teacher_verified"]:
                v = A.Verdict("unresolved", "pending", 0.0, "careful mode: verified disagreements go to a person",
                              v.agreement)
            attrs, excluded = A.trainable_attributes(lab) if lab else ({}, [])
            out.append({"content_id": cid, "provenance": v.provenance, "status": v.status, "weight": v.weight,
                        "root": lab["broad_domain"] if lab else None, "node": lab["destination"] if lab else None,
                        "attributes": attrs, "excluded": excluded, "agreement": v.agreement, "reason": v.reason,
                        "teacher_label_id": r["id"]})
            accepted += v.status == "accepted"
            key = {"accepted": "accepted", "rejected": "rejected", "pending": "unresolved"}[v.status]
            self.progress[key] += 1
            self.progress["by_provenance"][v.provenance] = self.progress["by_provenance"].get(v.provenance, 0) + 1
        S.save_labels(self.conn, self.run_id, rnd, out)
        return accepted

    # -- learning
    def training_items(self) -> list[E.TrainItem]:
        items = [E.TrainItem(c, r, A.WEIGHTS["human_verified"], "human_verified")
                 for c, r in self.anchors.items() if r and r != "review"]
        for lab in S.accepted_labels(self.conn, self.run_id):
            c = lab["content_id"]
            if c in self.anchors or c in self.protected or c not in self.space.idx or not lab["root"]:
                continue
            if lab["root"] == "other":
                continue
            items.append(E.TrainItem(c, lab["root"], float(lab["weight"]), lab["provenance"]))
        return items

    def _retained_model(self):
        mid = self.ck.get("retained")
        meta, blob = S.model_blob(self.conn, mid)
        spec = E.ModelSpec(**meta["params"]["spec"])
        return C.loads(blob), spec

    def train_and_decide(self, rnd: int) -> dict:
        items = self.training_items()
        counts: dict = {}
        for t in items:
            counts.setdefault(t.provenance, {}).setdefault(t.label, 0)
            counts[t.provenance][t.label] += 1
        best = None
        tried = []
        for algo, kw in self.strategy["algos"]:
            self.ctx.check()
            spec = E.ModelSpec(algo, dict(kw))
            res, _ = E.grouped_loo(self.space, self.anchors, items, self.classes, spec)
            cmp_trusted = E.compare(self.trusted_eval, res)
            tried.append({"algo": algo, "kwargs": kw, **res.summary(), "vs_trusted": cmp_trusted})
            key = (res.correct, -len(cmp_trusted["regressed"]))
            if best is None or key > best[0]:
                best = (key, spec, res, cmp_trusted)
        _, spec, res, cmp_trusted = best
        # ablation: the same model trained on human anchors only. Gains are attributed to autonomous learning
        # only when the candidate beats this as well as the trusted classifier.
        human_only = [t for t in items if t.provenance == "human_verified"]
        abl, _ = E.grouped_loo(self.space, self.anchors, human_only, self.classes, spec)
        self._save("evaluate")
        model = E.train(self.space, items, self.classes, spec)
        lib = library_predict(self.space, model, self.ids, self.classes, spec, self.preds)
        lib_scope = {c: v for c, v in lib.items() if c not in self.protected}
        trans = transitions(lib_scope)
        prev = None
        if self.ck.get("retained"):
            prev = next((m for m in S.models(self.conn, self.run_id) if m["id"] == self.ck["retained"]), None)
        prev_correct = prev["metrics"]["dev"]["correct"] if prev else self.trusted_eval.correct
        checks = {
            "no_net_loss_vs_trusted": cmp_trusted["net"] >= 0,
            "class_losses_within_limit": all(v <= MAX_CLASS_LOSS for v in cmp_trusted["class_losses"].values()),
            "person_safety": trans["person_to_no_person"] == 0,
            "bounded_churn": trans["churn"] <= float(self.cfg["max_churn"]),
            "improves_on_retained": res.correct > prev_correct,
            # pseudo-label training is only kept when the provisional labels themselves add measurable benefit
            "beats_human_only_ablation": res.correct > abl.correct,
        }
        retained = all(checks.values())
        attributable = res.correct > abl.correct
        decision = {"checks": checks, "retained": retained, "previous_correct": prev_correct,
                    "human_only_correct": abl.correct, "gain_attributable_to_provisional_labels": attributable,
                    "reason": "all regression checks passed and development accuracy improved" if retained else
                    "failed: " + ", ".join(k for k, v in checks.items() if not v)}
        metrics = {"dev": res.summary(), "trusted": self.trusted_eval.summary(), "vs_trusted": cmp_trusted,
                   "human_only": abl.summary(), "vs_human_only": E.compare(abl, res),
                   "library": trans, "candidates": tried,
                   "note": "Development validation on human-verified learning labels (grouped leave-one-out). "
                           "Not a population accuracy estimate; held-out labels were not used."}
        training = {"items": len(items), "by_provenance": {k: sum(v.values()) for k, v in counts.items()},
                    "by_class": {c: sum(v.get(c, 0) for v in counts.values()) for c in self.classes
                                 if any(c in v for v in counts.values())}}
        mid = S.save_model(self.conn, run_id=self.run_id, rnd=rnd, target="broad", algo=spec.algo,
                           embedding_model=self.model, params={"spec": spec.__dict__}, blob=C.dumps(model),
                           training=training, metrics=metrics, status="retained" if retained else "rejected",
                           decision=decision)
        if retained:
            if self.ck.get("retained"):
                S.set_model_status(self.conn, self.ck["retained"], "candidate")
            self.ck["retained"] = mid
        return {"model_id": mid, "algo": spec.algo, "kwargs": spec.kwargs, "dev_correct": res.correct,
                "dev_total": res.total, "trusted_correct": self.trusted_eval.correct,
                "human_only_correct": abl.correct, "retained": retained,
                "decision": decision["reason"], "library_changes": trans["changed"], "training": training}


@register("autolearn")
def run_job(ctx: JobContext) -> None:
    from ..config import get_settings
    from ..db.database import connect
    conn = connect(ctx.db_path)
    agent = None
    try:
        params = dict(ctx.params or {})
        agent = Agent(conn, ctx, Path(ctx.db_path).parent, get_settings().models_dir, params.get("config") or {},
                      run_id=params.get("run_id"))
        ctx.checkpoint({**agent.ck, "run_id": agent.run_id})
        agent.run()
    except Exception as exc:
        from ..jobs.context import JobCancelled
        if agent is not None:
            S.update_run(conn, agent.run_id, status="cancelled" if isinstance(exc, JobCancelled) else "failed",
                         summary_json={"error": str(exc)[:500], "rounds": agent.ck.get("history")})
        raise
    finally:
        if agent is not None and agent._teacher is not None:
            agent._teacher.close()
        conn.close()
