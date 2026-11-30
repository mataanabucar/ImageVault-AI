"""End-to-end performance and accuracy benchmark against the real backend (local only).

Usage:
  python tools/benchmark.py LIBRARY_DIR WORK_DIR [--port 8799] [--phases scan,dedup,rescan,ai,search,naming,export]
                            [--caption-limit 1000] [--label baseline]

Starts the backend on WORK_DIR/data with LIBRARY_DIR as the only source, runs each phase as a real job
over HTTP, samples CPU / RAM / GPU / VRAM / disk every 0.5 s, reads per-stage metrics from
/api/system/stages and scores duplicate detection against LIBRARY_DIR/truth.json
(tools/make_perf_library.py). Writes WORK_DIR/<label>.json. Never touches files outside WORK_DIR
except reading the library.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]


class Sampler(threading.Thread):
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.proc = psutil.Process(pid)
        self.phase = None
        self.samples = []
        self.stop = threading.Event()
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml, self.gpu = pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            self.nvml = self.gpu = None

    def _cpu(self, proc):
        tracked = self._tracked.setdefault(proc.pid, proc)
        return tracked.cpu_percent()

    def run(self):
        cpus = psutil.cpu_count() or 1
        self._tracked = {}
        disk0, t0 = psutil.disk_io_counters(), time.monotonic()
        while not self.stop.wait(0.5):
            try:
                procs = [self.proc, *self.proc.children(recursive=True)]   # the venv launcher spawns python
                cpu = sum(self._cpu(p) for p in procs) / cpus
                rss = sum(p.memory_info().rss for p in procs)
            except psutil.Error:
                break
            disk, t = psutil.disk_io_counters(), time.monotonic()
            dt = max(1e-6, t - t0)
            sample = {"t": t, "phase": self.phase, "cpu_pct": cpu, "rss_mb": rss / 2**20,
                      "sys_ram_used_mb": (psutil.virtual_memory().total - psutil.virtual_memory().available) / 2**20,
                      "disk_read_mb_s": (disk.read_bytes - disk0.read_bytes) / dt / 2**20,
                      "disk_write_mb_s": (disk.write_bytes - disk0.write_bytes) / dt / 2**20}
            disk0, t0 = disk, t
            if self.gpu is not None:
                util = self.nvml.nvmlDeviceGetUtilizationRates(self.gpu)
                mem = self.nvml.nvmlDeviceGetMemoryInfo(self.gpu)
                sample.update(gpu_pct=util.gpu, vram_used_mb=mem.used / 2**20)
            self.samples.append(sample)

    def summary(self, phase):
        rows = [s for s in self.samples if s["phase"] == phase]
        if not rows:
            return {}
        out = {}
        for key in ("cpu_pct", "rss_mb", "sys_ram_used_mb", "disk_read_mb_s", "disk_write_mb_s", "gpu_pct", "vram_used_mb"):
            values = [r[key] for r in rows if key in r]
            if values:
                out[key] = {"avg": round(statistics.fmean(values), 1), "peak": round(max(values), 1)}
        return out


class Bench:
    def __init__(self, args):
        self.args = args
        self.work = Path(args.work).resolve()
        self.data = self.work / "data"
        self.results = {"label": args.label, "library": str(Path(args.library).resolve()), "phases": {},
                        "machine": {"cpu_threads": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1)}}
        self.base = f"http://127.0.0.1:{args.port}/api"
        self.http = httpx.Client(base_url=self.base, headers={"Origin": f"http://127.0.0.1:{args.port}"}, timeout=600)

    def start(self):
        if self.data.exists() and not self.args.keep_data:
            shutil.rmtree(self.data)
        env = dict(os.environ, IMAGEVAULT_DATA_DIR=str(self.data), IMAGEVAULT_PORT=str(self.args.port),
                   HF_HOME=str(ROOT / "data" / "models" / "hf"), HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
        self.data.mkdir(parents=True, exist_ok=True)
        # Reuse cached detector/face weights from the main data dir (read-only copy into the bench data dir).
        for sub in ("torch", "faces"):
            src = ROOT / "data" / "models" / sub
            if src.is_dir() and not (self.data / "models" / sub).exists():
                shutil.copytree(src, self.data / "models" / sub)
        log = open(self.work / f"{self.args.label}-server.log", "w")
        self.server = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "imagevault.api.app:app", "--app-dir", "backend",
             "--port", str(self.args.port)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        for _ in range(120):
            try:
                self.http.get("/health")
                break
            except httpx.HTTPError:
                time.sleep(0.5)
        self.sampler = Sampler(self.server.pid)
        self.sampler.start()

    def stop(self):
        self.sampler.stop.set()
        self.server.terminate()
        try:
            self.server.wait(15)
        except subprocess.TimeoutExpired:
            self.server.kill()

    def job(self, phase, method, path, body=None):
        self.sampler.phase = phase
        started = time.monotonic()
        job = self.http.request(method, path, json=body or {}).raise_for_status().json()
        while True:
            state = self.http.get(f"/jobs/{job['id']}").json()
            if state["state"] not in ("queued", "running", "paused", "cancelling"):
                break
            time.sleep(0.25)
        elapsed = time.monotonic() - started
        self.sampler.phase = None
        stages = self.http.get("/system/stages").json()
        self.results["phases"][phase] = {"elapsed_s": round(elapsed, 2), "state": state["state"],
                                         "items": state["progress_done"], "errors": state["error_count"],
                                         "resources": self.sampler.summary(phase), "stages": stages["stages"]}
        print(f"  {phase}: {elapsed:.1f}s state={state['state']} items={state['progress_done']}", flush=True)
        return state

    def timed(self, phase, calls):
        self.sampler.phase = phase
        out = {}
        for name, fn, repeat in calls:
            times = []
            for _ in range(repeat):
                t = time.perf_counter()
                fn()
                times.append((time.perf_counter() - t) * 1000)
            out[name] = {"first_ms": round(times[0], 1), "median_ms": round(statistics.median(times), 1),
                         "p95_ms": round(sorted(times)[int(0.95 * (len(times) - 1))], 1)}
        self.sampler.phase = None
        self.results["phases"][phase] = {"latency": out, "resources": self.sampler.summary(phase)}
        print(f"  {phase}: " + ", ".join(f"{k} {v['median_ms']}ms" for k, v in out.items()), flush=True)

    def run(self):
        phases = self.args.phases.split(",")
        lib = str(Path(self.args.library).resolve())
        files = sum(1 for p in Path(lib).rglob("*") if p.is_file() and p.name != "truth.json")
        self.results["library_files"] = files
        self.results["library_bytes"] = sum(p.stat().st_size for p in Path(lib).rglob("*") if p.is_file())
        if self.args.settings:
            self.http.put("/settings", json=json.loads(self.args.settings)).raise_for_status()
            self.results["settings_override"] = json.loads(self.args.settings)
        r = self.http.post("/sources/batch", json={"paths": [lib]}).raise_for_status().json()
        assert r["added"], r
        self.http.patch(f"/sources/{r['added'][0]['id']}", json={"drive_type": "ssd"})
        if "scan" in phases:
            self.job("scan", "POST", "/scan", {"mode": "full", "run_dedup": False})
        if "dedup" in phases:
            self.job("dedup", "POST", "/dedup/run")
        if "rescan" in phases:
            self.job("rescan", "POST", "/scan", {"mode": "incremental", "run_dedup": False})
        if "ai" in phases:
            self.job("ai", "POST", "/ai/run", {"faces": True})
        if "search" in phases:
            some = self.http.post("/images/query", json={"limit": 50}).json()["items"]
            cid = some[0]["content_id"] if some else 1
            queries = ["a red car", "sunset over the sea", "a document with text", "people at a party", "a cat"]
            self.timed("search", [
                ("semantic_text", lambda q=iter(queries * 10): self.http.post("/search/semantic", json={"query": next(q), "limit": 100}), 20),
                ("similar_image", lambda: self.http.post("/search/image", data={"content_id": cid, "limit": 100}), 20),
                ("library_page", lambda: self.http.post("/images/query", json={"limit": 200, "sort": "capture_desc"}), 20),
                ("library_filtered", lambda: self.http.post("/images/query", json={"limit": 200, "min_quality": 40, "dup_status": "unique"}), 20),
                ("stats", lambda: self.http.get("/stats"), 20),
                ("dup_groups_page", lambda: self.http.get("/duplicates/groups?limit=50"), 20),
            ])
        dest = self.work / "export-out"
        if dest.exists():
            shutil.rmtree(dest)
        plan = None
        if "naming" in phases or "export" in phases:
            flt = {"limit": self.args.caption_limit} if self.args.caption_limit else {}
            t = time.perf_counter()
            plan = self.http.post("/exports/plan", json={"dest_root": str(dest), "layout": "date", "dry_run": True, "filter": {},
                                                         "naming": {"enabled": True, "mode": "fast", "template": "date_description"}}).raise_for_status().json()
            self.results["phases"]["export_plan"] = {"elapsed_s": round(time.perf_counter() - t, 2), "files": plan["files_planned"]}
            print(f"  export_plan: {time.perf_counter() - t:.1f}s files={plan['files_planned']}", flush=True)
        if "naming" in phases:
            self.job("naming_fast", "POST", f"/exports/{plan['id']}/naming/generate", {})
            ids = [i["id"] for i in self.http.get(f"/exports/{plan['id']}/naming/items?limit=500").json()["items"]]
            limit = self.args.caption_limit or len(ids)
            self.http.put(f"/exports/{plan['id']}/naming", json={"enabled": True, "mode": "detailed", "template": "date_description"})
            items, offset = [], 0
            while len(items) < limit:
                page = self.http.get(f"/exports/{plan['id']}/naming/items?limit=500&offset={offset}").json()["items"]
                if not page:
                    break
                items += [i["id"] for i in page]
                offset += 500
            self.job("naming_detailed", "POST", f"/exports/{plan['id']}/naming/generate", {"item_ids": items[:limit]})
        if "export" in phases:
            self.http.post(f"/exports/{plan['id']}/naming/restore")
            self.http.get("/exports")  # export-session cookie
            self.job("export", "POST", f"/exports/{plan['id']}/execute?confirm=1")
            copied = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file())
            ph = self.results["phases"]["export"]
            ph["bytes"] = copied
            ph["mb_per_s"] = round(copied / 2**20 / max(ph["elapsed_s"], 1e-6), 1)
            shutil.rmtree(dest, ignore_errors=True)

    def accuracy(self):
        truth_path = Path(self.args.library) / "truth.json"
        if not truth_path.exists():
            return
        truth = json.loads(truth_path.read_text())["items"]
        lib = Path(self.args.library).resolve()
        conn = sqlite3.connect(f"file:{self.data / 'imagevault.db'}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        content = {}
        excluded = {}
        for row in conn.execute("SELECT path,content_id,excluded FROM files"):
            rel = os.path.relpath(row["path"], lib).replace("\\", "/")
            content[rel], excluded[rel] = row["content_id"], row["excluded"]
        groups = {}
        role = {}
        for row in conn.execute("""SELECT m.group_id,m.content_id,m.role,g.status FROM dup_members m
                                   JOIN dup_groups g ON g.id=m.group_id WHERE g.kind='visual'"""):
            groups.setdefault(row["group_id"], set()).add(row["content_id"])
            role[(row["group_id"], row["content_id"])] = (row["role"], row["status"])
        group_of = {}
        for gid, members in groups.items():
            for m in members:
                group_of.setdefault(m, set()).add(gid)
        origin = {}   # content -> truth original path
        for it in truth:
            c = content.get(it["path"])
            if c is not None:
                origin.setdefault(c, it.get("of", it["path"]) if it["kind"] != "edited" else it["path"])
        res = {}
        exact = [it for it in truth if it["kind"] == "exact"]
        res["exact_recall"] = round(sum(content.get(it["path"]) is not None and content.get(it["path"]) == content.get(it["of"])
                                        for it in exact) / max(1, len(exact)), 4)
        for kind in ("recompressed", "resized", "converted"):
            items = [it for it in truth if it["kind"] == kind]
            hit = confirmed = 0
            for it in items:
                a, b = content.get(it["path"]), content.get(it["of"])
                shared = group_of.get(a, set()) & group_of.get(b, set())
                hit += bool(shared)
                confirmed += any(role[(g, a)][1] == "confirmed" for g in shared)
            res[f"{kind}_recall"] = round(hit / max(1, len(items)), 4)
            res[f"{kind}_auto_confirmed"] = round(confirmed / max(1, len(items)), 4)
        edited = [it for it in truth if it["kind"] == "edited"]
        omitted = 0
        for it in edited:
            a, b = content.get(it["path"]), content.get(it["of"])
            for g in group_of.get(a, set()) & group_of.get(b, set()):
                if role[(g, a)][0] == "duplicate":
                    omitted += 1
        res["edited_items"] = len(edited)
        res["edited_marked_redundant"] = omitted
        false_groups = 0
        for gid, members in groups.items():
            originals = {origin.get(m) for m in members if origin.get(m)}
            edited_members = {m for m in members if role[(gid, m)][0] == "variant"}
            if len(originals - {origin.get(m) for m in edited_members}) > 1:
                false_groups += 1
        res["visual_groups"] = len(groups)
        res["groups_mixing_unrelated_originals"] = false_groups
        system = [it for it in truth if it["kind"] == "system"]
        res["system_excluded_rate"] = round(sum(content.get(it["path"]) is None or excluded.get(it["path"], 1) == 1
                                                for it in system) / max(1, len(system)), 4)
        self.results["duplicate_accuracy"] = res
        print("  accuracy:", res, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("library")
    ap.add_argument("work")
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--phases", default="scan,dedup,rescan,ai,search,naming,export")
    ap.add_argument("--caption-limit", type=int, default=1000)
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--keep-data", action="store_true")
    ap.add_argument("--settings", default="", help='JSON settings patch, e.g. {"limits": {"scan_cpu_slots": 16}}')
    args = ap.parse_args()
    bench = Bench(args)
    Path(args.work).mkdir(parents=True, exist_ok=True)
    bench.start()
    try:
        bench.run()
        bench.accuracy()
    finally:
        bench.stop()
    out = Path(args.work) / f"{args.label}.json"
    out.write_text(json.dumps(bench.results, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
