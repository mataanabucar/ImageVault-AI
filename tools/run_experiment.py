"""Phase 8 experiment runner (v0.5.0). Copies the isolated library checkpoint to an experiment database and runs
the autonomous learning agent on it. The source checkpoint is opened read-only (SQLite backup API).

  python tools/run_experiment.py --lib <library dir> --exp <experiment dir> --config '<json>'

The agent reads thumbnails from --lib; every write goes to <exp>/imagevault.db. The report is written to
<exp>/summary.json.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


class Ctx:
    """Minimal console JobContext (no pause; Ctrl+C cancels)."""
    def __init__(self, db):
        from imagevault.jobs.context import NullJobContext
        self._n = NullJobContext(db, kind="autolearn")
        self.job_id, self.kind, self.params, self.db_path = 0, "autolearn", {}, Path(db)
        self._last = 0.0

    def check(self):
        pass

    def progress(self, done=None, total=None, *, stage=None, add_done=0, add_bytes=0, message=None):
        if time.time() - self._last > 5:
            print(f"  {stage}: {done}/{total} {message or ''}", flush=True)
            self._last = time.time()

    def error(self, path, stage, message):
        print("ERROR", path, stage, message)

    def checkpoint(self, state):
        self._n.checkpoint(state)

    def get_checkpoint(self):
        return self._n.get_checkpoint()

    def log(self, level, message, **data):
        print(f"[{level}] {message} {json.dumps(data)[:300]}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--exp", type=Path, required=True)
    ap.add_argument("--config", default="{}")
    ap.add_argument("--models", type=Path, default=ROOT.parent / "ImageVault-AI" / "data" / "models")
    ap.add_argument("--fresh", action="store_true", help="recreate the experiment database from the checkpoint")
    a = ap.parse_args()
    import os
    os.environ.setdefault("HF_HOME", str(a.models / "hf"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from imagevault.db.database import connect, init_db
    from imagevault.learning.agent import Agent
    a.exp.mkdir(parents=True, exist_ok=True)
    db = a.exp / "imagevault.db"
    if a.fresh or not db.exists():
        for suffix in ("", "-wal", "-shm"):
            Path(str(db) + suffix).unlink(missing_ok=True)
        src = sqlite3.connect((a.lib / "imagevault.db").resolve().as_uri() + "?mode=ro", uri=True)
        dst = sqlite3.connect(db)
        src.backup(dst)
        dst.close()
        src.close()
        init_db(db, backup=False)
    conn = connect(db)
    cfg = json.loads(a.config)
    t0 = time.time()
    agent = Agent(conn, Ctx(db), a.lib, a.models, cfg)
    summary = agent.run()
    summary["wall_seconds"] = round(time.time() - t0, 1)
    summary["run_id"] = agent.run_id
    summary["config"] = agent.cfg
    summary["progress"] = agent.progress
    (a.exp / f"summary-run{agent.run_id}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("rounds",)}, indent=1)[:3000])
    for r in summary["rounds"]:
        print(json.dumps({k: v for k, v in r.items() if k != "training"}))


if __name__ == "__main__":
    main()
