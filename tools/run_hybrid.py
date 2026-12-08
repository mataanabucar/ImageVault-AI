"""Run a hybrid analysis directly on an isolated development library database (v0.5.0 experiments).

  python tools/run_hybrid.py --lib <library dir> --config '{"mode": "deep", ...}' [--out summary.json]

Same code path as the 'hybrid' job (learning/hybrid.py HybridAgent): writes only visual_observations,
hybrid_runs and hybrid_proposals. Never activates anything. Needs the local vision server for balanced / deep.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


class Ctx:
    def __init__(self, db):
        from imagevault.jobs.context import NullJobContext
        self._n = NullJobContext(db, kind="hybrid")
        self.job_id, self.kind, self.params, self.db_path = 0, "hybrid", {}, Path(db)
        self._last = 0.0

    def check(self):
        pass

    def progress(self, done=None, total=None, *, stage=None, add_done=0, add_bytes=0, message=None):
        if time.time() - self._last > 15:
            print(f"  {stage}: {message or f'{done}/{total}'}", flush=True)
            self._last = time.time()

    def error(self, path, stage, message):
        print("ERROR", path, stage, message)

    def checkpoint(self, state):
        self._n.checkpoint(state)

    def get_checkpoint(self):
        return self._n.get_checkpoint()

    def log(self, level, message, **data):
        print(level, message)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from imagevault.db.database import connect, init_db
    from imagevault.learning import hybrid as HY
    db = a.lib / "imagevault.db"
    init_db(db)                                    # schema v13 (pre-migration backup is made by init_db)
    conn = connect(db)
    agent = HY.HybridAgent(conn, Ctx(db), a.lib, json.loads(a.config))
    print(f"hybrid run #{agent.run_id} on {a.lib.name}: {agent.cfg['mode']}", flush=True)
    summary = agent.run()
    out = {"run_id": agent.run_id, "progress": agent.progress, "summary": summary}
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({"run_id": agent.run_id, "decisions": summary["decisions"], "stop": summary["stop_reason"],
                      "runtime_s": summary["runtime_s"], "calls": agent.progress.get("calls"),
                      "cached": agent.progress.get("cached"), "analyzed": agent.progress.get("analyzed")}))


if __name__ == "__main__":
    main()
