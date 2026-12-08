"""v0.5.0 Phase 1: external vision intelligence (prepare, validate/import, assign, ai_organized export plan)."""
import json
from pathlib import Path

from PIL import Image

from imagevault.ai import external as X
from imagevault.api.schemas import ExportRequest
from imagevault.export.service import plan_export
from test_dedup_pipeline import library  # noqa: F401
from test_export_service import _snapshot


def _record(item, **over):
    rec = {"content_id": item["content_id"], "ref": item["ref"], "description": "A red bicycle wheel on a bench.",
           "primary_subject": "bicycle wheel", "image_type": "photo", "category": "Electric Bicycles",
           "subcategory": "Repairs", "tags": ["bicycle", "Repair"], "objects": ["wheel"], "context": "repair",
           "suggested_filename": "red-bicycle-wheel", "alternatives": [], "uncertainty": "low",
           "uncertainty_note": None, "sensitivity": None}
    rec.update(over)
    return rec


def test_external_workflow_end_to_end(library, tmp_path):
    conn, settings, source, expected, ids = library
    before = _snapshot(source)
    lib = settings.data_dir
    out = X.prepare(conn, lib, first_batch=3, batch_size=4, exclude={min(ids.values()): "private"})
    man = X.load_manifest(lib)
    items = sorted((v for v in man["items"].values() if v["status"] == "pending"), key=lambda v: v["content_id"])
    assert out["by_status"]["excluded"] >= 1 and items
    assert man["items"][str(min(ids.values()))]["status"] == "excluded"
    first = [v for v in items if v["batch"] == 1]
    assert len(first) == 3
    for v in items:                                   # reduced copies carry no metadata, bounded size
        im = Image.open(X.work_dir(lib) / v["image"])
        assert max(im.size) <= X.RESOLUTION and not im.getexif() and "icc_profile" not in im.info
    assert (X.work_dir(lib) / "PROMPT.md").read_text(encoding="utf-8").startswith("# ImageVault")

    payload = X.write_batch(lib, 1, provider="anthropic", model="test-model")
    assert [i["content_id"] for i in payload["items"]] == [v["content_id"] for v in first]
    a, b, c = first
    lines = [json.dumps(_record(a)),                                  # valid
             json.dumps(_record(b, ref="000000000000")),              # hash mismatch -> invalid
             "not json",
             json.dumps(_record(c)), json.dumps(_record(c, category="Other Thing")),   # conflicting duplicate
             json.dumps(_record({"content_id": 999999, "ref": "x"}))]               # unknown id
    res = X.work_dir(lib) / payload["results"]
    res.parent.mkdir(parents=True, exist_ok=True)
    res.write_text("\n".join(lines), encoding="utf-8")
    rep = X.import_results(conn, lib)
    assert rep["imported"] == 1 and len(rep["duplicates"]) == 1 and rep["unknown"]
    assert any("ref mismatch" in e.get("error", "") for e in rep["invalid"])
    man = X.load_manifest(lib)
    assert man["items"][str(a["content_id"])]["status"] == "done"
    assert {man["items"][str(k["content_id"])]["status"] for k in (b, c)} == {"retry"}
    row = conn.execute("SELECT * FROM external_analyses WHERE content_id=?", (a["content_id"],)).fetchone()
    assert row["provider"] == "anthropic" and row["model"] == "test-model" and json.loads(row["tags_json"]) == [
        "bicycle", "repair"]
    assert conn.execute("SELECT count(*) FROM calibration_items").fetchone()[0] == 0     # never a human label

    # resume: the retry batch contains only the unfinished items; re-import is idempotent
    payload = X.write_batch(lib, 1, provider="anthropic", model="test-model")
    assert {i["content_id"] for i in payload["items"]} == {b["content_id"], c["content_id"]}
    (X.work_dir(lib) / payload["results"]).write_text(
        "\n".join(json.dumps(_record(k, suggested_filename="Blue Thing.JPG", sensitivity=s))
                  for k, s in ((b, None), (c, "financial"))), encoding="utf-8")
    rep = X.import_results(conn, lib)
    assert rep["imported"] == 3
    assert conn.execute("SELECT count(*) FROM external_analyses").fetchone()[0] == 3
    assert conn.execute("SELECT suggested_name FROM external_analyses WHERE content_id=?",
                        (b["content_id"],)).fetchone()[0] == "blue-thing"

    (X.work_dir(lib) / "taxonomy.json").write_text(json.dumps(
        {"version": "tax-test", "map": {"Electric Bicycles|Repairs": "Projects/Electric Bicycles/Repairs"},
         "private_folder": "Private"}), encoding="utf-8")
    counts = X.assign(conn, lib)
    assert counts["assigned"] == 3
    folder, stem = X.destination(conn, a["content_id"])
    assert folder == "Projects/Electric Bicycles/Repairs" and stem.endswith("red-bicycle-wheel")
    assert X.destination(conn, c["content_id"])[0] == "Private"
    root = tmp_path / "organized"
    export_id = plan_export(conn, ExportRequest(dest_root=str(root), layout="ai_organized"), settings)
    rows = {r["content_id"]: r for r in conn.execute("SELECT * FROM export_items WHERE export_id=?", (export_id,))}
    dest = Path(rows[a["content_id"]]["dest_path"])
    assert dest.parent == root / "Projects" / "Electric Bicycles" / "Repairs" and dest.stem == stem
    assert rows[a["content_id"]]["name_source"] == "generated"
    unanalysed = next(k for k in rows if k not in {a["content_id"], b["content_id"], c["content_id"]})
    assert Path(rows[unanalysed]["dest_path"]).parent.parent.name == "Needs Review"
    assert not root.exists()                              # planning never writes
    assert _snapshot(source) == before                    # sources untouched

    # read-only preview API
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from imagevault.api.deps import get_conn, settings_dep
    from imagevault.api.routes import external
    app = FastAPI()
    app.include_router(external.router, prefix="/api")
    app.dependency_overrides[get_conn] = lambda: conn
    app.dependency_overrides[settings_dep] = lambda: settings
    with TestClient(app) as client:
        s = client.get("/api/external/summary").json()
        assert s["taxonomy"]["version"] == "tax-test" and s["plan"]["id"] == export_id
        assert {"path": "Projects", "count": 2, "depth": 0} in s["tree"]
        assert any(g["group"].startswith("Kept private") for g in s["exceptions"])
        got = client.get("/api/external/items", params={"folder": "Projects"}).json()
        assert got["total"] == 2 and got["items"][0]["provider"] == "anthropic"
        assert client.get("/api/external/items", params={"q": "wheel bicycle"}).json()["total"] == 3
