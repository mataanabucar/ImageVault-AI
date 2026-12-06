"""Calibration error review, layout evidence, targeted learning examples and fresh held-out samples."""
from __future__ import annotations

import json

import numpy as np
from PIL import Image

from imagevault.ai import calibration_review as CR, hierarchy as H, layout
from test_v040_hierarchy import hlib, lib, ok  # noqa: F401 (shared pytest fixtures)
from test_v040_photo_attributes import _evaluate, _probs


def _img(path, collage: bool):
    rng = np.random.default_rng(1)
    arr = np.full((90, 120, 3), 128, np.uint8)
    arr[20:70, 30:90] = rng.integers(60, 200, (50, 60, 3))       # a soft "subject"
    if collage:
        arr[:, :60] = 230
        arr[:, 60:] = 40                                          # one panel seam running the full height
    Image.fromarray(arr).save(path)
    return path


def test_panel_seam_separates_collages_from_single_photos(tmp_path):
    assert layout.panel_seam(_img(tmp_path / "c.png", True)) >= 0.95
    assert layout.panel_seam(_img(tmp_path / "s.png", False)) < H.LAYOUT_SEAM_MIN


def test_collage_without_panel_seam_is_not_routed_to_graphics(hlib):
    _, conn, _ = hlib
    attrs, parents = H.attributes_for(conn)
    probs = _probs(attrs, composition="collage", graphic_type="marketing", garment="yes", dye="ice_dye",
                   person_split="person")
    keys = [k for k, _, _ in attrs["composition"]]
    probs["composition"] = np.array([{"collage": 0.9, "studio_catalog": 0.08}.get(k, 0.02 / (len(keys) - 2))
                                     for k in keys])
    person = [(0.95, [0.2, 0.1, 0.8, 0.9])]
    unmeasured = H.classify_one(H.Detected(1, person, faces=1), probs, attrs, parents)
    assert unmeasured["root"] == "graphics_marketing"                         # no evidence: unchanged
    seam = H.classify_one(H.Detected(1, person, faces=1, panel_seam=0.95), probs, attrs, parents)
    assert seam["root"] == "graphics_marketing"
    single = H.classify_one(H.Detected(1, person, faces=1, panel_seam=0.4), probs, attrs, parents)
    assert single["root"] == "people_apparel"
    assert single["attributes"]["composition"]["collage"] == 0
    assert any("panel seam" in r for r in single["exclusions"]["graphics_marketing"])


def _setup(conn):
    H.seed_calibration(conn, challenge=[1, 2], random_size=4)
    held = [r[0] for r in conn.execute("SELECT content_id FROM calibration_items WHERE split='holdout'")]
    cal = [r[0] for r in conn.execute("SELECT content_id FROM calibration_items WHERE split='calibration'")]
    H.save_label(conn, cal, {"garment": "yes", "dye": "tie_dye", "node": "garment_products/hand_dyed",
                             "view_angle": "side"})
    H.save_label(conn, held, {"garment": "yes", "dye": "pattern", "node": "other", "view_angle": "back"})
    _evaluate(conn)
    return cal, held


def test_review_reports_errors_causes_and_never_uses_holdout_as_neighbours(hlib):
    _, conn, client = hlib
    cal, held = _setup(conn)
    rep = CR.review(conn, only_errors=False)
    assert rep["summary"]["items"] == len(cal) + len(held)
    for it in rep["items"]:
        assert not {n["content_id"] for n in it["neighbours"]} & set(held)     # only learning examples
        assert it["content_id"] not in {n["content_id"] for n in it["neighbours"]}
        for e in it["errors"]:
            assert e["cause"] in {"insufficient_references", "reference_conflict", "semantic_scoring",
                                  "ambiguous_definition", "model_limitation", "detector_evidence",
                                  "attribute_propagation", "hierarchical_routing", "classification_precedence",
                                  "below_threshold", "label_granularity"}
            assert e["explanation"]
    assert rep["reference_counts"]["dye"] == {"tie_dye": len(cal)}
    body = ok(client.get("/api/calibration/errors", params={"split": "holdout"}))
    assert {it["split"] for it in body["items"]} <= {"holdout"}
    only_view = ok(client.get("/api/calibration/errors", params={"attribute": "view_angle"}))
    assert all(e["key"] == "view_angle" for it in only_view["items"] for e in it["errors"])


def test_suggestions_exclude_labelled_and_learning_never_moves_holdout(hlib):
    _, conn, client = hlib
    cal, held = _setup(conn)
    before = {r[0]: tuple(r[1:]) for r in conn.execute(
        "SELECT content_id, sample, split, status, label_json FROM calibration_items")}
    sug = ok(client.get("/api/calibration/suggestions"))
    assert not sug["used_holdout"]
    assert not {s["content_id"] for s in sug["items"]} & set(before)
    assert all(s["seed_split"] == "calibration" for s in sug["items"])
    assert conn.execute("SELECT 1 FROM settings WHERE key=?", (CR.CONTAMINATION_KEY,)).fetchone() is None
    pool = [r[0] for r in conn.execute("SELECT content_id FROM embeddings") if r[0] not in before]
    res = ok(client.post("/api/calibration/learning", json={"content_ids": [held[0], pool[0]]}))
    assert res == {"added": 1, "skipped": 1}
    after = {r[0]: tuple(r[1:]) for r in conn.execute(
        "SELECT content_id, sample, split, status, label_json FROM calibration_items")}
    assert {k: after[k] for k in before} == before                            # existing items untouched
    assert after[pool[0]][:3] == ("targeted", "calibration", "pending")


def test_holdout_seeded_suggestions_are_recorded_and_fresh_holdout_is_independent(hlib):
    _, conn, client = hlib
    cal, held = _setup(conn)
    ok(client.get("/api/calibration/suggestions", params={"include_holdout": True}))
    assert CR._settings_get(conn, CR.CONTAMINATION_KEY)
    assert H.metrics(conn)["holdout_used_for_selection"]
    existing = {r[0] for r in conn.execute("SELECT content_id FROM calibration_items")}
    res = ok(client.post("/api/calibration/fresh-holdout", json={"size": 1}))
    assert res["added"] == 1
    fresh = [r[0] for r in conn.execute("SELECT content_id FROM calibration_items WHERE sample='fresh'")]
    assert len(fresh) == 1 and not set(fresh) & existing
    assert {r[0] for r in conn.execute("SELECT split FROM calibration_items WHERE sample='fresh'")} == {"holdout"}
    H.save_label(conn, fresh, {"garment": "yes", "dye": "solid"})
    _evaluate(conn)
    m = H.metrics(conn)["samples"]
    assert m["fresh_holdout"]["confirmed"] == 1
    assert m["holdout"]["confirmed"] == len(held)                             # original estimate kept apart
    refs, _ = H.load_references(conn, H.state(conn)["model"], H.attributes_for(conn)[0])
    assert not set(fresh) & {int(c) for ids, _, _ in refs.by_attr.values() for c in ids}


def test_layout_evidence_is_cached_from_thumbnails(hlib):
    settings, conn, _ = hlib
    rows = conn.execute("SELECT id, thumb_path FROM contents WHERE thumb_path IS NOT NULL").fetchall()
    if not rows:
        return
    n = layout.ensure(conn, settings.data_dir)
    assert n == len(layout.seams(conn, [r[0] for r in rows]))
    assert layout.ensure(conn, settings.data_dir) == 0                        # cached until the thumbnail changes
    assert json.dumps(layout.seams(conn, [rows[0][0]]))
