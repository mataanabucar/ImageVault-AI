"""v0.4.0 classification refinement: rules-engine defects, hierarchical classification, calibration workflow,
organization basis and review lanes. Synthetic embeddings and stub models only (no GPU, no downloads)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from imagevault import organization as org, review
from imagevault.ai import hierarchy as H, rules as R, service
from imagevault.api.routes import hierarchy as hier_route, review as review_route
from test_v031_rules_service import E, IMAGES, lib  # noqa: F401


def ok(response, status=200):
    assert response.status_code == status, response.text
    return response.json()


@pytest.fixture
def hlib(lib):
    settings, conn, client = lib
    client.app.include_router(hier_route.router, prefix="/api")
    client.app.include_router(review_route.router, prefix="/api")
    return settings, conn, client


# ============================================================================ rules-engine defects
def test_builtin_rules_draft_keeps_prompts():
    """Product photography regression: a rules draft without Must-show groups used to score every image 1.0."""
    rules = R.effective_rules("builtin", ["a product photo"], [], {"people": {"max": 0}})
    assert rules["require"] == [["a product photo"]]
    assert R.effective_rules("builtin", ["a product photo"], [], None) is None          # legacy unchanged
    custom = R.effective_rules("custom", [], [], {"require": [["x"]]})
    assert custom["require"] == [["x"]]


def test_rules_without_positive_evidence_match_nothing():
    space = R.Space(np.zeros((0, 4), np.float32), np.zeros((0, 4), np.float32), 10.0, 0.0)
    emb = np.eye(4, dtype=np.float32)[:2]
    empty = R.compile_category(1, "c", 0.4, R.normalize_rules({}), {})
    assert {e.decision for e in R.evaluate(empty, emb, space, [R.Item(), R.Item()])} == {"rejected"}
    people = R.compile_category(2, "p", 0.4, R.normalize_rules({"people": {"min": 1}}), {})
    det = R.Detections(1, 2, [("person", 0.9, [0.1, 0.1, 0.9, 0.9])])
    out = R.evaluate(people, emb[:1], space, [R.Item(det)])
    assert out[0].decision == "strong"                                                  # explicit constraint


def test_hard_reasons_render_as_text():
    raw = json.dumps([{"rule": "people.max", "detail": "1 people detected (allowed 0)"}])
    assert review.reason_text(raw) == "people.max: 1 people detected (allowed 0)"
    assert H.format_reasons(raw) == ["people.max: 1 people detected (allowed 0)"]
    assert "[object Object]" not in review.reason_text(raw)


# ============================================================================ pure hierarchy
def _probs(**over):
    base = {a: np.full(len(v), 1.0 / len(v)) for a, v in H.ATTRIBUTES.items()}
    for attr, value in over.items():
        names = [x for x, _, _ in H.ATTRIBUTES[attr]]
        p = np.full(len(names), 0.02)
        p[names.index(value)] = 1.0
        base[attr] = p / p.sum()
    return base


def test_person_detected_never_garment_product():
    det = H.Detected(1, [(0.95, [0.2, 0.1, 0.8, 0.9])], faces=1)
    r = H.classify_one(det, _probs(garment="yes", dye="ice_dye", composition="isolated_product"))
    assert r["root"] == "people_apparel" and r["sub"] == "people_apparel/hand_dyed"
    assert any("Person evidence" in x for x in r["exclusions"]["garment_products"])


def test_uncertain_person_box_blocks_garment_only():
    det = H.Detected(0, [(0.42, [0.0, 0.5, 0.2, 1.0])])
    r = H.classify_one(det, _probs(garment="yes", dye="ice_dye", composition="isolated_product"))
    assert r["root"] != "garment_products"
    assert r["status"] == "ambiguous"


def test_specific_and_broad_fallback():
    det = H.Detected(0, [])
    specific = H.classify_one(det, _probs(garment="yes", dye="ice_dye", composition="isolated_product",
                                          person_probe="none"))
    assert (specific["status"], specific["sub"]) == ("specific", "garment_products/hand_dyed")
    # Dye unknown (uniform): the reliable broad parent is kept without claiming a subcategory.
    broad = H.classify_one(det, _probs(garment="yes", composition="isolated_product", person_probe="none"))
    assert (broad["status"], broad["root"], broad["sub"]) == ("broad", "garment_products", None)
    assert "uncertain" in broad["reason"]


def test_caption_mentioning_person_blocks_garment_only():
    det = H.Detected(0, [], caption="a woman wearing a tie dye shirt")
    r = H.classify_one(det, _probs(garment="yes", dye="tie_dye", composition="isolated_product", person_probe="none"))
    assert r["root"] != "garment_products"


def test_knn_leave_one_out_and_direction():
    emb = np.stack([E[0], E[1], E[0] * 0.9 + E[2] * 0.1])
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    logits = {"dye": np.zeros((3, len(H.ATTRIBUTES["dye"])))}
    refs = H.References({"dye": (np.array([1, 2]), emb[:2], np.array([0, 2]))})     # 1 = ice dye, 2 = solid
    out = H.knn_adjust(logits, emb, [1, 2, 3], refs)["dye"]
    assert out[2, 0] > out[2, 2]                 # unlabelled image like #1 moves towards ice dye
    assert np.all(np.isfinite(out))              # #1 and #2 only see the other example (leave-one-out)


# ============================================================================ database + API
def _evaluate(conn):
    return H.evaluate(conn)


def test_evaluate_writes_results_and_hier_rows(hlib):
    _, conn, client = hlib
    state = _evaluate(conn)
    assert state["images"] == len(IMAGES)
    rows = {r["content_id"]: dict(r) for r in conn.execute("SELECT * FROM hierarchy_results")}
    assert set(rows) == set(IMAGES)
    assert rows[2]["root_key"] != "garment_products"              # model with a detected person
    nodes = H.node_ids(conn)
    hier = conn.execute("SELECT count(*) FROM content_categories WHERE source='hier'").fetchone()[0]
    assert hier == sum(bool(r["root_key"]) + bool(r["sub_key"]) for r in rows.values())
    # A full category re-apply never removes hierarchy rows; taxonomy categories are not rule-evaluated.
    service.apply_categories(conn, None)
    assert conn.execute("SELECT count(*) FROM content_categories WHERE source='hier'").fetchone()[0] == hier
    assert not conn.execute("SELECT 1 FROM category_evidence WHERE category_id IN (SELECT value FROM json_each(?))",
                            (json.dumps(list(nodes.values())),)).fetchone()
    # Re-evaluation is idempotent.
    _evaluate(conn)
    assert conn.execute("SELECT count(*) FROM content_categories WHERE source='hier'").fetchone()[0] == hier
    body = ok(client.get("/api/hierarchy/taxonomy"))
    assert {n["key"] for n in body["nodes"]} == set(H.NODES) and all(n["category_id"] for n in body["nodes"])


def test_basis_selects_folder_categories(hlib, tmp_path):
    _, conn, _ = hlib
    _evaluate(conn)
    nodes = H.node_ids(conn)
    custom = conn.execute("""INSERT INTO categories(name,kind,prompts_json,created_at,priority,organizational)
                             VALUES ('Mine','custom','[]','2026-01-01',99,1)""").lastrowid
    conn.execute("INSERT INTO content_categories VALUES (2,?,0.9,'ai','auto','2026-01-01')", (custom,))
    by_cat = org.resolve(conn, [2], basis="categories")[2]
    by_hier = org.resolve(conn, [2], basis="hierarchy")[2]
    assert by_cat["primary_id"] == custom
    root = conn.execute("SELECT root_key FROM hierarchy_results WHERE content_id=2").fetchone()[0]
    if root:
        assert by_hier["primary_id"] == nodes[root] and by_hier["rel_dir"].startswith(H.NODES[root].folder)
    assert any(t["tag"] == "Mine" for t in by_hier["tags"])       # custom category becomes a descriptive tag
    with pytest.raises(ValueError):
        org.check({"layout": "organized", "basis": "nonsense"})
    assert org.check({"layout": "organized", "basis": "hierarchy"})["basis"] == "hierarchy"


def test_calibration_labels_split_and_metrics(hlib):
    _, conn, client = hlib
    _evaluate(conn)
    seeded = ok(client.post("/api/calibration/seed", json={"random_size": 4, "challenge": [1, 2]}))
    assert seeded["added"] == 6
    splits = dict(conn.execute("SELECT content_id, split FROM calibration_items"))
    assert splits[1] == splits[2] == "calibration"
    assert sorted(v for k, v in splits.items() if k not in (1, 2)).count("holdout") == 2
    page = ok(client.get("/api/calibration/items"))
    assert page["total"] == 6 and page["items"][0]["prediction"] is not None
    assert page["items"][0]["destination"]["rel_dir"]
    # Metrics are empty until humans confirm labels.
    m = ok(client.get("/api/calibration/metrics"))
    assert m["samples"]["holdout"]["labelled_nodes"] == 0
    holdout = [k for k, v in splits.items() if v == "holdout"]
    ok(client.put(f"/api/calibration/items/{holdout[0]}", json={"label": {"node": "other", "person": "none"}}))
    ok(client.post("/api/calibration/bulk", json={"content_ids": [1, 2], "label": {"dye": "ice_dye"}}))
    ok(client.put("/api/calibration/items/2", json={"label": {"node": "people_apparel/hand_dyed", "person": "person"},
                                                   "merge": True}))
    assert json.loads(conn.execute("SELECT label_json FROM calibration_items WHERE content_id=2").fetchone()[0]) == \
        {"dye": "ice_dye", "node": "people_apparel/hand_dyed", "person": "person"}
    m = ok(client.get("/api/calibration/metrics"))
    assert m["samples"]["holdout"]["labelled_nodes"] == 1
    # The confirmed node is a manual taxonomy decision (subcategory + parent) that organization honours.
    nodes = H.node_ids(conn)
    manual = {r[0] for r in conn.execute("SELECT category_id FROM content_categories WHERE content_id=2 AND source='user'")}
    assert manual == {nodes["people_apparel/hand_dyed"], nodes["people_apparel"]}
    info = org.resolve(conn, [2], basis="hierarchy")[2]
    assert info["rel_dir"] == "02 People and Apparel Photography/Models in Hand-Dyed Garments"
    # Re-evaluation keeps manual rows; only calibration-split labels become references.
    state = _evaluate(conn)
    assert state["reference_examples"] == 2
    assert {r[0] for r in conn.execute("SELECT category_id FROM content_categories WHERE content_id=2 AND source='user'")} == manual
    with pytest.raises(Exception):
        H.save_label(conn, [2], {"node": "not-a-node"})
    r = client.put("/api/calibration/items/2", json={"label": {"node": "bogus"}})
    assert r.status_code == 422


def test_review_lanes_and_category_filter(hlib):
    _, conn, client = hlib
    _evaluate(conn)
    conn.execute("""INSERT INTO categories(id,name,kind,prompts_json,created_at,rules_digest) VALUES
                    (900,'Garments','custom','[]','2026-01-01','dg')""")
    conn.execute("""INSERT INTO category_evidence(content_id,category_id,model,rules_digest,decision,score,
                    hard_reasons_json,updated_at) VALUES (2,900,'m','dg','rejected',0.1,?, '2026-01-01')""",
                 (json.dumps([{"rule": "people.max", "detail": "1 people detected (allowed 0)"}]),))
    summary = ok(client.get("/api/review/summary"))
    kinds = {k["kind"]: k for k in summary["kinds"]}
    assert kinds["hard_rejections"]["count"] == 1 and kinds["hard_rejections"]["informational"]
    assert summary["total"] == sum(k["count"] for k in summary["kinds"] if not k["informational"])
    items = ok(client.get("/api/review/items", params={"kind": "hard_rejections", "category_id": 900}))
    assert items["total"] == 1 and items["items"][0]["detail"] == "Rejected: people.max: 1 people detected (allowed 0)"
    assert ok(client.get("/api/review/items", params={"kind": "hard_rejections", "category_id": 901}))["total"] == 0
    queues = ok(client.get("/api/review/queues", params={"kind": "hard_rejections"}))["queues"]
    assert queues == [{"category_id": 900, "name": "Garments", "count": 1}]
    amb = conn.execute("SELECT count(*) FROM hierarchy_results WHERE status='ambiguous'").fetchone()[0]
    assert kinds["hierarchy_ambiguous"]["count"] == amb


def test_hierarchy_preview_compares_bases(hlib):
    _, conn, client = hlib
    _evaluate(conn)
    body = ok(client.get("/api/hierarchy/preview"))
    assert body["hierarchy"]["total"] == body["categories"]["total"] == len(IMAGES)
    organized = body["hierarchy"]["total"] - body["hierarchy"]["unsorted"]
    assert organized == conn.execute("SELECT count(*) FROM hierarchy_results WHERE status<>'ambiguous'").fetchone()[0]
