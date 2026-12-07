"""Manual organizational precedence and explicit unknown label states (v0.4.0 reference learning).

Regression cases from the general acceptance library: #64 (confirmed Needs category review still resolved to
Hand-Dyed Garments) and #629 (confirmed broad Garment Product Photography received the inferred Hand-Dyed child)."""
from __future__ import annotations

import json

import pytest

from imagevault import organization as org
from imagevault.ai import hierarchy as H, manual_decisions as MD
from imagevault.archive import managed
from imagevault.export import selection
from test_v040_hierarchy import hlib, lib, ok  # noqa: F401 (shared pytest fixtures)

HAND = "01 Garment Product Photography/Hand-Dyed Garments"


def _auto(conn, cid, root, sub=None, status="specific"):
    """An automatic hierarchy prediction exactly as ``evaluate`` stores it."""
    nodes = H.ensure_taxonomy(conn)
    conn.execute("""INSERT INTO hierarchy_results(content_id,model,digest,root_key,sub_key,status,confidence,reason,
                                                  result_json,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(content_id) DO UPDATE SET root_key=excluded.root_key, sub_key=excluded.sub_key,
                    status=excluded.status, result_json=excluded.result_json""",
                 (cid, "m", "d", root, sub, status, 0.9, "auto", json.dumps({"root": root, "sub": sub, "attributes": {
                     "garment": {"yes": 1.0, "no": 0.0}, "composition": {"isolated_product": 1.0, "graphic": 0.0,
                                                                         "collage": 0.0}}}), "2026"))
    for key in (root, sub):
        if key:
            conn.execute("""INSERT INTO content_categories(content_id,category_id,score,source,state,updated_at)
                            VALUES (?,?,0.9,'hier','auto','2026') ON CONFLICT DO NOTHING""", (cid, nodes[key]))
    conn.commit()
    return nodes


def _dest(conn, cid, **kw):
    return org.resolve(conn, [cid], basis="hierarchy", **kw)[cid]


def test_confirmed_needs_review_is_authoritative_and_automatic_prediction_is_kept(hlib):
    _, conn, client = hlib
    nodes = _auto(conn, 1, "garment_products", "garment_products/hand_dyed")
    assert _dest(conn, 1)["rel_dir"] == HAND
    ok(client.put("/api/calibration/items/1", json={"label": {"broad_domain": "fashion", "node": "review"}}))
    eff = _dest(conn, 1)
    assert eff["primary_id"] is None and eff["rel_dir"] == "Unsorted"
    assert eff["reason"] == "fallback: needs category review: confirmed by you"
    assert eff["manual_decision"] == {"node": "review", "scope": "fixed"}
    assert _dest(conn, 1, automatic=True)["rel_dir"] == HAND                   # prediction preserved for comparison
    assert {r[0] for r in conn.execute("SELECT category_id FROM content_categories WHERE content_id=1 AND source='hier'")} \
        == {nodes["garment_products"], nodes["garment_products/hand_dyed"]}
    assert "Hand-Dyed Garments" not in selection.categories(conn, 1)          # export / consolidation agree
    item = ok(client.get("/api/calibration/items"))["items"]
    row = next(i for i in item if i["content_id"] == 1)
    assert row["destination"]["rel_dir"] == "Unsorted" and row["automatic_destination"]["rel_dir"] == HAND


def test_confirmed_broad_destination_is_fixed_unless_inference_is_permitted(hlib):
    _, conn, client = hlib
    _auto(conn, 1, "garment_products", "garment_products/hand_dyed")
    ok(client.put("/api/calibration/items/1", json={"label": {"node": "garment_products", "garment": "yes"}}))
    eff = _dest(conn, 1)
    assert eff["rel_dir"] == "01 Garment Product Photography" and eff["sub_id"] is None
    assert "fixed" in eff["reason"]
    ok(client.put("/api/calibration/items/1", json={"label": {"node": "garment_products", "node_scope": "infer"}}))
    eff = _dest(conn, 1)
    assert eff["rel_dir"] == HAND and "subcategory inferred" in eff["reason"]
    # Dye explicitly unknown: a dye-based child is unsupported specificity and is not inferred.
    ok(client.put("/api/calibration/items/1", json={"label": {"node": "garment_products", "node_scope": "infer",
                                                             "field_states": {"dye": "unknown"}}}))
    assert _dest(conn, 1)["rel_dir"] == "01 Garment Product Photography"
    # node_scope only applies to broad destinations
    ok(client.put("/api/calibration/items/1", json={"label": {"node": "garment_products/other", "node_scope": "infer"}}))
    stored = json.loads(conn.execute("SELECT label_json FROM calibration_items WHERE content_id=1").fetchone()[0])
    assert "_node_scope" not in stored
    assert _dest(conn, 1)["rel_dir"] == "01 Garment Product Photography/Other Garments"
    r = client.put("/api/calibration/items/1", json={"label": {"node": "garment_products", "node_scope": "always"}})
    assert r.status_code == 422


def test_relabelling_restores_the_automatic_rows_and_pending_returns_to_automatic(hlib):
    _, conn, client = hlib
    nodes = _auto(conn, 1, "garment_products", "garment_products/hand_dyed")
    ok(client.put("/api/calibration/items/1", json={"label": {"node": "garment_products/hand_dyed"}}))
    ok(client.put("/api/calibration/items/1", json={"label": {"node": "review"}}))
    assert {r[0] for r in conn.execute("SELECT category_id FROM content_categories WHERE content_id=1")} == \
        {nodes["garment_products"], nodes["garment_products/hand_dyed"]}          # automatic rows not lost
    assert _dest(conn, 1)["rel_dir"] == "Unsorted"
    ok(client.put("/api/calibration/items/1", json={"label": {"node": "review"}, "status": "pending"}))
    assert _dest(conn, 1)["rel_dir"] == HAND


def test_manual_library_override_to_a_broad_folder_is_not_given_an_inferred_child(hlib):
    _, conn, _ = hlib
    nodes = _auto(conn, 1, "garment_products", "garment_products/hand_dyed")
    org.set_override(conn, [1], nodes["garment_products"], None)
    assert _dest(conn, 1)["rel_dir"] == "01 Garment Product Photography"
    org.set_override(conn, [1], nodes["garment_products"], nodes["garment_products/hand_dyed"])
    assert _dest(conn, 1)["rel_dir"] == HAND


def test_review_decision_keeps_ambiguous_images_in_the_review_lane(hlib):
    _, conn, _ = hlib
    from imagevault import review
    _auto(conn, 1, None, None, status="ambiguous")
    _auto(conn, 2, None, None, status="ambiguous")
    H.save_label(conn, [1], {"node": "review"})
    H.save_label(conn, [2], {"node": "products"})
    sql = review._hierarchy_kind("ambiguous")
    ids = {r[1] for r in conn.execute(sql)}
    assert 1 in ids and 2 not in ids


def _archive(basis):
    return {"id": 77, "naming_json": None, "scope_json": "{}",
            "organization_json": json.dumps({"layout": "organized", **({"basis": basis} if basis else {})})}


def test_archive_digest_changes_when_a_hierarchy_decision_changes(hlib):
    _, conn, _ = hlib
    _auto(conn, 1, "garment_products", "garment_products/hand_dyed")
    H.save_label(conn, [1], {"node": "garment_products"})
    hier, cats = managed.library_digest(conn, _archive("hierarchy")), managed.library_digest(conn, _archive("categories"))
    H.save_label(conn, [1], {"node": "garment_products", "node_scope": "infer"})   # same rows, different folder
    assert managed.library_digest(conn, _archive("hierarchy")) != hier
    assert managed.library_digest(conn, _archive("categories")) == cats           # categories basis unaffected
    inherit = managed.library_digest(conn, _archive(None))
    conn.execute("INSERT INTO settings(key,value_json) VALUES ('organization_basis','\"hierarchy\"')")
    assert managed.library_digest(conn, _archive(None)) != inherit                # inherited basis change


def test_field_states_are_explicit_persisted_and_never_legacy_blanks(hlib):
    _, conn, client = hlib
    ok(client.put("/api/calibration/items/1", json={"label": {"garment": "yes", "node": "garment_products",
                                                             "field_states": {"dye": "unknown",
                                                                              "framing": "not_applicable"}}}))
    stored = json.loads(conn.execute("SELECT label_json FROM calibration_items WHERE content_id=1").fetchone()[0])
    assert stored["_field_states"] == {"dye": "unknown", "framing": "not_applicable"} and "dye" not in stored
    row = next(i for i in ok(client.get("/api/calibration/items"))["items"] if i["content_id"] == 1)
    assert row["field_states"] == {"dye": "unknown", "framing": "not_applicable"} and "_field_states" not in row["label"]
    # a value and a state for the same field, an unknown field, an unknown state
    for bad in ({"dye": "ice_dye", "field_states": {"dye": "unknown"}}, {"field_states": {"nope": "unknown"}},
                {"field_states": {"dye": "maybe"}}):
        assert client.put("/api/calibration/items/1", json={"label": bad}).status_code == 422
    # merge: a new value clears that field's state, other states stay
    ok(client.put("/api/calibration/items/1", json={"label": {"dye": "ice_dye"}, "merge": True}))
    stored = json.loads(conn.execute("SELECT label_json FROM calibration_items WHERE content_id=1").fetchone()[0])
    assert stored["dye"] == "ice_dye" and stored["_field_states"] == {"framing": "not_applicable"}
    # reserved keys cannot be injected through the label
    ok(client.put("/api/calibration/items/2", json={"label": {"garment": "no", "_field_states": {"dye": "unknown"},
                                                             "_provenance": "ai_assisted"}}))
    stored = json.loads(conn.execute("SELECT label_json FROM calibration_items WHERE content_id=2").fetchone()[0])
    assert stored == {"garment": "no"}
    # legacy blanks are unset, not unknown
    assert MD.suppressed(conn, [2]) == set() and (1, "framing") in MD.suppressed(conn, [1])


def test_unknown_states_suppress_automatic_values_and_never_teach(hlib):
    _, conn, client = hlib
    from test_v040_photo_attributes import _evaluate
    _evaluate(conn)
    before = {r[0] for r in conn.execute("SELECT attribute_key FROM content_photo_attributes WHERE content_id=1")}
    assert "framing" in before or "focus" in before
    states = {k: "unknown" for k in ("framing", "focus") if k in before}
    H.save_label(conn, [1], {"garment": "yes", "garment_type": "tshirt", "field_states": states})
    H.save_label(conn, [2], {"garment": "yes", "field_states": {"garment_type": "unknown", "dye": "unknown"}})
    _evaluate(conn)                                         # re-evaluation does not bring the automatic values back
    after = {r[0] for r in conn.execute("SELECT attribute_key FROM content_photo_attributes WHERE content_id=1")}
    assert not after & set(states)
    assert conn.execute("SELECT count(*) FROM content_garment_types WHERE content_id=2").fetchone()[0] == 0
    model = H.state(conn)["model"]
    refs, _ = H.load_references(conn, model, H.attributes_for(conn)[0])
    taught = {(int(c), a) for a, (ids, _, _) in refs.by_attr.items() for c in ids}
    assert not {(1, k) for k in states} & taught and (2, "dye") not in taught and (2, "garment_type") not in taught
    assert (1, "garment_type") in taught or (1, "garment") in taught


@pytest.mark.parametrize("field,value", [("image_origin", "Unknown"), ("text_presence", "Uncertain")])
def test_explicit_unknown_values_are_not_scored_as_truth(hlib, field, value):
    _, conn, _ = hlib
    from test_v040_photo_attributes import _evaluate
    _evaluate(conn)
    H.save_label(conn, [1], {field: value})
    attrs = H.metrics(conn)["samples"]["targeted"]["attributes"]
    assert field not in attrs
