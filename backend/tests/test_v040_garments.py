"""v0.4.0 user-managed garment taxonomy: defaults, management (create / rename / parent / merge / delete), shared
registry, hierarchical garment decision, calibration references, manual assignment preservation, library filter,
archive folder template and filename field. Synthetic embeddings and stub models only (no GPU, no downloads)."""
from __future__ import annotations

import json
from contextlib import closing

import numpy as np
import pytest

from imagevault import organization as org
from imagevault.ai import garments as G, hierarchy as H
from imagevault.api.routes.images import ImageQueryV031, _filters
from imagevault.db.database import connect, init_db
from imagevault.naming.templates import NameParts, render, validate_template
from test_v040_hierarchy import hlib, ok  # noqa: F401
from test_v031_rules_service import IMAGES, lib  # noqa: F401

NEW = ["Kimono", "Cardigan", "Duster", "Shrug", "Tunic", "Halter Top", "Camisole", "Romper", "Jumpsuit",
       "Swimwear Cover-up"]


def _keys(client):
    return {t["key"]: t for t in ok(client.get("/api/garment-types"))["types"]}


def test_defaults_include_requested_types_with_parents(hlib):
    _, conn, client = hlib
    types = ok(client.get("/api/garment-types"))["types"]
    by_name = {t["name"]: t for t in types}
    assert set(NEW) <= set(by_name)
    assert by_name["Kimono"]["parent_key"] == "layers" and by_name["Camisole"]["parent_key"] == "tops"
    assert by_name["Swimwear Cover-up"]["parent_key"] == "swim"
    order = [t["key"] for t in types]                       # tree order: parent before its children
    assert order.index("layers") < order.index("kimono") and by_name["Kimono"]["depth"] == 1
    # the v0.4.0 built-in values keep their keys and prompts
    assert by_name["T-shirt"]["key"] == "tshirt" and by_name["T-shirt"]["prompts"] == ["a T-shirt", "a short sleeve t-shirt"]
    labels = ok(client.get("/api/hierarchy/taxonomy"))["labels"]["garment_type"]
    assert {"value": "kimono", "label": "Kimono", "parent": "layers", "depth": 1} in labels


def test_create_rename_parent_and_validation(hlib):
    _, conn, client = hlib
    body = ok(client.post("/api/garment-types", json={"name": "Bolero  Vest", "parent_key": "layers",
                                                      "synonyms": ["vest", "Vest"]}))
    t = body["type"]
    assert t["key"] == "bolero_vest" and t["name"] == "Bolero Vest" and t["synonyms"] == ["vest"]
    assert any(p == "a photo of a bolero vest" for p in _keys(client)["bolero_vest"]["effective_prompts"])
    assert client.post("/api/garment-types", json={"name": "bolero vest"}).status_code == 422   # duplicate name
    assert client.post("/api/garment-types", json={"name": "X", "parent_key": "nope"}).status_code == 422
    # rename keeps the key; a cycle is refused; clear_parent works
    t = ok(client.patch("/api/garment-types/bolero_vest", json={"name": "Waistcoat"}))["type"]
    assert t["key"] == "bolero_vest" and t["name"] == "Waistcoat"
    assert client.patch("/api/garment-types/layers", json={"parent_key": "bolero_vest"}).status_code == 422
    assert ok(client.patch("/api/garment-types/bolero_vest", json={"clear_parent": True}))["type"]["parent_key"] is None
    assert client.patch("/api/garment-types/missing", json={"name": "Y"}).status_code == 404


def test_garment_decision_falls_back_to_parent_category():
    pm = {"tops": None, "tshirt": "tops", "tank": "tops", "camisole": "tops", "kimono": "layers", "layers": None}
    confident = H.garment_decision({"tshirt": 0.8, "tank": 0.1, "kimono": 0.1}, 0.9, pm)
    assert confident == {"key": "tshirt", "level": "type", "confidence": 0.8}
    split = H.garment_decision({"tshirt": 0.35, "tank": 0.3, "camisole": 0.2, "kimono": 0.15}, 0.9, pm)
    assert split["key"] == "tops" and split["level"] == "group" and split["best_type"] == "tshirt"
    unsure = H.garment_decision({"tshirt": 0.3, "kimono": 0.3, "tank": 0.1, "bottoms": 0.3}, 0.9, pm)
    assert unsure["key"] is None and unsure["level"] == "uncertain"
    assert H.garment_decision({"tshirt": 0.9}, 0.2, pm)["level"] == "none"          # no garment visible
    assert H.decided_attributes({"garment": {"yes": 0.9, "no": 0.1}, "garment_type": {"tshirt": 0.35}}, split)[
        "garment_type"] == "tops"


def test_new_types_join_scoring_and_mark_results_stale(hlib):
    _, conn, client = hlib
    H.evaluate(conn)
    assert ok(client.get("/api/hierarchy/state"))["stale"] is False
    attrs, _ = H.attributes_for(conn)
    values = [v for v, _, _ in attrs["garment_type"]]
    assert "kimono" in values and "swim_coverup" in values
    assert "a kimono style cardigan with wide sleeves" in attrs["garment"][0][2]     # also counts as a garment
    ok(client.post("/api/garment-types", json={"name": "Poncho", "parent_key": "layers"}))
    assert ok(client.get("/api/hierarchy/state"))["stale"] is True
    H.evaluate(conn)
    res = json.loads(conn.execute("SELECT result_json FROM hierarchy_results WHERE content_id=1").fetchone()[0])
    assert "poncho" in res["attributes"]["garment_type"] and "garment_type" in res
    assert ok(client.get("/api/hierarchy/state"))["stale"] is False


def test_manual_garment_type_survives_reevaluation_and_teaches_only_from_calibration(hlib):
    _, conn, client = hlib
    H.evaluate(conn)
    ok(client.post("/api/calibration/seed", json={"random_size": 2, "challenge": [1, 2]}))
    holdout = [r[0] for r in conn.execute("SELECT content_id FROM calibration_items WHERE split='holdout'")]
    ok(client.put("/api/calibration/items/1", json={"label": {"garment_type": "kimono"}}))
    ok(client.put("/api/calibration/items/2", json={"label": {"garment_type": "duster"}}))
    ok(client.put(f"/api/calibration/items/{holdout[0]}", json={"label": {"garment_type": "romper"}}))
    assert client.put("/api/calibration/items/1", json={"label": {"garment_type": "nonsense"}}).status_code == 422
    rows = dict(conn.execute("SELECT content_id, type_key FROM content_garment_types WHERE source='user'"))
    assert rows == {1: "kimono", 2: "duster", holdout[0]: "romper"}
    H.evaluate(conn)                                                         # re-evaluation keeps manual rows
    assert dict(conn.execute("SELECT content_id, type_key FROM content_garment_types WHERE source='user'")) == rows
    attrs, _ = H.attributes_for(conn)
    refs, _ = H.load_references(conn, H._space(conn, False, attrs)[0], attrs)
    ids, _, val = refs.by_attr["garment_type"]
    names = [v for v, _, _ in attrs["garment_type"]]
    assert sorted(int(i) for i in ids) == [1, 2] and holdout[0] not in ids   # held-out labels never teach
    assert {names[v] for v in val} == {"kimono", "duster"}
    # removing the label restores the automatic assignment
    ok(client.put("/api/calibration/items/1", json={"label": {}, "status": "pending"}))
    row = conn.execute("SELECT source FROM content_garment_types WHERE content_id=1").fetchone()
    assert row is None or row[0] == "auto"


def test_merge_moves_labels_and_delete_requires_merge(hlib):
    _, conn, client = hlib
    H.evaluate(conn)
    ok(client.post("/api/garment-types", json={"name": "Kimono Jacket", "parent_key": "tops"}))
    ok(client.post("/api/garment-types", json={"name": "Kimono Sleeve", "parent_key": "kimono_jacket"}))
    ok(client.put("/api/calibration/items/1", json={"label": {"garment_type": "kimono_jacket", "dye": "ice_dye"}}))
    assert client.delete("/api/garment-types/kimono_jacket").status_code == 422      # confirmed label uses it
    assert client.delete("/api/garment-types/kimono").status_code == 422             # defaults cannot be deleted
    merged = ok(client.post("/api/garment-types/kimono_jacket/merge", json={"into": "kimono"}))["type"]
    assert "Kimono Jacket" in merged["synonyms"]
    assert json.loads(conn.execute("SELECT label_json FROM calibration_items WHERE content_id=1").fetchone()[0]) == \
        {"garment_type": "kimono", "dye": "ice_dye"}
    assert conn.execute("SELECT type_key FROM content_garment_types WHERE content_id=1").fetchone()[0] == "kimono"
    assert G.resolve_key(conn, "kimono_jacket") == "kimono"
    keys = _keys(client)
    assert "kimono_jacket" not in keys and keys["kimono_sleeve"]["parent_key"] == "kimono"
    # an old label value still validates (resolves through the merge)
    ok(client.put("/api/calibration/items/2", json={"label": {"garment_type": "kimono_jacket"}}))
    assert json.loads(conn.execute("SELECT label_json FROM calibration_items WHERE content_id=2").fetchone()[0]) == \
        {"garment_type": "kimono"}
    ok(client.delete("/api/garment-types/kimono_sleeve"))                             # unused custom type
    assert "kimono_sleeve" not in _keys(client)
    assert client.post("/api/garment-types/kimono/merge", json={"into": "kimono"}).status_code == 422


def test_shared_types_reach_other_libraries(hlib, tmp_path):
    settings, conn, client = hlib
    ok(client.post("/api/garment-types", json={"name": "Wrap Skirt", "parent_key": "one_pieces", "shared": True,
                                               "synonyms": ["sarong skirt"]}))
    ok(client.post("/api/garment-types", json={"name": "Private Type"}))
    registry = G.read_registry(settings.app_dir)
    assert [d["key"] for d in registry] == ["wrap_skirt"]
    other = tmp_path / "other.db"
    init_db(other)
    with closing(connect(other)) as c2:
        assert G.import_shared(c2, settings.app_dir) == 1
        t = {x["key"]: x for x in G.listing(c2)}["wrap_skirt"]
        assert t["shared"] and t["parent_key"] == "one_pieces" and t["synonyms"] == ["sarong skirt"]
        assert G.import_shared(c2, settings.app_dir) == 0                   # idempotent
        # a rename in the first library propagates
        ok(client.patch("/api/garment-types/wrap_skirt", json={"name": "Wrap"}))
        assert G.import_shared(c2, settings.app_dir) == 1
        assert {x["key"]: x for x in G.listing(c2)}["wrap_skirt"]["name"] == "Wrap"
    ok(client.patch("/api/garment-types/wrap_skirt", json={"shared": False}))
    assert G.read_registry(settings.app_dir) == []


def _filtered(conn, keys):
    where, args = _filters(ImageQueryV031(garment_types=keys))
    return {r[0] for r in conn.execute(f"SELECT c.id FROM files f JOIN contents c ON c.id=f.content_id WHERE {where}", args)}


def test_filter_folder_template_and_filename(hlib):
    _, conn, client = hlib
    H.evaluate(conn)
    conn.execute("DELETE FROM content_garment_types")
    ok(client.put("/api/calibration/items/1", json={"label": {"garment_type": "camisole"}}))
    ok(client.put("/api/calibration/items/2", json={"label": {"garment_type": "kimono"}}))
    assert _filtered(conn, ["camisole"]) == {1}
    assert _filtered(conn, ["tops"]) == {1}                              # a parent category includes its subtypes
    assert _filtered(conn, ["tops", "layers"]) == {1, 2}
    # archive folder template
    assert org.check_template("{primary}/{garment_type}") == "{primary}/{garment_type}"
    archive = {"id": None, "organization": {"layout": "organized", "basis": "hierarchy",
                                            "fallback": "Unsorted/{garment_type}"}, "scope_json": "{}"}
    nodes = H.node_ids(conn)
    conn.execute("UPDATE destination_mappings SET template=? WHERE archive_id IS NULL AND category_id=?",
                 ("{primary}/{garment_type}", nodes["people_apparel"]))
    ok(client.put("/api/calibration/items/2", json={"label": {"garment_type": "kimono", "node": "people_apparel"}}))
    info = org.resolve(conn, [1, 2], archive)
    assert info[2]["rel_dir"].endswith("/Kimono")
    assert info[1]["rel_dir"].endswith("Camisole") or "Camisole" not in info[1]["rel_dir"]
    # AI filename field
    validate_template("{garment_type} {description}")
    assert render("{garment_type} {description}", NameParts(garment_type="Halter Top", description="red"),
                  sep="-", case="lower") == "halter-top-red"
    assert render("{garment_type} {description}", NameParts(description="red"), sep="-", case="lower") == "red"
