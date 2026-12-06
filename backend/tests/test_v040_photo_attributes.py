"""Photo attribute taxonomy, hierarchy, calibration, and search with synthetic data."""
from __future__ import annotations

import json
from contextlib import closing

import numpy as np
import pytest

from imagevault.ai import hierarchy as H, photo_attributes as PA, search, service
from imagevault.api.routes.images import ImageQueryV031, _filters
from imagevault.config import Settings
from imagevault.db.database import connect, init_db, transaction, utcnow
from test_v040_hierarchy import hlib, lib, ok  # noqa: F401 (shared pytest fixtures)


def _label(conn, cid):
    raw, = conn.execute("SELECT label_json FROM calibration_items WHERE content_id=?", (cid,)).fetchone()
    return json.loads(raw) if raw else None


def _assignment(conn, cid, attr):
    row = conn.execute(
        "SELECT value_key, source, confidence FROM content_photo_attributes WHERE content_id=? AND attribute_key=?",
        (cid, attr),
    ).fetchone()
    return tuple(row) if row is not None else None


def _setting(conn, key):
    value, = conn.execute("SELECT value_json FROM settings WHERE key=?", (key,)).fetchone()
    return json.loads(value)


def _evaluate(conn):
    attrs, _ = H.attributes_for(conn)
    service._text_vectors(conn, H.prompt_texts(H.D.scoring_attributes()), need_model=True)
    # Populate the cache with the fixture's fake text encoder. Evaluation reads the real cache.
    service._text_vectors(conn, H.prompt_texts(attrs), need_model=True)
    service._logit_cache(conn, need_model=True)
    return H.evaluate(conn, need_model=False)


def test_defaults_are_seeded_once_and_label_only_values_are_never_scored(hlib):
    _, conn, _ = hlib
    PA.ensure_defaults(conn)
    available = PA.label_values(conn)
    assert set(available) == {"person_presence", "framing", "focus", "view_angle", "presentation", "face"}
    assert set(available["person_presence"]) == {"none", "single", "multiple", "body_part", "uncertain"}
    assert {"cropped", "not_applicable"} <= set(available["framing"])
    assert {"garment_worn", "body_feature"} <= set(available["focus"])
    assert {"back", "other"} <= set(available["view_angle"])
    assert {"flat_lay", "other"} <= set(available["presentation"])
    assert set(available["face"]) == {"full", "partial", "not_visible"}

    label_only = {("person_presence", "uncertain"), ("presentation", "other"), ("view_angle", "other")}
    assert PA.label_only(conn) == label_only
    scored = PA.scored(conn)
    assert set(scored) == set(available)
    assert {(key, value) for key, values in scored.items() for value, _, _ in values} == {
        (key, value) for key, values in available.items() for value in values
    } - label_only
    assert all(prompts for values in scored.values() for _, _, prompts in values)

    PA.update_value(conn, "face", "full", name="Whole face")
    before = conn.total_changes
    PA.ensure_defaults(conn)
    assert conn.total_changes == before
    assert next(name for key, name, _ in PA.scored(conn)["face"] if key == "full") == "Whole face"


def test_legacy_label_migration_preserves_labels_and_runs_once(hlib):
    _, conn, _ = hlib
    old = [
        (1, "challenge", "calibration", "confirmed", {"person": "none", "garment": "yes", "note": "Keep me"}),
        (2, "random", "holdout", "confirmed", {"person": "body_part", "dye": "solid"}),
        (3, "manual", "calibration", "confirmed", {"person": "person", "node": "people_apparel"}),
        (4, "random", "holdout", "skipped", {"person": "none", "framing": "not_applicable", "person_presence": "none"}),
    ]
    with transaction(conn):
        conn.executemany(
            """INSERT INTO calibration_items(content_id,sample,split,status,label_json,position,updated_at)
               VALUES (?,?,?,?,?,?,?)""",
            [(cid, sample, split, status, json.dumps(label), cid, utcnow()) for cid, sample, split, status, label in old],
        )
    PA.ensure_defaults(conn)
    additions = {1: {"person_presence": "none", "framing": "not_applicable"}, 2: {"person_presence": "body_part"}}
    for cid, sample, split, status, label in old:
        assert _label(conn, cid) == {**label, **additions.get(cid, {})}
        stored = conn.execute("SELECT sample,split,status,position FROM calibration_items WHERE content_id=?", (cid,))
        assert tuple(stored.fetchone()) == (sample, split, status, cid)
    assert _assignment(conn, 1, "person_presence") == ("none", "user", None)
    assert _assignment(conn, 1, "framing") == ("not_applicable", "user", None)
    assert _assignment(conn, 2, "person_presence") == ("body_part", "user", None)
    assert _assignment(conn, 2, "framing") is None
    assert _assignment(conn, 4, "person_presence") is None

    marker = "photo_attributes_label_migration"
    report = _setting(conn, marker)
    assert {k: report[k] for k in ("labels", "migrated", "kept_legacy_only")} == {
        "labels": 4, "migrated": 2, "kept_legacy_only": 2,
    }
    assert report["at"]
    H.save_label(conn, [5], {"person": "none"})
    PA.ensure_defaults(conn)
    assert _label(conn, 5) == {"person": "none"}
    assert _setting(conn, marker) == report


def test_evidence_adjust_uses_people_faces_and_present():
    probs = {
        "person_presence": {"none": 0.7, "single": 0.2, "multiple": 0.05, "body_part": 0.05},
        "framing": {"cropped": 0.95, "not_applicable": 0.05},
        "face": {"full": 0.03, "partial": 0.02, "not_visible": 0.95},
    }
    detected = PA.evidence_adjust(probs, present=0.93, body_share=0.05, n_people=2, faces=1)
    presence = detected["person_presence"]
    assert presence["multiple"] > 0.75
    assert presence["none"] == pytest.approx(0.07)
    assert detected["face"]["full"] + detected["face"]["partial"] > 0.9

    absent = PA.evidence_adjust(probs, present=0.01, body_share=0.05, n_people=0, faces=0)
    assert absent["person_presence"]["none"] == pytest.approx(0.99)
    assert absent["framing"]["not_applicable"] == pytest.approx(0.99)
    assert absent["face"]["not_visible"] >= 0.99
    assert probs["person_presence"]["none"] == 0.7
    assert probs["face"]["not_visible"] == 0.95


def _probs(attrs, **choices):
    return {
        attr: np.array([float(key == choices[attr]) for key, _, _ in values])
        if attr in choices else np.full(len(values), 1 / len(values))
        for attr, values in attrs.items()
    }


@pytest.mark.parametrize(
    "framing,face,focus,garment",
    [
        ("not_applicable", "not_visible", "product", "yes"),
        ("cropped", "not_visible", "garment_worn", "yes"),
        ("full_body", "full", "lifestyle", "no"),
    ],
)
def test_person_exclusions_ignore_photo_attributes(hlib, framing, face, focus, garment):
    _, conn, _ = hlib
    attrs, parents = H.attributes_for(conn)
    det = H.Detected(1, [(0.95, [0.2, 0.1, 0.8, 0.9])])
    probs = _probs(
        attrs, composition="isolated_product", person_presence="none", person_probe="none",
        framing=framing, face=face, focus=focus, garment=garment,
    )
    result = H.classify_one(det, probs, attrs, parents)
    assert result["root"] == "people_apparel"
    for root in ("garment_products", "other"):
        assert any("Person evidence" in reason for reason in result["exclusions"][root])
    assert result["attributes"]["person_presence"]["none"] == pytest.approx(0.05)


@pytest.mark.parametrize(
    "focus, expected",
    [("garment_worn", "people_apparel/hand_dyed"), ("body_feature", "people_apparel/body_detail")],
)
def test_cropped_model_routing_depends_on_focus(hlib, focus, expected):
    _, conn, _ = hlib
    attrs, parents = H.attributes_for(conn)
    det = H.Detected(1, [(0.95, [0.2, 0.1, 0.8, 0.9])], faces=0)
    probs = _probs(
        attrs, composition="isolated_product", garment="yes", dye="ice_dye", person_split="body_part",
        framing="cropped", face="not_visible", focus=focus,
    )
    result = H.classify_one(det, probs, attrs, parents)
    assert result["root"] == "people_apparel"
    assert result["sub"] == expected


def test_saved_person_label_survives_evaluation_and_clear_restores_auto(hlib):
    _, conn, _ = hlib
    _evaluate(conn)
    original = _assignment(conn, 1, "person_presence")
    assert original is not None and original[:2] == ("none", "auto")

    H.save_label(conn, [1], {"person_presence": "single", "note": "reviewed"})
    assert _label(conn, 1) == {"person_presence": "single", "person": "person", "note": "reviewed"}
    assert _assignment(conn, 1, "person_presence") == ("single", "user", None)
    _evaluate(conn)
    assert _assignment(conn, 1, "person_presence") == ("single", "user", None)

    H.save_label(conn, [1], {"person_presence": "uncertain", "person": "person"})
    assert _label(conn, 1) == {"person_presence": "uncertain"}
    assert _assignment(conn, 1, "person_presence") == ("uncertain", "user", None)
    _evaluate(conn)
    assert _assignment(conn, 1, "person_presence") == ("uncertain", "user", None)
    H.save_label(conn, [1], {}, status="pending")
    assert _label(conn, 1) is None
    assert _assignment(conn, 1, "person_presence") == original


@pytest.mark.parametrize(
    "label, message",
    [({"x_missing": "single"}, "Unknown attribute"), ({"person_presence": "ghost"}, "person_presence must be")],
)
def test_invalid_photo_labels_are_rejected(hlib, label, message):
    _, conn, _ = hlib
    with pytest.raises(ValueError, match=message):
        H.save_label(conn, [1], label)
    assert conn.execute("SELECT count(*) FROM calibration_items").fetchone()[0] == 0


def test_bulk_merge_uncertain_presence_removes_existing_legacy_person(hlib):
    _, conn, client = hlib
    H.save_label(conn, [1], {"person_presence": "single", "note": "Keep me"})
    ok(client.post("/api/calibration/bulk", json={
        "content_ids": [1], "label": {"person_presence": "uncertain"}, "merge": True,
    }))
    assert _label(conn, 1) == {"person_presence": "uncertain", "note": "Keep me"}


def test_references_use_calibration_split_and_metrics_skip_label_only_values(hlib):
    _, conn, _ = hlib
    H.seed_calibration(conn, challenge=[1, 2], random_size=4)
    held_out = [row[0] for row in conn.execute("SELECT content_id FROM calibration_items WHERE split='holdout'")]
    assert len(held_out) == 2
    H.save_label(conn, [1], {"person_presence": "single", "view_angle": "front"})
    H.save_label(conn, [2], {"person_presence": "uncertain", "view_angle": "other"})
    H.save_label(conn, held_out, {"person_presence": "multiple", "view_angle": "back"})

    state = _evaluate(conn)
    attrs, _ = H.attributes_for(conn)
    refs, digest = H.load_references(conn, state["model"], attrs)
    assert refs is not None
    for attr, expected in (("person_presence", "single"), ("view_angle", "front")):
        ids, _, indexes = refs.by_attr[attr]
        assert ids.tolist() == [1]
        assert [attrs[attr][i][0] for i in indexes] == [expected]
    assert not set(held_out) & {int(cid) for ids, _, _ in refs.by_attr.values() for cid in ids}

    samples = H.metrics(conn)["samples"]
    assert samples["challenge"]["confirmed"] == 2
    assert samples["challenge"]["attributes"]["person_presence"]["labelled"] == 1
    assert samples["challenge"]["attributes"]["view_angle"]["labelled"] == 1
    assert samples["holdout"]["attributes"]["person_presence"]["labelled"] == 2
    H.save_label(conn, held_out, {"person_presence": "none", "view_angle": "side"})
    assert H.load_references(conn, state["model"], attrs)[1] == digest


def test_first_attribute_list_returns_migration_report(hlib):
    _, conn, client = hlib
    response = ok(client.get("/api/photo-attributes"))
    assert response["migration"] == _setting(conn, "photo_attributes_label_migration")


def test_custom_attribute_api_lifecycle_and_digest(hlib):
    _, conn, client = hlib
    endpoint = "/api/photo-attributes"
    assert "person_presence" in {a["key"] for a in ok(client.get(endpoint))["attributes"]}
    attr = ok(client.post(endpoint, json={"name": "Lighting Setup", "values": ["Window Light", "Studio Flash"]}))
    key = attr["attribute"]["key"]
    assert key == "x_lighting_setup"
    path = f"{endpoint}/{key}"
    values = f"{path}/values"
    renamed = ok(client.patch(path, json={"name": "Lighting"}))["attribute"]
    assert (renamed["key"], renamed["name"]) == (key, "Lighting")

    state = _evaluate(conn)
    assert state["digest"] == H.current_digest(conn)
    assert ok(client.get(endpoint))["stale"] is False
    added = ok(client.post(values, json={"name": "Ring Light", "prompts": ["a ring-lit photo"]}))
    assert added["value"]["key"] == "ring_light"
    assert added["stale"] is True
    attrs, _ = H.attributes_for(conn)
    assert ("ring_light", "Ring Light", ["a ring-lit photo"]) in attrs[key]
    assert H.current_digest(conn) != state["digest"]

    renamed = ok(client.patch(f"{values}/ring_light", json={"name": "Circular Light"}))["value"]
    assert (renamed["key"], renamed["name"]) == ("ring_light", "Circular Light")
    H.save_label(conn, [1], {key: "ring_light", "note": "Keep this"})
    assert client.delete(f"{values}/ring_light").status_code == 422
    assert client.delete(path).status_code == 422
    assert client.delete(f"{endpoint}/person_presence").status_code == 422
    assert client.delete(f"{endpoint}/face/values/full").status_code == 422
    assert client.delete(f"{endpoint}/missing").status_code == 404

    merged = ok(client.post(f"{values}/ring_light/merge", json={"into": "studio_flash"}))["value"]
    assert merged["key"] == "studio_flash"
    assert "Circular Light" in merged["synonyms"]
    assert _label(conn, 1) == {key: "studio_flash", "note": "Keep this"}
    assert _assignment(conn, 1, key) == ("studio_flash", "user", None)
    assert PA.resolve_value(conn, key, "ring_light") == "studio_flash"
    assert "ring_light" not in PA.label_values(conn)[key]

    ok(client.delete(f"{values}/window_light"))
    assert PA.resolve_value(conn, key, "window_light") is None
    H.save_label(conn, [1], {}, status="pending")
    ok(client.delete(path))
    assert key not in PA.label_values(conn)


def test_shared_registry_between_libraries(hlib, tmp_path):
    settings, _, client = hlib
    endpoint = "/api/photo-attributes"
    added = ok(client.post(endpoint, json={"name": "Studio Lighting", "values": ["Soft Light"], "shared": True}))
    key = added["attribute"]["key"]
    path = f"{endpoint}/{key}/values"
    ok(client.post(path, json={"name": "Uncertain", "label_only": True}))
    ok(client.post(endpoint, json={"name": "Private Equipment", "values": ["Tripod"]}))
    assert [entry["key"] for entry in PA.read_registry(settings.app_dir)] == [key]

    other = Settings(data_dir=tmp_path / "other", app_dir=settings.app_dir)
    other.data_dir.mkdir()
    init_db(other.db_path)
    with closing(connect(other.db_path)) as conn:
        assert PA.import_shared(conn, other.app_dir) > 0
        assert PA.import_shared(conn, other.app_dir) == 0
        assert PA.label_values(conn)[key] == ["soft_light", "uncertain"]
        assert (key, "uncertain") in PA.label_only(conn)
        assert "x_private_equipment" not in PA.label_values(conn)

        ok(client.patch(f"{path}/soft_light", json={"name": "Diffuse Light", "synonyms": ["softbox"]}))
        assert PA.import_shared(conn, other.app_dir) > 0
        studio = next(attr for attr in PA.active(conn) if attr["key"] == key)
        value = next(v for v in studio["values"] if v["key"] == "soft_light")
        assert (value["name"], value["synonyms"]) == ("Diffuse Light", ["softbox"])
        assert PA.import_shared(conn, other.app_dir) == 0

    ok(client.patch(f"{endpoint}/{key}", json={"shared": False}))
    assert PA.read_registry(settings.app_dir) == []


def _filtered(conn, *values):
    where, args = _filters(ImageQueryV031(photo_attributes=list(values)))
    return {row[0] for row in conn.execute(
        f"SELECT c.id FROM files f JOIN contents c ON c.id=f.content_id WHERE {where}", args,
    )}


def test_photo_attribute_filters_and_metadata_search(hlib):
    _, conn, _ = hlib
    H.save_label(conn, [1], {"presentation": "flat_lay", "view_angle": "back"})
    H.save_label(conn, [2], {"presentation": "hanging", "view_angle": "back"})
    H.save_label(conn, [3], {"presentation": "flat_lay", "view_angle": "front"})
    H.save_label(conn, [4], {"presentation": "folded", "view_angle": "back"})

    assert _filtered(conn, "presentation:flat_lay", "presentation:hanging") == {1, 2, 3}
    assert _filtered(conn, "presentation:flat_lay", "presentation:hanging", "view_angle:back") == {1, 2}
    assert _filtered(conn, "presentation:flat_lay", "view_angle:back") == {1}

    assert PA.search_values(conn, "FLAT-LAY") == [("presentation", "flat_lay", "Flat lay")]
    assert PA.search_values(conn, "back view") == [("view_angle", "back", "Back")]
    assert PA.search_values(conn, "a lay") == []
    assert PA.search_values(conn, "backdrop") == []
    for query, expected in (("flat lay", {1, 3}), ("back view", {1, 2, 4}), ("a lay", set())):
        result = search.search(conn, query, ["metadata"], ImageQueryV031(), limit=10, offset=0)
        assert {item["content_id"] for item in result["items"]} == expected
        assert all(item["matched"] == ["metadata"] for item in result["items"])
