"""Universal routing and provenance regressions using synthetic evidence."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from imagevault import organization
from imagevault.ai import domains as D, hierarchy as H, service
from test_v040_hierarchy import hlib, lib, ok


def classify(det, **winners):
    definitions = {**H.ATTRIBUTES, **D.scoring_attributes()}
    probs = {}
    for key, values in definitions.items():
        keys = [v[0] for v in values]
        if key in winners:
            vec = np.full(len(keys), 0.005)
            vec[keys.index(winners[key])] = 1
        else:
            vec = np.ones(len(keys))
        probs[key] = vec / vec.sum()
    profile = {"selected": ["general"], "priorities": [], "rules": D.ALL_RULES, "legacy_fashion": False}
    return H.classify_one(det, probs, definitions, profile=profile)


def test_person_plus_clothing_does_not_make_a_personal_portrait_fashion():
    image = H.Detected(1, [(0.99, [0.1, 0.1, 0.9, 0.9])], faces=1, caption="a family photo")
    result = classify(image, broad_domain="personal", garment="yes", composition="lifestyle",
                      child_personal="family", dye="tie_dye")
    assert result["sub"] == "personal/family"
    assert "garment_products" in result["exclusions"]
    assert "dye" not in H.decision_for(result)


@pytest.mark.parametrize("geometry,faces,expected", [(True, 0, "art/templates"), (False, 0, None), (True, 1, None)])
def test_high_confidence_person_mask_requires_complementary_evidence(geometry, faces, expected):
    det = H.Detected(1, [(0.995, [0.1, 0.1, 0.9, 0.9])], faces=faces, mask=geometry)
    result = classify(det, broad_domain="art", visual_representation="template", child_art="templates",
                      garment="yes", composition="isolated_product")
    assert result["sub"] == expected
    assert result["detected"]["person_score"] == 0.995
    assert result["status"] == ("specific" if expected else "ambiguous")


def test_hand_dyed_cutout_preserves_garment_destination():
    result = classify(H.Detected(0), broad_domain="art", visual_representation="template", child_art="templates",
                      garment="yes", composition="isolated_product", dye="ice_dye")
    assert result["sub"] == "garment_products/hand_dyed"


def test_digital_and_origin_can_coexist():
    det = H.Detected(0, categories={"Screenshots": 0.70, "Downloaded images": 1}, ocr="File edit settings")
    result = classify(det, broad_domain="screens", child_screens="screenshot", garment="no")
    assert result["sub"] == "screens/screenshot"
    assert result["context_attributes"]["image_origin"] == "Downloaded"
    assert result["context_attributes"]["text_presence"] == "Text present"


def test_two_tone_mask_geometry_requires_unsaturated_foreground(tmp_path):
    points = [(24, 35), (42, 21), (50, 23), (62, 23), (70, 21), (88, 35), (79, 48),
              (71, 44), (71, 91), (41, 91), (41, 44), (33, 48)]
    image = Image.new("RGB", (112, 112))
    overlay = ImageDraw.Draw(image)
    path = tmp_path / "mask.png"
    overlay.polygon(points, fill="white")
    image.save(path)
    assert D.mask_geometry(path)
    overlay.polygon(points, fill="purple")
    image.save(path)
    assert not D.mask_geometry(path)


def test_profile_combination_and_calibration_provenance(hlib):
    _, conn, client = hlib
    taxonomy = ok(client.get("/api/hierarchy/taxonomy"))
    assert taxonomy["profile"]["selected"] == ["general"]
    assert taxonomy["thresholds"]["root_min"] == H.UNIVERSAL_ROOT_MIN
    prefs = ok(client.put("/api/hierarchy/profiles", json={"selected": ["personal", "creative", "custom"],
        "priorities": ["technology"], "groups": ["products"], "rules": ["digital_context"]}))
    assert prefs["selected"] == ["personal", "creative", "custom"]
    assert set(D.groups_for(prefs)) == {"digital", "graphics", "personal", "products"}
    assert client.put("/api/hierarchy/profiles", json={"selected": ["general"], "rules": []}).status_code == 422
    H.evaluate(conn)
    H.seed_calibration(conn, challenge=[1, 2], random_size=4)
    heldout = conn.execute("SELECT content_id FROM calibration_items WHERE split='holdout' LIMIT 1").fetchone()[0]
    data = {"label": {"broad_domain": "personal", "activity": "Everyday activity", "node": "personal/casual"},
            "provenance": "ai_assisted"}
    blind = ok(client.get("/api/calibration/items?split=holdout"))["items"]
    assert all(item["prediction"] is None and not item["destination"]["rel_dir"] for item in blind)
    assert client.put(f"/api/calibration/items/{heldout}", json=data).status_code == 422
    ok(client.put("/api/calibration/items/1", json=data))
    item = next(i for i in ok(client.get("/api/calibration/items"))["items"] if i["content_id"] == 1)
    assert item["provenance"] == "ai_assisted" and item["label"]["activity"] == "Everyday activity"
    assert H.metrics(conn)["samples"]["challenge"]["ai_assisted"] == 1
    refs, _ = H.load_references(conn, service.embedding_key(conn), H.evaluation_attributes(conn, prefs)[0])
    assert refs.count == 0


def test_trial_preserves_learning_and_held_out_membership(hlib):
    _, conn, client = hlib
    ids = list(range(100, 115))
    conn.executemany("INSERT INTO contents(id,blake3,size,created_at) VALUES (?,?,50,'2026-01-01')",
                     [(cid, f"digest-{cid}") for cid in ids])
    conn.executemany("""INSERT INTO calibration_items(content_id,sample,split,position,updated_at)
                        VALUES (?,'challenge',?,?,'2026-01-01')""",
                     [(cid, "calibration" if cid < 113 else "holdout", cid) for cid in ids])
    before = [tuple(row) for row in conn.execute("SELECT * FROM calibration_items ORDER BY content_id")]
    with pytest.raises(ValueError, match="pending learning"):
        H.prepare_supervised_trial(conn, ids[-12:])
    assert H.prepare_supervised_trial(conn, ids[:12]) == 12
    result = ok(client.get("/api/calibration/items?sample=trial"))
    assert result["total"] == 12
    assert result["progress"] == {"pending": 12}
    assert [item["content_id"] for item in result["items"]] == ids[:12]
    assert [tuple(row) for row in conn.execute("SELECT * FROM calibration_items ORDER BY content_id")] == before
    assert ok(client.get("/api/hierarchy/taxonomy"))["trial_size"] == 12


def test_fashion_reference_labels_do_not_adjust_personal_examples():
    refs = H.References(
        {"composition": (np.array([1, 2]), np.eye(2), np.array([0, 1]))},
        {1: "fashion", 2: "fashion"},
    )
    raw = {"composition": np.zeros((2, 2))}
    emb = np.array([[1.0, 0.0], [1.0, 0.0]])
    adjusted = H.knn_adjust(raw, emb, [3, 4], refs, ["personal", "fashion"])
    assert np.array_equal(adjusted["composition"][0], raw["composition"][0])
    assert adjusted["composition"][1, 0] > adjusted["composition"][1, 1]


def test_preview_counts_compatible_parent_and_child_as_one_assignment(hlib):
    _, conn, _ = hlib
    nodes = H.ensure_taxonomy(conn)
    H.save_label(conn, [1], {"broad_domain": "personal", "node": "personal/casual"})
    item = organization.resolve(conn, [1], basis="hierarchy")[1]
    assert (item["primary_id"], item["sub_id"], item["conflict"]) == (nodes["personal"], nodes["personal/casual"], False)
    conn.execute("""INSERT INTO content_categories(content_id,category_id,source,state,updated_at)
                    VALUES (1,?,'user','confirmed','2026-01-01')""", (nodes["travel"],))
    assert organization.resolve(conn, [1], basis="hierarchy")[1]["conflict"]
