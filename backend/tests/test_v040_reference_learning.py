"""Controlled broad-domain reference learning, positive-only suggestions and learning diagnostics (v0.4.0)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from imagevault.ai import calibration_review as CR, hierarchy as H
from test_v040_hierarchy import hlib, lib, ok  # noqa: F401 (shared pytest fixtures)
from test_v040_photo_attributes import _evaluate


def _unit(*rows):
    m = np.asarray(rows, np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def _refs(ids, emb, values, groups=None):
    return H.References(by_attr={}, broad=(np.asarray(ids), emb, np.asarray(values)), groups=groups)


@pytest.fixture
def cfg(monkeypatch):
    for k, v in dict(BROAD_LEARNING=True, BROAD_MIN_SIM=0.75, BROAD_MARGIN=0.05, BROAD_SUPPORT=2, BROAD_SCALE=20.0,
                     BROAD_SEMANTIC_FLOOR=0.0, BROAD_TYPICAL_SINGLE=True).items():
        monkeypatch.setattr(H, k, v)


def _logits(n):
    return {"broad_domain": np.zeros((n, len(H.A_BROAD_KEYS)), np.float32)}


def test_broad_stage_needs_close_clear_and_sufficient_evidence(cfg):
    # examples: two of domain 0 (one corrective = atypical), one typical example of domain 1
    remb = _unit([1, 0, 0, 0], [0.98, 0.2, 0, 0], [0, 0, 1, 0])
    refs = _refs([10, 11, 12], remb, [0, 0, 1])
    q = _unit([0.99, 0.1, 0, 0],      # near both domain-0 examples: support 2 -> adjusted
              [0, 0.3, 0.95, 0],      # near the single typical domain-1 example -> adjusted
              [0, 0, 0, 1],           # far from every example -> abstain
              [0.7, 0, 0.7, 0])       # equally near two domains -> conflict, abstain
    typical = np.array([False, False, True])
    out, info = H.broad_reference_adjust(_logits(4), q, [1, 2, 3, 4], refs, independent=set(), typical=typical)
    assert set(info) == {0, 1}
    assert sorted(info[0]["examples"]) == [10, 11] and out["broad_domain"][0, 0] > 0
    assert info[1]["examples"] == [12] and out["broad_domain"][1, 1] > 0
    assert not out["broad_domain"][2:].any()
    # a single *corrective* example is not enough
    refs1 = _refs([10, 12], _unit([1, 0, 0, 0], [0, 0, 1, 0]), [0, 1])
    _, info = H.broad_reference_adjust(_logits(1), _unit([1, 0.05, 0, 0]), [1], refs1, typical=np.array([False, True]))
    assert info == {}


def test_broad_stage_excludes_the_target_and_its_duplicate_group(cfg):
    remb = _unit([1, 0, 0, 0], [0.99, 0.1, 0, 0], [0, 0, 1, 0])
    refs = _refs([10, 11, 12], remb, [0, 0, 1], groups={10: {7}, 11: {7}})
    q = _unit([1, 0.05, 0, 0])
    _, info = H.broad_reference_adjust(_logits(1), q, [10], refs, independent={10}, typical=np.array([True, True, True]))
    assert info == {}                    # itself excluded, its duplicate 11 excluded -> no evidence
    _, info = H.broad_reference_adjust(_logits(1), q, [99], refs, independent=set(), typical=np.array([True] * 3))
    assert sorted(info[0]["examples"]) == [10, 11]


def test_broad_stage_never_runs_for_the_legacy_fashion_profile(hlib):
    _, conn, _ = hlib
    profile = H.D.load_profile(conn)
    if profile["legacy_fashion"]:
        assert "learning" not in json.dumps(H.current_digest(conn))
    state = _evaluate(conn)
    assert (state["learning_config"] is None) == profile["legacy_fashion"]


def test_learning_diagnostics_and_history(hlib):
    _, conn, client = hlib
    _evaluate(conn)
    H.save_label(conn, [1], {"node": "garment_products", "garment": "yes"})
    H.save_label(conn, [2], {"node": "review", "field_states": {"dye": "unknown"}})
    H.save_label(conn, [3], {"node": "products"}, provenance="ai_assisted")
    _evaluate(conn)
    d = ok(client.get("/api/calibration/learning-diagnostics"))
    refs = d["references"]
    assert refs["human_verified"] == 2 and refs["ai_assisted"] == 1
    assert any(e["content_id"] == 3 and e["reason"].startswith("AI-assisted") for e in refs["excluded"])
    assert d["field_states"]["dye"] == {"unknown": 1}
    assert d["learning_set"]["items"] == 2 and len(d["history"]) == 2
    assert d["evaluation"]["stale"] is False and d["frozen"] is None
    for o in d["manual_overrides"]:
        assert o["automatic"] != o["effective"] and o["decision"]["node"] in ("garment_products", "review", "products")
        assert o["provenance"] == ("ai_assisted" if o["content_id"] == 3 else "human")
    frozen = ok(client.post("/api/calibration/learning-freeze"))
    assert frozen["config"] == H.learning_config()
    assert ok(client.get("/api/calibration/learning-diagnostics"))["frozen_matches"] is True
    H.save_label(conn, [4], {"node": "products"})               # labels changed: freeze no longer matches
    assert ok(client.get("/api/calibration/learning-diagnostics"))["frozen_matches"] is False
    assert client.post("/api/calibration/learning-freeze").status_code == 409   # stale evaluation


def test_correction_suggestions_are_review_only(hlib):
    _, conn, client = hlib
    _evaluate(conn)
    before = {r[0]: r[1] for r in conn.execute("SELECT content_id, result_json FROM hierarchy_results")}
    H.save_label(conn, [1], {"node": "art/templates"})
    out = ok(client.get("/api/calibration/correction-suggestions", params={"min_sim": 0.8}))
    assert out["experimental"] is True and out["min_sim"] == 0.8
    for it in out["items"]:
        assert it["content_id"] != 1 and it["suggested"] == "art/templates" and it["current"] != "art/templates"
    # nothing changed by listing
    assert {r[0]: r[1] for r in conn.execute("SELECT content_id, result_json FROM hierarchy_results")} == before
    target = next((it["content_id"] for it in out["items"]), 5)
    ok(client.post(f"/api/calibration/correction-suggestions/{target}", json={"action": "dismiss"}))
    again = ok(client.get("/api/calibration/correction-suggestions", params={"min_sim": 0.8}))
    assert target not in {it["content_id"] for it in again["items"]}
    other = 6
    r = ok(client.post(f"/api/calibration/correction-suggestions/{other}", json={"action": "approve", "node": "art"}))
    assert r["provenance"] == "ai_assisted"
    label = json.loads(conn.execute("SELECT label_json FROM calibration_items WHERE content_id=?", (other,)).fetchone()[0])
    assert label["_provenance"] == "ai_assisted" and label["node"] == "art"
    assert client.post(f"/api/calibration/correction-suggestions/{other}",
                       json={"action": "approve", "node": "art"}).status_code == 422      # already labelled
    assert client.post("/api/calibration/correction-suggestions/7", json={"action": "approve", "node": "x"}).status_code == 422
