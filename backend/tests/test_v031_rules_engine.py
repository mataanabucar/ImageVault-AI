"""v0.3.1 structured category rules (C1): the pure evaluator in ai/rules.py, on synthetic embeddings.

Axes: 0 garment ("an ice dyed shirt"), 1 "laid flat", 2 "a model posing", 3/4 reference directions,
5 "shirt" background concept, 6 person/body, 7 landscape. The background also has a generic "clothing"
concept (between 0 and 5), as the real vocabulary does, so an image always has a fitting generic description."""
import numpy as np
import pytest

from imagevault.ai import rules as R

D = 8
E = np.eye(D, dtype=np.float32)
VECTORS = {"an ice dyed shirt": E[0], "clothing laid flat": E[1], "a model posing": E[2],
           "product photo": E[0], "a plain shirt": E[5]}


def unit(*parts):
    v = sum(w * E[i] for i, w in parts)
    return (v / np.linalg.norm(v)).astype(np.float32)


SPACE = R.Space(concepts=np.stack([E[5], E[6], E[7], unit((0, 1.0), (5, 1.0))]), body=E[[6]], scale=10.0, bias=0.0)


def category(threshold=0.42, **rules):
    doc = R.normalize_rules({"require": [["an ice dyed shirt"]], **rules})
    return R.compile_category(1, "Ice dyes", threshold, doc, VECTORS)


def detections(count, boxes=(), version=2):
    return R.Detections(count, version, [("person", s, list(b)) for s, b in boxes])


def one(cat, emb, item=None):
    return R.evaluate(cat, np.asarray([emb]), SPACE, [item or R.Item()])[0]


def image_with_score(cat, lo, hi):
    """A garment image that drifts towards a plain shirt until its score lands in [lo, hi)."""
    for w in np.linspace(0, 2, 2001):
        emb = unit((0, 1.0), (5, float(w)))
        if lo <= one(cat, emb).score < hi:
            return emb
    raise AssertionError("no image in range")


def test_strong_garment_without_people_is_strong():
    e = one(category(people={"max": 0}), E[0], R.Item(detections(0)))
    assert e.decision == "strong" and e.hard_reasons == [] and e.score > 0.9


def test_detected_person_rejects_even_with_very_high_garment_similarity():
    item = R.Item(detections(1, [(0.97, (0.2, 0.1, 0.8, 0.95))]))
    e = one(category(people={"max": 0}), E[0], item)
    assert e.decision == "rejected"
    assert [r["rule"] for r in e.hard_reasons] == ["people.max"]


@pytest.mark.parametrize("box", [
    (0.45, (0.3, 0.3, 0.7, 0.9)),       # low-score person box
    (0.35, (0.0, 0.6, 0.15, 1.0)),      # small, cropped at the edge (an arm / a leg)
])
def test_low_score_or_cropped_person_is_review_never_a_match(box):
    e = one(category(people={"max": 0}), E[0], R.Item(detections(0, [box])))
    assert e.decision == "review"
    assert any(s.get("rule") == "people.ambiguous" for s in e.signals)


def test_semantic_body_evidence_close_to_garment_evidence_is_review():
    model_wearing = unit((0, 1.0), (6, 0.98))           # a model wearing the shirt; detector saw nobody
    e = one(category(people={"max": 0}), model_wearing, R.Item(detections(0)))
    assert e.decision == "review"
    flat = unit((0, 1.0), (6, 0.2))                      # body evidence far below the garment evidence
    assert one(category(people={"max": 0}), flat, R.Item(detections(0))).decision in ("strong", "possible")


@pytest.mark.parametrize("item,rules", [
    (R.Item(None), {"people": {"max": 0}}),                                      # never analyzed
    (R.Item(R.Detections(None, None, [])), {"people": {"max": 0}}),               # detector did not run
    (R.Item(detections(0, version=None)), {"objects": {"exclude": ["dog"]}}),     # old person-only detector
])
def test_unknown_detector_result_is_review_not_absence(item, rules):
    e = one(category(**rules), E[0], item)
    assert e.decision == "review"
    assert any(s.get("rule") == "unknown" for s in e.signals)


def test_object_constraints_with_new_detector():
    cat = category(objects={"exclude": ["dog"]})
    dog = R.Item(R.Detections(0, 2, [("dog", 0.9, [0, 0, 1, 1])]))
    maybe = R.Item(R.Detections(0, 2, [("dog", 0.4, [0, 0, 1, 1])]))
    assert one(cat, E[0], dog).decision == "rejected"
    assert one(cat, E[0], maybe).decision == "review"
    assert one(cat, E[0], R.Item(R.Detections(0, 2, []))).decision == "strong"


def test_and_groups_one_strong_group_cannot_carry_a_failed_group():
    cat = R.compile_category(1, "Ice dyes flat", 0.42, R.normalize_rules({
        "require": [["an ice dyed shirt"], ["clothing laid flat"]], "prefer": ["product photo"],
        "context": {"mode": "boost", "include": ["ice dye"]}}), VECTORS)
    R.set_references(cat, np.asarray([E[0]]), None)
    garment_only = one(cat, E[0], R.Item(path_words={"ice", "dye"}))
    assert garment_only.decision == "rejected"
    assert any(s["kind"] == "group_failed" for s in garment_only.signals)
    both = one(cat, unit((0, 1.0), (1, 1.0)))
    assert both.decision in ("strong", "possible")


def test_hard_exclude_beats_prefer_context_and_learned_boosts():
    cat = R.compile_category(1, "Ice dyes", 0.42, R.normalize_rules({
        "require": [["an ice dyed shirt"]], "exclude": ["a model posing"], "prefer": ["product photo"],
        "context": {"mode": "boost", "include": ["ice dye"]}}), VECTORS)
    posing = unit((0, 1.0), (2, 1.0))
    R.set_references(cat, np.asarray([posing]), None)    # even a confirmed example that looks like this
    e = one(cat, posing, R.Item(path_words={"ice", "dye"}))
    assert e.decision == "rejected" and [r["rule"] for r in e.hard_reasons] == ["exclude"]
    near = unit((0, 1.0), (2, 0.995))                      # near-tie: review, not a match
    assert one(cat, near).decision == "review"


def test_positive_and_negative_reference_examples_move_scores():
    cat = category()
    like_positive, like_negative = unit((0, 1.0), (3, 1.0)), unit((0, 1.0), (4, 1.0))
    plain = R.evaluate(cat, np.stack([like_positive, like_negative]), SPACE, [R.Item(), R.Item()])
    assert plain[0].score == pytest.approx(plain[1].score)
    R.set_references(cat, np.asarray([E[3], unit((3, 1.0), (0, 0.2))]), np.asarray([E[4]]))
    taught = R.evaluate(cat, np.stack([like_positive, like_negative]), SPACE, [R.Item(), R.Item()])
    delta = [next(s["delta"] for s in t.signals if s["kind"] == "examples") for t in taught]
    assert delta[0] > 0 > delta[1]
    assert taught[0].score > taught[1].score and taught[1].score < plain[1].score


def test_avoid_is_soft_and_failed_group_is_rejected():
    cat = category(avoid=["a plain shirt"])
    plain_shirt = unit((5, 1.0), (0, 0.4))                # mostly "a plain shirt", garment prompt loses
    e = one(cat, plain_shirt)
    assert e.decision == "rejected"
    dyed = one(cat, E[0])
    assert dyed.decision == "strong" and any(s["kind"] == "negative" for s in dyed.signals)


def test_threshold_units_map_existing_thresholds_and_sensitivity_is_per_category():
    assert R.to_units(0.30 + 0.5 * 0.42) == pytest.approx(0.42)
    balanced, strict = category(threshold=0.42), category(threshold=0.42, sensitivity="strict")
    emb = image_with_score(balanced, 0.43, 0.46)          # just above this category's threshold
    assert one(balanced, emb).decision == "possible"
    assert one(strict, emb).decision == "review"           # stricter for this category only
    assert one(strict, emb).score == pytest.approx(one(balanced, emb).score)


def test_caption_verification_confirms_or_denies_but_never_overrides_hard_rules():
    cat = category(threshold=0.42, people={"max": 0}, verification="advanced")
    band = image_with_score(cat, 0.38, 0.40)                # review band below the threshold
    det = detections(0)
    assert one(cat, band, R.Item(det)).decision == "review"
    confirmed = one(cat, band, R.Item(det, caption="an ice dyed shirt with a crystal pattern"))
    assert confirmed.decision == "possible"
    denied = one(cat, band, R.Item(det, caption="a woman wearing a dyed shirt"))
    assert denied.decision == "rejected" and denied.hard_reasons[0]["rule"] == "caption.people"
    person = R.Item(detections(1, [(0.9, (0.2, 0.2, 0.8, 0.9))]), caption="an ice dyed shirt")
    assert one(cat, E[0], person).decision == "rejected"   # caption cannot undo the detector


def test_rules_validation_digest_and_synthesis():
    with pytest.raises(ValueError):
        R.normalize_rules({"people": {"max": -1}})
    with pytest.raises(ValueError):
        R.normalize_rules({"bogus": 1})
    synthesized = R.effective_rules("custom", ["a", "b"], ["c"], None)
    assert synthesized["require"] == [["a", "b"]] and synthesized["avoid"] == ["c"]
    assert R.effective_rules("builtin", ["a"], [], None) is None          # measured legacy scoring
    d1 = R.rules_digest("custom", ["a"], [], None, 0.4)
    assert d1 == R.rules_digest("custom", ["a"], [], None, 0.4)
    assert d1 != R.rules_digest("custom", ["a"], [], None, 0.41)
    assert d1 != R.rules_digest("custom", ["a"], [], {"require": [["a"]], "people": {"max": 0}}, 0.4)
