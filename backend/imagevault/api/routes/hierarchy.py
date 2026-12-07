"""Hierarchical classification + calibration workflow (v0.4.0 classification refinement). Lead-owned.

Reads cached evidence only; writes hierarchy results, calibration labels and the manual taxonomy decisions those
labels imply. Never touches files, archives or plans (archive previews are requested separately)."""
from __future__ import annotations

import json
import sqlite3
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from ... import organization as org
from ...ai import domains as D
from ...ai import garments as G
from ...ai import hierarchy as H
from ...ai import photo_attributes as PA
from ...db.database import transaction, utcnow
from ..deps import get_conn, settings_dep

router = APIRouter()


class LabelIn(BaseModel):
    label: dict = Field(default_factory=dict)
    status: Literal["confirmed", "skipped", "pending"] = "confirmed"
    merge: bool = False
    provenance: Literal["human", "ai_assisted"] = "human"


class BulkLabelIn(LabelIn):
    content_ids: list[int] = Field(..., min_length=1, max_length=5000)


class SeedIn(BaseModel):
    random_size: int = Field(60, ge=0, le=1000)
    challenge: Optional[list[int]] = None


class ProfilesIn(BaseModel):
    selected: list[str] = Field(min_length=1, max_length=6)
    priorities: list[str] = Field(default_factory=list, max_length=17)
    groups: list[str] = Field(default_factory=list, max_length=5)
    rules: list[str] = Field(default_factory=lambda: list(D.ALL_RULES), max_length=4)


class BasisIn(BaseModel):
    basis: Literal["categories", "hierarchy"]


def _archive(conn, archive_id: Optional[int], basis: Optional[str] = None):
    if archive_id is None:
        return None if basis is None else {"organization": {"layout": "organized", "basis": basis}, "id": None,
                                           "scope_json": "{}"}
    row = conn.execute("SELECT * FROM managed_archives WHERE id=?", (archive_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "archive not found")
    data = dict(row)
    if basis is not None:
        organization = json.loads(data.get("organization_json") or "{}")
        organization["basis"] = basis
        data["organization_json"] = json.dumps(organization)
    return data


@router.get("/hierarchy/taxonomy")
def taxonomy(conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.service import _cache_get
    ids = H.node_ids(conn)
    profile = D.load_profile(conn)
    return {"nodes": [{"key": n.key, "name": n.name, "parent": n.parent, "folder": n.folder,
                       "category_id": ids.get(n.key)} for n in H.TAXONOMY],
            "attribute_groups": D.GROUPS, "domain_groups": D.GROUP_BY_DOMAIN,
            "profile": profile, "profile_groups": D.groups_for(profile),
            "profiles": [{"key": key, "label": value[0]} for key, value in D.PROFILES.items()],
            "profile_rules": D.ALL_RULES,
            "trial_size": len(_cache_get(conn, "calibration_supervised_trial") or []),
            "labels": {"broad_domain": [{"value": key, "label": label}
                                         for key, label in {**D.DOMAIN_NAMES, "review": "Needs Review"}.items()],
                       **{key: [{"value": value, "label": value} for value in values]
                          for key, values in D.LABELS.items()},
                       **{a: [{"value": v, "label": H.VALUE_LABELS.get(a, {}).get(v, v)} for v in vals]
                          for a, vals in H.LABEL_VALUES.items()},
                       "garment_type": [{"value": t["key"], "label": t["name"], "parent": t["parent_key"],
                                         "depth": t["depth"]} for t in G.listing(conn) if t["enabled"]],
                       **{a["key"]: [{"value": v["key"], "label": v["name"]} for v in a["values"]]
                          for a in PA.active(conn)}},
            "thresholds": {"sub_min": H.SUB_MIN,
                           "root_min": H.ROOT_MIN if profile["legacy_fashion"] else H.UNIVERSAL_ROOT_MIN,
                           "root_margin": H.ROOT_MARGIN if profile["legacy_fashion"] else H.UNIVERSAL_ROOT_MARGIN},
            "basis": org.library_basis(conn)}


@router.put("/hierarchy/profiles")
def put_profiles(body: ProfilesIn, conn: sqlite3.Connection = Depends(get_conn)):
    try:
        return D.save_profile(conn, **body.model_dump())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/hierarchy/state")
def hierarchy_state(conn: sqlite3.Connection = Depends(get_conn)):
    st = H.state(conn)
    return {"state": st, "basis": org.library_basis(conn), "coverage": H.metrics(conn)["coverage"],
            "stale": bool(st) and st.get("digest") != H.current_digest(conn)}


@router.post("/hierarchy/evaluate")
def evaluate(conn: sqlite3.Connection = Depends(get_conn)):
    """Job 'hierarchy_evaluate': re-evaluates every image from cached evidence (no rescan)."""
    from ...jobs.runner import get_runner
    runner = get_runner()
    return runner.get_job(runner.submit("hierarchy_evaluate", {}))


@router.put("/hierarchy/basis")
def put_basis(body: BasisIn, conn: sqlite3.Connection = Depends(get_conn)):
    """Library default organization basis (archives may override it with organization.basis)."""
    with transaction(conn):
        conn.execute("INSERT INTO settings(key,value_json) VALUES ('organization_basis',?) "
                     "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json", (json.dumps(body.basis),))
    return {"basis": body.basis}


@router.get("/hierarchy/preview")
def preview(archive_id: Optional[int] = None, limit: int = Query(200, ge=1, le=5000),
            conn: sqlite3.Connection = Depends(get_conn)):
    """Archive destination counts under both bases (nothing is planned or copied)."""
    return {"hierarchy": org.preview(conn, _archive(conn, archive_id, "hierarchy"), limit=limit),
            "categories": org.preview(conn, _archive(conn, archive_id, "categories"), limit=limit),
            "generated_at": utcnow()}


@router.get("/hierarchy/content/{content_id}")
def content(content_id: int, archive_id: Optional[int] = None, conn: sqlite3.Connection = Depends(get_conn)):
    row = conn.execute("SELECT result_json FROM hierarchy_results WHERE content_id=?", (content_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "not evaluated")
    result = json.loads(row[0])
    dest = {b: org.resolve(conn, [content_id], _archive(conn, archive_id, b)).get(content_id, {})
            for b in ("hierarchy", "categories")}
    return {"content_id": content_id, "prediction": result,
            "decided": H.decision_for(result),
            "destinations": {b: {"rel_dir": d.get("rel_dir"), "reason": d.get("reason")} for b, d in dest.items()}}


@router.get("/hierarchy/queue")
def queue(status: Literal["ambiguous", "broad", "specific"], node: Optional[str] = None,
          limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
          conn: sqlite3.Connection = Depends(get_conn)):
    return H.review_queue(conn, status, limit, offset, node)


# ----------------------------------------------------------------------------- calibration
@router.post("/calibration/seed")
def seed(body: SeedIn, conn: sqlite3.Connection = Depends(get_conn)):
    return H.seed_calibration(conn, body.challenge, body.random_size)


@router.get("/calibration/items")
def items(sample: Optional[str] = None, split: Optional[str] = None, status: Optional[str] = None,
          archive_id: Optional[int] = None, limit: int = Query(200, ge=1, le=1000), offset: int = Query(0, ge=0),
          conn: sqlite3.Connection = Depends(get_conn)):
    return H.calibration_items(conn, sample=sample, split=split, status=status,
                               archive=_archive(conn, archive_id, "hierarchy"), limit=limit, offset=offset)


@router.put("/calibration/items/{content_id}")
def label(content_id: int, body: LabelIn, conn: sqlite3.Connection = Depends(get_conn)):
    try:
        H.save_label(conn, [content_id], body.label, status=body.status, merge=body.merge, provenance=body.provenance)
    except KeyError:
        raise HTTPException(404, "content not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"content_id": content_id, "status": body.status}


@router.post("/calibration/bulk")
def bulk(body: BulkLabelIn, conn: sqlite3.Connection = Depends(get_conn)):
    try:
        n = H.save_label(conn, body.content_ids, body.label, status=body.status, merge=body.merge, provenance=body.provenance)
    except KeyError as exc:
        raise HTTPException(404, f"content {exc.args[0]} not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"updated": n}


@router.get("/calibration/metrics")
def calibration_metrics(conn: sqlite3.Connection = Depends(get_conn)):
    return H.metrics(conn)


class LearningIn(BaseModel):
    content_ids: list[int] = Field(..., min_length=1, max_length=500)


class FreshIn(BaseModel):
    size: int = Field(30, ge=1, le=500)
    seed: Optional[int] = None


@router.get("/calibration/errors")
def calibration_errors(split: Optional[Literal["calibration", "holdout"]] = None, sample: Optional[str] = None,
                       attribute: Optional[str] = None, node: Optional[str] = None, cause: Optional[str] = None,
                       conn: sqlite3.Connection = Depends(get_conn)):
    """Confirmed items the current evaluation gets wrong, with suggested causes and similar learning examples."""
    from ...ai import calibration_review as CR
    try:
        out = CR.review(conn, split=split, sample=sample, attribute=attribute, node=node)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    if cause:
        for it in out["items"]:
            it["errors"] = [e for e in it["errors"] if e["cause"] == cause]
        out["items"] = [it for it in out["items"] if it["errors"]]
    return out


@router.get("/calibration/suggestions")
def calibration_suggestions(attribute: Optional[str] = None, node: Optional[str] = None,
                            include_holdout: bool = False, limit: int = Query(40, ge=1, le=200),
                            conn: sqlite3.Connection = Depends(get_conn)):
    """Unlabelled images most similar to current errors (learning-example candidates; never held-out items)."""
    from ...ai import calibration_review as CR
    try:
        return CR.suggestions(conn, attribute=attribute, node=node, include_holdout=include_holdout, limit=limit)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/calibration/learning")
def calibration_learning(body: LearningIn, conn: sqlite3.Connection = Depends(get_conn)):
    """Add images as pending learning examples (calibration split). Held-out items are never moved."""
    from ...ai import calibration_review as CR
    return CR.add_learning(conn, body.content_ids)


@router.post("/calibration/fresh-holdout")
def calibration_fresh_holdout(body: FreshIn, conn: sqlite3.Connection = Depends(get_conn)):
    """A new independent held-out sample from images never in the calibration set."""
    from ...ai import calibration_review as CR
    return CR.seed_fresh_holdout(conn, body.size, body.seed)



class SuggestionDecisionIn(BaseModel):
    action: Literal["approve", "dismiss"]
    node: Optional[str] = None


@router.get("/calibration/learning-diagnostics")
def learning_diagnostics(conn: sqlite3.Connection = Depends(get_conn)):
    """Reference participation, broad-stage effects, manual overrides and learning-set agreement history."""
    from ...ai import calibration_review as CR
    return CR.learning_diagnostics(conn)


@router.get("/calibration/correction-suggestions")
def correction_suggestions(min_sim: float = Query(0.90, ge=0.80, le=0.99), limit: int = Query(100, ge=1, le=500),
                           conn: sqlite3.Connection = Depends(get_conn)):
    """Positive-only matching (experimental): unlabelled images very close to a verified example but organized
    differently. Review aid only - nothing changes until a suggestion is approved."""
    from ...ai import calibration_review as CR
    try:
        return CR.correction_suggestions(conn, min_sim=min_sim, limit=limit)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/calibration/correction-suggestions/{content_id}")
def decide_correction(content_id: int, body: SuggestionDecisionIn, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai import calibration_review as CR
    if body.node is not None and body.node != "review" and body.node not in H.NODES:
        raise HTTPException(422, "unknown destination")
    try:
        return CR.decide_suggestion(conn, content_id, body.action, body.node)
    except KeyError:
        raise HTTPException(404, "content not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/calibration/learning-freeze")
def learning_freeze(conn: sqlite3.Connection = Depends(get_conn)):
    """Record the learning configuration + learning-label digest used for the independent evaluation."""
    from ...ai import calibration_review as CR
    try:
        return CR.freeze_learning(conn)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc


# ----------------------------------------------------------------------------- garment taxonomy
class GarmentIn(BaseModel):
    name: str
    parent_key: Optional[str] = None
    synonyms: list[str] = Field(default_factory=list)
    prompts: list[str] = Field(default_factory=list)
    shared: bool = False
    reevaluate: bool = False          # also queue a hierarchy re-evaluation (cached evidence, no rescan)


class GarmentPatch(BaseModel):
    name: Optional[str] = None
    parent_key: Optional[str] = None
    clear_parent: bool = False
    synonyms: Optional[list[str]] = None
    prompts: Optional[list[str]] = None
    enabled: Optional[bool] = None
    shared: Optional[bool] = None
    reevaluate: bool = False


class MergeIn(BaseModel):
    into: str
    reevaluate: bool = False


def _garment_errors(fn):
    try:
        return fn()
    except KeyError as exc:
        raise HTTPException(404, f"garment type {exc.args[0]!r} not found") from None
    except G.GarmentError as exc:
        raise HTTPException(422, str(exc)) from exc


def _queue_evaluation(conn) -> Optional[int]:
    """Queue one hierarchy re-evaluation unless one is already waiting (a running one may predate the change)."""
    row = conn.execute("SELECT id FROM jobs WHERE kind='hierarchy_evaluate' AND state='queued' ORDER BY id DESC").fetchone()
    if row is not None:
        return row[0]
    from ...jobs.runner import get_runner
    return get_runner().submit("hierarchy_evaluate", {})


def _after_change(conn, settings, reevaluate: bool) -> dict:
    G.publish(conn, settings.app_dir)
    out = {"types": G.listing(conn), "stale": H.state(conn) is not None and H.state(conn).get("digest") != H.current_digest(conn)}
    if reevaluate and out["stale"]:
        out["job_id"] = _queue_evaluation(conn)
    return out


@router.get("/garment-types")
def garment_types(conn: sqlite3.Connection = Depends(get_conn), settings=Depends(settings_dep)):
    """Tree-ordered garment types of this library (shared types from other libraries are imported first)."""
    imported = G.import_shared(conn, settings.app_dir)
    st = H.state(conn)
    return {"types": G.listing(conn), "imported": imported,
            "stale": st is not None and st.get("digest") != H.current_digest(conn),
            "registry": [d["key"] for d in G.read_registry(settings.app_dir)]}


@router.post("/garment-types")
def create_garment_type(body: GarmentIn, conn: sqlite3.Connection = Depends(get_conn), settings=Depends(settings_dep)):
    t = _garment_errors(lambda: G.create(conn, body.name, parent_key=body.parent_key, synonyms=body.synonyms,
                                         prompts=body.prompts, shared=body.shared))
    return {"type": t, **_after_change(conn, settings, body.reevaluate)}


@router.patch("/garment-types/{key}")
def patch_garment_type(key: str, body: GarmentPatch, conn: sqlite3.Connection = Depends(get_conn),
                       settings=Depends(settings_dep)):
    parent = None if body.clear_parent else (body.parent_key if body.parent_key is not None else ...)
    t = _garment_errors(lambda: G.update(conn, key, name=body.name, parent_key=parent, synonyms=body.synonyms,
                                         prompts=body.prompts, enabled=body.enabled, shared=body.shared))
    return {"type": t, **_after_change(conn, settings, body.reevaluate)}


@router.post("/garment-types/{key}/merge")
def merge_garment_type(key: str, body: MergeIn, conn: sqlite3.Connection = Depends(get_conn),
                       settings=Depends(settings_dep)):
    t = _garment_errors(lambda: G.merge(conn, key, body.into))
    return {"type": t, **_after_change(conn, settings, body.reevaluate)}


@router.delete("/garment-types/{key}")
def delete_garment_type(key: str, reevaluate: bool = False, conn: sqlite3.Connection = Depends(get_conn),
                        settings=Depends(settings_dep)):
    _garment_errors(lambda: G.delete(conn, key))
    return {"deleted": key, **_after_change(conn, settings, reevaluate)}


# ----------------------------------------------------------------------------- photography attributes
class ValueIn(BaseModel):
    name: str
    synonyms: list[str] = Field(default_factory=list)
    prompts: list[str] = Field(default_factory=list)
    label_only: bool = False
    reevaluate: bool = False


class ValuePatch(BaseModel):
    name: Optional[str] = None
    synonyms: Optional[list[str]] = None
    prompts: Optional[list[str]] = None
    enabled: Optional[bool] = None
    label_only: Optional[bool] = None
    reevaluate: bool = False


class AttributeIn(BaseModel):
    name: str
    description: Optional[str] = None
    optional: bool = True
    template: Optional[str] = None
    values: list[str] = Field(default_factory=list, max_length=40)
    shared: bool = False
    reevaluate: bool = False


class AttributePatch(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    optional: Optional[bool] = None
    enabled: Optional[bool] = None
    shared: Optional[bool] = None
    template: Optional[str] = None
    reevaluate: bool = False


def _attr_errors(fn):
    try:
        return fn()
    except KeyError as exc:
        raise HTTPException(404, f"attribute or value {exc.args[0]!r} not found") from None
    except PA.AttributeError_ as exc:
        raise HTTPException(422, str(exc)) from exc


def _after_attr_change(conn, settings, reevaluate: bool) -> dict:
    PA.publish(conn, settings.app_dir)
    st = H.state(conn)
    out = {"attributes": PA.listing(conn), "stale": st is not None and st.get("digest") != H.current_digest(conn)}
    if reevaluate and out["stale"]:
        out["job_id"] = _queue_evaluation(conn)
    return out


@router.get("/photo-attributes")
def photo_attributes(conn: sqlite3.Connection = Depends(get_conn), settings=Depends(settings_dep)):
    """Photography attributes of this library with values and image counts (shared ones imported first)."""
    PA.ensure_defaults(conn)
    imported = PA.import_shared(conn, settings.app_dir)
    st = H.state(conn)
    migration = conn.execute("SELECT value_json FROM settings WHERE key='photo_attributes_label_migration'").fetchone()
    return {"attributes": PA.listing(conn), "imported": imported,
            "stale": st is not None and st.get("digest") != H.current_digest(conn),
            "registry": [d["key"] for d in PA.read_registry(settings.app_dir)],
            "migration": json.loads(migration[0]) if migration else None}


@router.post("/photo-attributes")
def create_attribute(body: AttributeIn, conn: sqlite3.Connection = Depends(get_conn), settings=Depends(settings_dep)):
    a = _attr_errors(lambda: PA.create_attribute(conn, body.name, description=body.description, optional=body.optional,
                                                 template=body.template, values=body.values, shared=body.shared))
    return {"attribute": a, **_after_attr_change(conn, settings, body.reevaluate)}


@router.patch("/photo-attributes/{key}")
def patch_attribute(key: str, body: AttributePatch, conn: sqlite3.Connection = Depends(get_conn),
                    settings=Depends(settings_dep)):
    a = _attr_errors(lambda: PA.update_attribute(conn, key, name=body.name, description=body.description,
                                                 optional=body.optional, enabled=body.enabled, shared=body.shared,
                                                 template=body.template))
    return {"attribute": a, **_after_attr_change(conn, settings, body.reevaluate)}


@router.delete("/photo-attributes/{key}")
def delete_attribute(key: str, reevaluate: bool = False, conn: sqlite3.Connection = Depends(get_conn),
                     settings=Depends(settings_dep)):
    _attr_errors(lambda: PA.delete_attribute(conn, key))
    return {"deleted": key, **_after_attr_change(conn, settings, reevaluate)}


@router.post("/photo-attributes/{key}/values")
def create_value(key: str, body: ValueIn, conn: sqlite3.Connection = Depends(get_conn), settings=Depends(settings_dep)):
    v = _attr_errors(lambda: PA.create_value(conn, key, body.model_dump(exclude={"reevaluate"})))
    return {"value": v, **_after_attr_change(conn, settings, body.reevaluate)}


@router.patch("/photo-attributes/{key}/values/{value}")
def patch_value(key: str, value: str, body: ValuePatch, conn: sqlite3.Connection = Depends(get_conn),
                settings=Depends(settings_dep)):
    v = _attr_errors(lambda: PA.update_value(conn, key, value, name=body.name, synonyms=body.synonyms,
                                             prompts=body.prompts, enabled=body.enabled, label_only=body.label_only))
    return {"value": v, **_after_attr_change(conn, settings, body.reevaluate)}


@router.post("/photo-attributes/{key}/values/{value}/merge")
def merge_value(key: str, value: str, body: MergeIn, conn: sqlite3.Connection = Depends(get_conn),
                settings=Depends(settings_dep)):
    v = _attr_errors(lambda: PA.merge_value(conn, key, value, body.into))
    return {"value": v, **_after_attr_change(conn, settings, body.reevaluate)}


@router.delete("/photo-attributes/{key}/values/{value}")
def delete_value(key: str, value: str, reevaluate: bool = False, conn: sqlite3.Connection = Depends(get_conn),
                 settings=Depends(settings_dep)):
    _attr_errors(lambda: PA.delete_value(conn, key, value))
    return {"deleted": value, **_after_attr_change(conn, settings, reevaluate)}
