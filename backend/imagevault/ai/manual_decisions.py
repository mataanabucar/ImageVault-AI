"""Human organizational decisions and explicit label states (v0.4.0 reference learning). Lead-owned.

A confirmed calibration label with a ``node`` is the authoritative taxonomy destination for that image. It is
read by every consumer of the hierarchy taxonomy (``organization.resolve``, export category selection, review
lanes, archive digests) through :func:`load` / :func:`allowed`, so calibration, the Library, archive previews,
consolidation and synchronization agree. Automatic predictions stay in ``hierarchy_results`` and in the
``source='hier'`` assignments; they are only filtered at resolution time, never overwritten.

Decision semantics (``label_json``):

* ``node = "<root>/<child>"`` - exactly that subcategory.
* ``node = "<root>"`` with ``_node_scope = "fixed"`` (default, also for every legacy label) - the broad folder
  only; no inferred child is appended.
* ``node = "<root>"`` with ``_node_scope = "infer"`` - the broad folder is fixed, a more specific automatic child
  of that root may be used. Children that depend on a field the reviewer marked unknown are not inferred
  (e.g. dye unknown -> no Hand-Dyed / Other Garments child).
* ``node = "review"`` - Needs category review: no taxonomy folder (the archive fallback, e.g. Unsorted).

Explicit field states (``label_json["_field_states"] = {field: "unknown" | "not_applicable"}``) are stored apart
from values. A field with a state has no value, never teaches (positive or negative) and is not scored in
metrics. Absent fields (including every legacy blank) stay *unset* - they are never read as "unknown".
"""
from __future__ import annotations

import json

NODE_SCOPES = ("fixed", "infer")
FIELD_STATES = ("unknown", "not_applicable")
# Children whose automatic choice depends on the dye / pattern decision.
DYE_CHILDREN = frozenset({"garment_products/hand_dyed", "garment_products/other",
                          "people_apparel/hand_dyed", "people_apparel/other_clothing"})
# Existing explicit label values that mean "the reviewer cannot tell" (read-time normalisation; stored data is
# not rewritten). They are excluded from accuracy like a ``_field_states`` unknown.
UNKNOWN_VALUES = frozenset({("image_origin", "Unknown"), ("environment", "Unknown"),
                            ("human_representation", "Uncertain"), ("text_presence", "Uncertain"),
                            ("person_presence", "uncertain"), ("view_angle", "other")})


def node_key(meta_row) -> str | None:
    d = meta_row.get("description") if meta_row else None
    return d[len("taxonomy:"):] if meta_row and meta_row.get("kind") == "taxonomy" and d and d.startswith("taxonomy:") else None


def parents(conn) -> dict[str, str | None]:
    """{taxonomy node key: parent node key} from the library's taxonomy categories."""
    rows = conn.execute("""SELECT c.description, p.description FROM categories c LEFT JOIN categories p ON p.id=c.parent_id
                           WHERE c.kind='taxonomy' AND c.description LIKE 'taxonomy:%'""").fetchall()
    return {a[len("taxonomy:"):]: (b[len("taxonomy:"):] if b and b.startswith("taxonomy:") else None) for a, b in rows}


def load(conn, ids) -> dict[int, dict]:
    """``{content_id: {node, scope, states, provenance}}`` for confirmed labels that name a destination."""
    ids = [int(i) for i in ids]
    if not ids:
        return {}
    out = {}
    for cid, raw in conn.execute(
            """SELECT content_id, label_json FROM calibration_items WHERE status='confirmed' AND label_json IS NOT NULL
               AND json_extract(label_json,'$.node') IS NOT NULL AND content_id IN (SELECT value FROM json_each(?))""",
            (json.dumps(ids),)):
        label = json.loads(raw)
        scope = label.get("_node_scope")
        out[cid] = {"node": label["node"], "scope": scope if scope in NODE_SCOPES else "fixed",
                    "states": label.get("_field_states") or {}, "provenance": label.get("_provenance", "human")}
    return out


def allowed(decision: dict | None, key: str | None, parents: dict[str, str | None]) -> bool:
    """May an *automatic* assignment of taxonomy node ``key`` decide a folder for an image with this human
    decision? (Manual rows are never filtered: a conflicting manual assignment stays visible as a conflict.)
    ``parents`` = {node key: parent key}. Non-taxonomy rows (``key is None``) are never restricted."""
    if decision is None or key is None:
        return True
    node = decision["node"]
    if node == "review":
        return False
    if key == node:
        return True
    parent = parents.get(node)
    if parent is not None:                       # a specific subcategory: only it and its parent
        return key == parent
    # a broad destination: the root itself, plus its automatic children when inference is permitted
    if decision["scope"] != "infer" or parents.get(key) != node:
        return False
    if key in DYE_CHILDREN and decision["states"].get("dye"):
        return False                             # dye explicitly unknown / not applicable: no dye-based child
    return True


def reason(decision: dict, sub_inferred: bool) -> str:
    if decision["node"] == "review":
        return "needs category review: confirmed by you"
    if "/" in decision["node"]:
        return "hierarchy: confirmed by you"
    if decision["scope"] == "infer":
        return ("hierarchy: broad destination confirmed by you; subcategory inferred" if sub_inferred
                else "hierarchy: broad destination confirmed by you; no confident subcategory")
    return "hierarchy: broad destination confirmed by you (fixed)"


def suppressed(conn, ids=None) -> set[tuple[int, str]]:
    """(content_id, field) pairs a reviewer marked unknown / not applicable on a confirmed label: no automatic
    value is written or shown for them as a fact."""
    sel, args = "", ()
    if ids is not None:
        sel, args = " AND content_id IN (SELECT value FROM json_each(?))", (json.dumps([int(i) for i in ids]),)
    out = set()
    for cid, raw in conn.execute(
            f"""SELECT content_id, json_extract(label_json,'$._field_states') FROM calibration_items
                WHERE status='confirmed' AND json_extract(label_json,'$._field_states') IS NOT NULL{sel}""", args):
        out.update((cid, f) for f in json.loads(raw))
    return out


def digest_rows(conn):
    """Ordered decision inputs for archive digests (hierarchy basis)."""
    return conn.execute("""SELECT content_id, json_extract(label_json,'$.node'), json_extract(label_json,'$._node_scope'),
                                  json_extract(label_json,'$._field_states.dye')
                           FROM calibration_items WHERE status='confirmed' AND json_extract(label_json,'$.node') IS NOT NULL
                           ORDER BY content_id""")
