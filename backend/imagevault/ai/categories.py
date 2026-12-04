"""Built-in category definitions + seeding (lead-owned).

Prompts are used for zero-shot SigLIP 2 scoring. Built-ins without rules keep the relative share
(softmax across built-ins, service._score_categories); custom and rule-based categories use ai/rules.py. Scores come from a contrastive
model: uncalibrated, so the UI labels them "model score", never "probability".
'system' categories (Uncategorized, Needs review) are derived, not prompted.
"""
from __future__ import annotations

import json
import sqlite3

from ..db.database import utcnow

BUILTIN: list[tuple[str, list[str], float, str]] = [
    ("People", ["a photo of a person", "a photo of people"], 0.15, "#e07a5f"),
    ("Individual portraits", ["a portrait photo of one person", "a headshot of a person"], 0.15, "#e07a5f"),
    ("Group photographs", ["a group photo of several people", "a crowd of people posing together"], 0.15, "#e07a5f"),
    ("Family and events", ["a family gathering", "a wedding or birthday party photo", "people celebrating at an event"], 0.15, "#f2cc8f"),
    ("Travel", ["a travel photo of a landmark", "a vacation photo of a city or beach"], 0.15, "#81b29a"),
    ("Nature", ["a photo of nature, landscape, mountains, forest or sea", "a photo of flowers or plants"], 0.15, "#81b29a"),
    ("Animals", ["a photo of an animal", "a photo of a dog or cat", "a photo of a bird or wildlife"], 0.15, "#a3b18a"),
    ("Vehicles", ["a photo of a car", "a photo of a vehicle, motorcycle, truck, boat or airplane"], 0.15, "#3d5a80"),
    ("Home", ["a photo of a home interior", "a photo of a room, furniture or a house"], 0.15, "#98c1d9"),
    ("Logos", ["a logo", "a company logo or brand mark on a plain background"], 0.15, "#ee6c4d"),
    ("Artwork", ["a painting or artwork", "a drawing or fine art"], 0.15, "#9d4edd"),
    ("Illustrations", ["a digital illustration", "a cartoon or vector illustration"], 0.15, "#9d4edd"),
    ("Graphic designs", ["a graphic design poster or flyer", "a banner or social media graphic with text"], 0.15, "#c77dff"),
    ("Textures", ["a seamless texture pattern", "a close-up surface texture"], 0.15, "#adb5bd"),
    ("Business assets", ["a business presentation graphic", "a corporate marketing image", "an infographic or chart"], 0.15, "#457b9d"),
    ("Product photography", ["a product photo on a white background", "an e-commerce product shot"], 0.15, "#1d3557"),
    ("Documents", ["a scanned document or paper with text", "a photo of a receipt, form or page"], 0.15, "#6c757d"),
    ("Screenshots", ["a screenshot of a computer screen", "a screenshot of a phone app or website"], 0.15, "#495057"),
    ("Memes", ["a meme with caption text", "an internet meme image"], 0.15, "#ffb703"),
    ("Wallpapers", ["a desktop wallpaper", "a high resolution scenic wallpaper"], 0.15, "#219ebc"),
    ("Downloaded images", [], 0.5, "#8d99ae"),        # rule-based (path/origin), not prompted
    ("AI-generated images", ["an AI generated image", "a digital art render made by an AI image generator"], 0.15, "#fb8500"),
]
SYSTEM = [("Uncategorized", "#6c757d"), ("Needs review", "#d62828")]


def seed_categories(conn: sqlite3.Connection) -> None:
    now = utcnow()
    if not conn.execute("SELECT 1 FROM settings WHERE key='category_thresholds_v2'").fetchone():
        upgrade_thresholds(conn)   # once per library, so a value the user sets to 0.15 later is respected
        conn.execute("INSERT OR IGNORE INTO settings(key,value_json) VALUES ('category_thresholds_v2','true')")
    for name, prompts, thr, color in BUILTIN:
        thr = TUNED_THRESHOLDS.get(name, thr)
        conn.execute(
            "INSERT OR IGNORE INTO categories(name, kind, prompts_json, threshold, color, created_at) VALUES (?,?,?,?,?,?)",
            (name, "builtin", json.dumps(prompts), thr, color, now))
    for name, color in SYSTEM:
        conn.execute(
            "INSERT OR IGNORE INTO categories(name, kind, prompts_json, threshold, color, created_at) VALUES (?,?,?,?,?,?)",
            (name, "system", "[]", 0.0, color, now))


# ----------------------------------------------------------------------------- v0.2.0 scoring aids
SCORING_VERSION = 2   # 1 = v0.1 shares; 2 = detector-assisted people rules + tuned thresholds

# Thresholds tuned on half of the labelled evaluation set (COCO val2017 + synthetic documents/screenshots/
# logos) and floored at 0.10 for real libraries, where each category is rarer than in the test set.
# Held-out macro F1 over 9 categories: 0.692 (v0.1, all 0.15) -> 0.861 (with people rules).
V1_DEFAULT_THRESHOLD = 0.15
TUNED_THRESHOLDS = {"People": 0.69, "Individual portraits": 0.23, "Group photographs": 0.10, "Animals": 0.37,
                    "Vehicles": 0.10, "Home": 0.10, "Logos": 0.10, "Documents": 0.86, "Screenshots": 0.25}
PEOPLE_CATEGORIES = {"People", "Individual portraits", "Group photographs"}
MIN_REFERENCES = 3


def upgrade_thresholds(conn: sqlite3.Connection) -> int:
    """Move built-in categories still on the v0.1 default to the tuned thresholds; user-set values stay."""
    changed = 0
    for name, threshold in TUNED_THRESHOLDS.items():
        changed += conn.execute(
            "UPDATE categories SET threshold=? WHERE name=? AND kind='builtin' AND abs(threshold-?)<1e-9",
            (threshold, name, V1_DEFAULT_THRESHOLD)).rowcount
    return changed


def people_adjust(name: str, auto: bool, count: int | None, boxes: list | None) -> bool:
    """Combine the person detector with SigLIP for people categories (counts are measured, not guessed).
    boxes: [(score, [x0,y0,x1,y1] normalized)]."""
    if count is None:
        return auto
    areas = sorted(((b[2] - b[0]) * (b[3] - b[1]) for _, b in (boxes or [])), reverse=True)
    if name == "People":
        return auto or (count >= 1 and bool(areas) and areas[0] >= 0.02)
    if name == "Group photographs":
        big = sum(a >= 0.01 for a in areas)
        return True if big >= 3 else False if count <= 1 else auto
    if name == "Individual portraits":
        if count != 1:
            return False
        return bool(areas) and areas[0] >= 0.15 or auto
    return auto


REFERENCE_WEIGHT = 0.6


def reference_adjust(shares, emb, positives, negatives=None):
    """Learn from manual decisions: shift a category's share towards images that resemble the ones the
    user confirmed and away from ones the user rejected (cosine similarity to their centroids)."""
    import numpy as np
    pos = positives.mean(0)
    pos /= max(np.linalg.norm(pos), 1e-8)
    delta = emb @ pos
    if negatives is not None and len(negatives):
        neg = negatives.mean(0)
        neg /= max(np.linalg.norm(neg), 1e-8)
        delta = delta - emb @ neg
    return np.clip(shares + REFERENCE_WEIGHT * delta, 0.0, 1.0)


# ----------------------------------------------------------------------------- v0.3.1 rules digests + counts
def category_digest(row) -> str:
    """rules_digest for a categories row (dict or sqlite3.Row)."""
    from .rules import rules_digest
    keys = row.keys()
    return rules_digest(row["kind"], json.loads(row["prompts_json"] or "[]"),
                        json.loads((row["negative_prompts_json"] if "negative_prompts_json" in keys else None) or "[]"),
                        row["rules_json"] if "rules_json" in keys else None, row["threshold"],
                        legacy_version=SCORING_VERSION)


def ensure_digests(conn: sqlite3.Connection) -> dict[int, str]:
    """Bring categories.rules_digest up to date (cheap: one row per category) and return {id: digest}."""
    out, changed = {}, []
    for r in conn.execute("SELECT id, kind, prompts_json, negative_prompts_json, rules_json, threshold, rules_digest "
                          "FROM categories"):
        digest = category_digest(r) if r["kind"] != "system" else "system"
        out[r["id"]] = digest
        if r["rules_digest"] != digest:
            changed.append((digest, r["id"]))
    if changed:
        conn.executemany("UPDATE categories SET rules_digest=? WHERE id=?", changed)
    return out


EMPTY_COUNTS = {"assigned": 0, "strong": 0, "possible": 0, "review": 0, "conflicts": 0, "stale": 0}

# Manual positive decision: the user's own row (source 'user') or a confirmed one, not rejected.
MANUAL_POSITIVE = "cc.state<>'rejected' AND (cc.source='user' OR cc.state='confirmed')"


def category_counts(conn: sqlite3.Connection, model: str, category_id: int | None = None) -> dict[int, dict]:
    """{category_id: {assigned, strong, possible, review, conflicts, stale}} from three grouped queries.
    Evidence whose rules_digest or model differs from the category's current one counts only as stale."""
    ensure_digests(conn)
    where, args = ("WHERE c.id=?", (category_id,)) if category_id is not None else ("", ())
    out: dict[int, dict] = {}

    def slot(cid):
        return out.setdefault(cid, dict(EMPTY_COUNTS))
    for cid, n in conn.execute(f"""SELECT c.id, count(cc.content_id) FROM categories c JOIN content_categories cc
                                   ON cc.category_id=c.id AND cc.state<>'rejected' {where} GROUP BY c.id""", args):
        slot(cid)["assigned"] = n
    for cid, decision, fresh, n in conn.execute(
            f"""SELECT c.id, ce.decision, (ce.model=? AND ce.rules_digest=c.rules_digest) AS fresh, count(*)
                FROM categories c JOIN category_evidence ce ON ce.category_id=c.id {where}
                GROUP BY c.id, ce.decision, fresh""", (model, *args)):
        s = slot(cid)
        if not fresh:
            s["stale"] += n
        elif decision in ("strong", "possible", "review"):
            s[decision] += n
    for cid, n in conn.execute(
            f"""SELECT c.id, count(*) FROM categories c JOIN content_categories cc ON cc.category_id=c.id
                JOIN category_evidence ce ON ce.content_id=cc.content_id AND ce.category_id=cc.category_id
                WHERE {MANUAL_POSITIVE} AND ce.hard_reasons_json<>'[]' AND ce.model=? AND ce.rules_digest=c.rules_digest
                {where.replace('WHERE', 'AND')} GROUP BY c.id""", (model, *args)):
        slot(cid)["conflicts"] = n
    return out


def conflicts(conn: sqlite3.Connection, model: str, category_id: int) -> list[dict]:
    """Manual positive decisions whose current evidence has hard reasons (never changed automatically)."""
    ensure_digests(conn)
    return [{"content_id": r[0], "state": r[1], "source": r[2], "hard_reasons": json.loads(r[3])}
            for r in conn.execute(
                f"""SELECT cc.content_id, cc.state, cc.source, ce.hard_reasons_json FROM content_categories cc
                    JOIN categories c ON c.id=cc.category_id
                    JOIN category_evidence ce ON ce.content_id=cc.content_id AND ce.category_id=cc.category_id
                    WHERE cc.category_id=? AND {MANUAL_POSITIVE} AND ce.hard_reasons_json<>'[]'
                      AND ce.model=? AND ce.rules_digest=c.rules_digest ORDER BY cc.content_id""",
                (category_id, model))]
