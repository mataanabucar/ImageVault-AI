"""Built-in category definitions + seeding (lead-owned).

Prompts are used for zero-shot SigLIP 2 scoring. Scores are sigmoid(logit) outputs of a
contrastive model: uncalibrated, so the UI labels them "model score", never "probability".
'system' categories (Uncategorized, Needs review) are derived, not prompted.
"""
from __future__ import annotations

import json
import sqlite3

from ..db.database import utcnow

BUILTIN: list[tuple[str, list[str], float, str]] = [
    ("People", ["a photo of a person", "a photo of people"], 0.10, "#e07a5f"),
    ("Individual portraits", ["a portrait photo of one person", "a headshot of a person"], 0.10, "#e07a5f"),
    ("Group photographs", ["a group photo of several people", "a crowd of people posing together"], 0.10, "#e07a5f"),
    ("Family and events", ["a family gathering", "a wedding or birthday party photo", "people celebrating at an event"], 0.08, "#f2cc8f"),
    ("Travel", ["a travel photo of a landmark", "a vacation photo of a city or beach"], 0.08, "#81b29a"),
    ("Nature", ["a photo of nature, landscape, mountains, forest or sea", "a photo of flowers or plants"], 0.10, "#81b29a"),
    ("Animals", ["a photo of an animal", "a photo of a dog or cat", "a photo of a bird or wildlife"], 0.10, "#a3b18a"),
    ("Vehicles", ["a photo of a car", "a photo of a vehicle, motorcycle, truck, boat or airplane"], 0.10, "#3d5a80"),
    ("Home", ["a photo of a home interior", "a photo of a room, furniture or a house"], 0.08, "#98c1d9"),
    ("Logos", ["a logo", "a company logo or brand mark on a plain background"], 0.08, "#ee6c4d"),
    ("Artwork", ["a painting or artwork", "a drawing or fine art"], 0.08, "#9d4edd"),
    ("Illustrations", ["a digital illustration", "a cartoon or vector illustration"], 0.08, "#9d4edd"),
    ("Graphic designs", ["a graphic design poster or flyer", "a banner or social media graphic with text"], 0.08, "#c77dff"),
    ("Textures", ["a seamless texture pattern", "a close-up surface texture"], 0.08, "#adb5bd"),
    ("Business assets", ["a business presentation graphic", "a corporate marketing image", "an infographic or chart"], 0.08, "#457b9d"),
    ("Product photography", ["a product photo on a white background", "an e-commerce product shot"], 0.08, "#1d3557"),
    ("Documents", ["a scanned document or paper with text", "a photo of a receipt, form or page"], 0.10, "#6c757d"),
    ("Screenshots", ["a screenshot of a computer screen", "a screenshot of a phone app or website"], 0.10, "#495057"),
    ("Memes", ["a meme with caption text", "an internet meme image"], 0.08, "#ffb703"),
    ("Wallpapers", ["a desktop wallpaper", "a high resolution scenic wallpaper"], 0.08, "#219ebc"),
    ("Downloaded images", [], 0.5, "#8d99ae"),        # rule-based (path/origin), not prompted
    ("AI-generated images", ["an AI generated image", "a digital art render made by an AI image generator"], 0.12, "#fb8500"),
]
SYSTEM = [("Uncategorized", "#6c757d"), ("Needs review", "#d62828")]


def seed_categories(conn: sqlite3.Connection) -> None:
    now = utcnow()
    for name, prompts, thr, color in BUILTIN:
        conn.execute(
            "INSERT OR IGNORE INTO categories(name, kind, prompts_json, threshold, color, created_at) VALUES (?,?,?,?,?,?)",
            (name, "builtin", json.dumps(prompts), thr, color, now))
    for name, color in SYSTEM:
        conn.execute(
            "INSERT OR IGNORE INTO categories(name, kind, prompts_json, threshold, color, created_at) VALUES (?,?,?,?,?,?)",
            (name, "system", "[]", 0.0, color, now))
