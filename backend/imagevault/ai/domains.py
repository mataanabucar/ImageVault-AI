"""Universal domain evidence and profile settings for the existing hierarchy."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..db.database import transaction
from .categories import BUILTIN

BUILTIN_PROMPTS = {name: prompts for name, prompts, _, _ in BUILTIN}

# key, display name, cached built-in categories, additional semantic prompts
DOMAINS = [
    ("personal", "Personal and Family Photography", ("Family and events", "Individual portraits", "Group photographs"),
     ("a personal snapshot of family or friends", "a smartphone selfie or a casual family photo")),
    ("fashion", "Fashion and Apparel", (),
     ("fashion catalog photography focused on a garment for sale", "a product photo of an isolated shirt or garment",
      "an editorial fashion photograph focused on the clothes being worn", "a close-up photograph of clothing fabric")),
    ("products", "General Products and Objects", ("Product photography",),
     ("a photograph of an ordinary physical object", "a close-up reference photo of a physical item or hardware part")),
    ("nature", "Nature and Landscapes", ("Nature", "Wallpapers"),
     ("a photograph of a natural landscape or forest", "a photo of flowers or wild plants")),
    ("animals", "Animals and Pets", ("Animals",), ("a pet dog or cat photograph",)),
    ("travel", "Travel and Locations", ("Travel",),
     ("a travel photograph of a town, street, landmark or tourist attraction",)),
    ("vehicles", "Vehicles", ("Vehicles",), ()),
    ("food", "Food and Drinks", (), ("a photo of a meal, ingredients or food on a plate", "a photo of a drink or beverage")),
    ("technology", "Technology and Electronics", (),
     ("a photo of electronics, a computer component or a circuit board", "a product photograph of electronic equipment")),
    ("home", "Home and DIY Projects", ("Home",),
     ("a home renovation, workshop DIY project or tools in use",)),
    ("art", "Graphics, Artwork and Illustrations", ("Artwork", "Illustrations", "Memes", "Graphic designs"),
     ("a graphic representation, drawing or an image of an illustrated person",
      "a flat white tank top silhouette mask against black", "a flat two-dimensional T-shirt outline template")),
    ("graphics_marketing", "Logos and Marketing Assets", ("Logos", "Business assets"),
     ("a business logo, marketing banner or promotional composition",)),
    ("screens", "Screenshots and Digital Reference", ("Screenshots",),
     ("a screenshot showing computer software, an application window or website interface",)),
    ("documents", "Documents and Scanned Pages", ("Documents",),
     ("a scanned printed book page or document with paragraphs of text",)),
    ("textures", "Textures and Patterns", ("Textures",),
     ("a seamless surface texture or repeated abstract pattern across the entire image",)),
    ("renders", "3D Renders and Design Assets", (),
     ("a CAD viewport showing a 3D model", "a synthetic computer-rendered three-dimensional design or mockup")),
    ("other", "Other Images", (), ("a miscellaneous image without a clear subject",)),
]
DOMAIN_NAMES = {key: name for key, name, _, _ in DOMAINS}
FASHION_ROOTS = {"garment_products", "people_apparel"}

CHILDREN = {
    "personal": [
        ("family", "Family and Friends", ("an informal photo of family members or friends together",)),
        ("portrait", "Selfies and Personal Portraits", tuple(BUILTIN_PROMPTS["Individual portraits"]) +
         ("a smartphone selfie, casual portrait, or headshot for personal use",)),
        ("events", "Events and Celebrations", tuple(BUILTIN_PROMPTS["Family and events"])),
        ("group", "Group Photographs", tuple(BUILTIN_PROMPTS["Group photographs"])),
        ("casual", "Casual Personal Photography", ("a candid everyday snapshot of someone at home or outdoors",)),
    ],
    "people_apparel": [
        ("catalog", "Fashion Catalog and Studio", ("a studio fashion catalog photo focused on the clothes",)),
        ("lifestyle", "Lifestyle Garment Photography", ("a lifestyle fashion editorial showing a garment in use",)),
        ("detail", "Garment Detail Photography", ("a closeup of clothing details, textile stitching or fabric on a model",)),
    ],
    "art": [
        ("illustrations", "Illustrations", tuple(BUILTIN_PROMPTS["Illustrations"])),
        ("artwork", "Artwork", tuple(BUILTIN_PROMPTS["Artwork"])),
        ("templates", "Templates and Masks", ("a binary black and white garment silhouette mask",
          "a flat white cutout silhouette of a T-shirt or tank top on black", "a digital clothing stencil outline")),
    ],
    "documents": [
        ("book", "Book Pages", ("a scanned book page with printed paragraphs",)),
        ("scan", "Scans and Document Photos", tuple(BUILTIN_PROMPTS["Documents"])),
        ("diagram", "Diagrams", ("a technical document page with a labeled schematic diagram",)),
    ],
    "screens": [
        ("screenshot", "Screenshots", tuple(BUILTIN_PROMPTS["Screenshots"])),
        ("reference", "Digital Reference Images", ("a digital reference image of software specifications or instructions",)),
    ],
    "renders": [
        ("cad", "CAD and 3D Design", ("an engineering CAD design in a three dimensional modeling application",)),
        ("render", "Rendered Design Assets", ("a rendered 3D mockup of a product or design on a studio background",)),
    ],
}

# Attribute group fields are also used to scope calibration references and the form.
GROUPS = {
    "universal": ("person_presence", "composition", "focus", "image_origin", "environment"),
    "fashion": ("garment", "garment_type", "dye", "presentation", "framing", "view_angle", "garment_visibility", "human_representation"),
    "personal": ("activity", "framing", "face"),
    "graphics": ("graphic_type", "graphic_subject", "human_representation"),
    "products": ("object_type", "product_presentation", "equipment", "reference_detail"),
    "digital": ("digital_type", "text_presence"),
}
GROUP_BY_DOMAIN = {
    **dict.fromkeys(("fashion", *FASHION_ROOTS), "fashion"),
    "personal": "personal",
    **dict.fromkeys(("art", "graphics_marketing", "textures", "renders"), "graphics"),
    **dict.fromkeys(("products", "technology", "vehicles", "food", "home"), "products"),
    **dict.fromkeys(("documents", "screens"), "digital"),
}
LABELS = {
    "image_origin": ("Camera photograph", "AI-generated", "Downloaded", "User-created", "Unknown"),
    "environment": ("Indoors", "Outdoors", "Studio", "Digital canvas", "Unknown"),
    "garment_visibility": ("Entire garment", "Most of garment", "Part of garment", "Detail only"),
    "human_representation": ("Real person", "Visible body part", "Garment silhouette", "Template or mask",
                             "Mannequin", "Ghost mannequin", "Illustrated person", "Graphic representation", "None", "Uncertain"),
    "activity": ("Everyday activity", "Event or celebration", "Travel", "Sport or recreation", "Posed portrait"),
    "graphic_subject": ("Logo", "Illustration", "Marketing composition", "Template or mask", "Texture", "Other graphic"),
    "object_type": ("Consumer product", "Hardware or tool", "Electronic device", "Vehicle", "Food or drink", "Household object", "Other"),
    "product_presentation": ("Isolated product", "In use", "Installed equipment", "Detail", "Group of objects"),
    "equipment": ("Computing", "Electronics", "Tools", "Home fixtures", "Other"),
    "reference_detail": ("Detail photograph", "Reference photograph", "Neither"),
    "digital_type": ("Screenshot", "Scanned document", "Book page", "Diagram", "Digital reference"),
    "text_presence": ("Text present", "No visible text", "Uncertain"),
}

ALL_RULES = ("catalog_context", "digital_context", "object_context", "reference_learning")
PROFILES = {
    "general": ("General Purpose", (), ("fashion", "personal", "graphics", "products", "digital")),
    "personal": ("Personal Photography", ("personal", "travel", "nature", "animals"), ("personal",)),
    "fashion": ("Fashion and Apparel", ("fashion",), ("fashion",)),
    "creative": ("Business and Creative Assets", ("art", "graphics_marketing", "renders", "textures", "documents"), ("graphics", "digital")),
    "technology": ("Technology and Projects", ("technology", "home", "products", "screens", "renders"), ("products", "digital")),
    "custom": ("Custom", (), ()),
}
PROFILE_KEY = "hierarchy_profiles"


def load_profile(conn):
    row = conn.execute("SELECT value_json FROM settings WHERE key=?", (PROFILE_KEY,)).fetchone()
    if row:
        return json.loads(row[0])
    # Keep established garment workflows on their original routing until the user selects a new profile.
    established_fashion = conn.execute("""
        SELECT count(*) >= 12 FROM calibration_items WHERE split='calibration' AND status='confirmed'
        AND json_extract(label_json, '$.broad_domain') IS NULL AND json_extract(label_json, '$.garment') IS NOT NULL
        AND coalesce(json_extract(label_json, '$._provenance'), 'human') <> 'ai_assisted'
    """).fetchone()[0]
    return {"selected": ["fashion"] if established_fashion else ["general"],
            "priorities": [], "groups": [], "rules": list(ALL_RULES), "legacy_fashion": bool(established_fashion)}


def save_profile(conn, selected, priorities, groups, rules):
    if not selected or set(selected) - PROFILES.keys():
        raise ValueError("Select at least one valid classification profile")
    if set(priorities) - DOMAIN_NAMES.keys() or set(groups) - (GROUPS.keys() - {"universal"}) or set(rules) - set(ALL_RULES):
        raise ValueError("Unknown priority, attribute group, or rule")
    if "custom" not in selected and (priorities or groups or set(rules) != set(ALL_RULES)):
        raise ValueError("Select Custom to configure priorities, groups, or rules")
    value = {"selected": list(dict.fromkeys(selected)), "priorities": list(dict.fromkeys(priorities)),
             "groups": list(dict.fromkeys(groups)), "rules": sorted(set(rules)), "legacy_fashion": False}
    with transaction(conn):
        conn.execute("INSERT INTO settings(key,value_json) VALUES (?,?) "
                     "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json", (PROFILE_KEY, json.dumps(value)))
    return value


def priorities(profile):
    return set(profile["priorities"]).union(*(PROFILES[p][1] for p in profile["selected"]))


def groups_for(profile):
    return sorted(set(profile["groups"]).union(*(PROFILES[p][2] for p in profile["selected"])))


def scoring_attributes():
    groups = {
        "broad_domain": [(key, label, list(dict.fromkeys((*prompts, *(p for category in categories
                     for p in BUILTIN_PROMPTS[category]))))) for key, label, categories, prompts in DOMAINS],
        "visual_representation": [
            ("photograph", "Photograph", ["a real camera photograph of a physical subject", "a photo of a real person"]),
            ("template", "Garment silhouette or mask", ["a pure white tank top silhouette mask on a black background",
                         "a flat binary T-shirt cutout mask or apparel template", "a flat white digital clothing silhouette"]),
            ("mannequin", "Mannequin", ["a garment on a headless mannequin or tailor dress form"]),
            ("ghost", "Ghost mannequin", ["an invisible ghost mannequin apparel product photo, hollow neck opening"]),
            ("graphic_person", "Illustrated person", ["a drawing or graphic illustration of a human figure",
                                                        "a cartoon character or vector drawing of a person"]),
        ],
    }
    groups.update({f"child_{root}": [(key, title, list(prompts)) for key, title, prompts in children]
                   for root, children in CHILDREN.items()})
    return groups


SCORING_ATTRIBUTES = scoring_attributes()


def mask_geometry(path: Path) -> bool:
    """Look for a two-tone, centered, solid clothing-like cutout on a uniform border."""
    with Image.open(path) as image:
        image = image.convert("RGB")
        image.thumbnail((112, 112))
        arr = np.asarray(image, dtype=np.int16)
    h, w, _ = arr.shape
    if min(h, w) < 20:
        return False
    border = np.concatenate((arr[0], arr[-1], arr[:, 0], arr[:, -1]))
    background = np.median(border, axis=0)
    if np.max(background) - np.min(background) > 20:
        return False
    gray = arr.mean(axis=2)
    chroma = np.ptp(arr, axis=2)
    dark_background = float(background.mean()) < 40
    light_background = float(background.mean()) > 215
    if not (dark_background or light_background):
        return False
    foreground = (gray > 215 if dark_background else gray < 40) & (chroma < 22)
    flat = ((gray < 40) | (gray > 215)) & (chroma < 22)
    if flat.mean() < 0.94 or not 0.12 <= foreground.mean() <= 0.78:
        return False
    ys, xs = np.where(foreground)
    if not (0.09 * w < xs.mean() < 0.91 * w and 0.15 * h < ys.mean() < 0.85 * h):
        return False
    if max(foreground[0].mean(), foreground[-1].mean(), foreground[:, 0].mean(), foreground[:, -1].mean()) > 0.13:
        return False
    return float((foreground == foreground[:, ::-1]).mean()) >= 0.88


def thumbnail_masks(conn, ids, data_dir):
    root = Path(data_dir).resolve()
    out = {}
    for cid, thumb in conn.execute(
        "SELECT id,thumb_path FROM contents WHERE thumb_path IS NOT NULL AND id IN (SELECT value FROM json_each(?))",
        (json.dumps(ids),),
    ):
        path = (root / thumb).resolve()
        if root in path.parents:
            try:
                out[cid] = mask_geometry(path)
            except (OSError, ValueError):
                continue
    return out


OBJECT_DOMAINS = {
    "animals": {"cat", "dog", "horse", "bird", "cow", "sheep", "elephant", "zebra", "giraffe", "bear"},
    "vehicles": {"car", "truck", "motorcycle", "bus", "airplane", "boat", "bicycle", "train"},
    "food": {"pizza", "cake", "broccoli", "sandwich", "banana", "apple", "orange", "hot dog", "donut", "carrot"},
    "technology": {"laptop", "keyboard", "mouse", "cell phone", "tv", "remote"},
    "home": {"chair", "couch", "bed", "dining table", "toilet", "sink", "refrigerator", "oven"},
}
