"""Filename templates, sanitizing and Windows filename rules for destination copies.

Pure functions (no I/O). Only the *stem* is generated: the original extension is always kept,
so the name never misrepresents the file's actual encoding.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

PRESETS = {
    "original": "{original_name}",
    "description": "{description}",
    "date_description": "{date} {description}",
    "category_description": "{category} {description}",
    "date_category_description": "{date} {category} {description}",
    "person_description": "{person} {description}",
}
FIELDS = ("date", "year", "month", "category", "description", "person", "original_name", "sequence",
          "short_hash", "text", "garment_type")
# Fields whose words follow the capitalization option; the others keep their exact form.
_CASED = {"category", "description", "person", "text", "garment_type"}
# Trimmed first (last word first) when a name exceeds the length budget.
_TRIM_ORDER = ("description", "text", "original_name", "garment_type", "category", "person")

_FIELD = re.compile(r"\{([a-z_]+)\}")
_INVALID = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_SEPARATORS = re.compile(r"[\s_\-]+")
_WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_RESERVED = {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$",
             *(f"{p}{n}" for p in ("COM", "LPT") for n in (*"123456789", "¹", "²", "³"))}

WINDOWS_MAX_PATH = 259          # MAX_PATH (260) minus the terminating NUL
MAX_COMPONENT = 255
SUFFIX_RESERVE = 15             # room for "-1a2b3c4d-9999" (hash + number) collision suffixes


class TemplateError(ValueError):
    pass


def template_text(options) -> str:
    if options.template == "custom":
        text = (options.custom_template or "").strip()
        if not text:
            raise TemplateError("Custom filename template is empty")
        return text
    return PRESETS[options.template]


def validate_template(text: str) -> None:
    if len(text) > 200:
        raise TemplateError("Filename template is longer than 200 characters")
    names = _FIELD.findall(text)
    unknown = sorted(set(names) - set(FIELDS))
    if unknown:
        raise TemplateError(f"Unknown filename template field(s): {', '.join(unknown)}. "
                            f"Allowed: {', '.join('{' + f + '}' for f in FIELDS)}")
    if not names:
        raise TemplateError("Filename template needs at least one {field}")
    literal = _FIELD.sub("", text)
    if "{" in literal or "}" in literal:
        raise TemplateError("Unbalanced braces in filename template")
    if any(ch in literal for ch in "/\\"):
        raise TemplateError("Filename templates cannot create folders; use the layout for folders")


def _words(value: str) -> list[str]:
    value = unicodedata.normalize("NFKC", value)
    return _WORD.findall(value)


def _case(words: list[str], case: str) -> list[str]:
    if case == "lower":
        return [w.lower() for w in words]
    if case == "title":
        return [w[:1].upper() + w[1:].lower() for w in words]
    if case == "sentence":
        return [(w[:1].upper() + w[1:].lower()) if i == 0 else w.lower() for i, w in enumerate(words)]
    return list(words)


@dataclass
class NameParts:
    """Field values for one image. Empty strings mean 'unknown' and collapse out of the name."""
    date: str = ""
    year: str = ""
    month: str = ""
    category: str = ""
    description: str = ""
    person: str = ""
    original_name: str = ""
    sequence: str = ""
    short_hash: str = ""
    text: str = ""
    garment_type: str = ""             # manual or automatic garment type name (ai/garments.py)
    trims: dict = field(default_factory=dict)


def _field_value(name: str, parts: NameParts, sep: str, case: str) -> str:
    raw = getattr(parts, name) or ""
    if name in ("date", "year", "month", "sequence", "short_hash"):
        return sanitize_piece(raw, sep)
    words = _words(raw)
    keep = parts.trims.get(name)
    if keep is not None:
        words = words[:keep]
    if name == "original_name":
        return sanitize_piece(sep.join(words), sep) if keep is not None else sanitize_piece(raw, sep)
    return sep.join(_case(words, case if name in _CASED else "keep"))


def sanitize_piece(text: str, sep: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = _INVALID.sub(sep, text)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C")
    return text.strip()


def render(template: str, parts: NameParts, *, sep: str, case: str) -> str:
    """Render a template into a sanitized stem ('' when every field is empty)."""
    pieces: list[str | None] = []          # None marks a separator position
    position = 0
    for match in _FIELD.finditer(template):
        _literal(template[position:match.start()], pieces, sep)
        value = _field_value(match.group(1), parts, sep, case)
        if value:
            pieces.append(value)
        position = match.end()
    _literal(template[position:], pieces, sep)
    out: list[str] = []
    pending = False
    for piece in pieces:
        if piece is None:
            pending = bool(out)
            continue
        if pending:
            out.append(sep)
            pending = False
        out.append(piece)
    return finalize_stem("".join(out), sep)


def _literal(text: str, pieces: list, sep: str) -> None:
    for i, chunk in enumerate(_SEPARATORS.split(text)):
        if i:
            pieces.append(None)
        chunk = sanitize_piece(chunk, sep)
        if chunk:
            pieces.append(chunk)


def finalize_stem(stem: str, sep: str) -> str:
    """Collapse separator runs, strip characters Windows rejects at the end, guard reserved names."""
    stem = sanitize_piece(stem, sep)
    if sep.strip():
        stem = re.sub(rf"(?:\s*{re.escape(sep)}\s*)+", sep, stem)
    stem = re.sub(r"\s+", " ", stem)
    stem = stem.strip(" ." + sep)
    if not stem:
        return ""
    head = stem.split(".")[0].strip().upper()
    if head in _RESERVED:
        stem = "_" + stem
    return stem


def length_budget(folder: str, ext: str, max_length: int) -> int:
    """Longest stem that keeps the full path within MAX_PATH and the name within 255 characters,
    leaving room for a collision suffix."""
    by_path = WINDOWS_MAX_PATH - len(folder) - 1 - len(ext) - SUFFIX_RESERVE
    by_component = MAX_COMPONENT - len(ext) - SUFFIX_RESERVE
    return min(max_length, by_path, by_component)


def render_fitting(template: str, parts: NameParts, *, sep: str, case: str, budget: int) -> str:
    """Render, then drop trailing words (description first) until the stem fits ``budget``."""
    stem = render(template, parts, sep=sep, case=case)
    if len(stem) <= budget:
        return stem
    for name in _TRIM_ORDER:
        words = _words(getattr(parts, name) or "")
        for keep in range(len(words) - 1, -1, -1):
            parts.trims[name] = keep
            stem = render(template, parts, sep=sep, case=case)
            if len(stem) <= budget:
                return stem
    return finalize_stem(stem[:max(0, budget)], sep)


def split_manual(name: str, ext: str) -> str:
    """Stem of a user-typed filename. The original extension is kept; typing a different image
    extension is refused because it would misrepresent the file's encoding."""
    name = unicodedata.normalize("NFKC", name).strip()
    if ext and name.casefold().endswith(ext.casefold()):
        name = name[:-len(ext)]
    else:
        tail = re.search(r"\.([A-Za-z0-9]{2,5})$", name)
        if tail and tail.group(1).lower() in _IMAGE_EXTS:
            raise TemplateError(f"Keep the original extension {ext or '(none)'}; copies are never re-encoded")
    return name


_IMAGE_EXTS = {"jpg", "jpeg", "jpe", "jfif", "png", "gif", "bmp", "tif", "tiff", "webp", "heic", "heif", "avif",
               "dng", "cr2", "cr3", "nef", "arw", "orf", "rw2", "raf", "pef", "srw", "ico", "jxl"}
