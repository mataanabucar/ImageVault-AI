"""Application configuration (lead-owned).

All runtime paths derive from ``data_dir``. The data dir must live on an SSD and is
always treated as a forbidden scan location (see safety.py).
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


@dataclass
class ResourceLimits:
    gpu_memory_budget_gb: float = 5.0
    ram_budget_gb: float = 6.0
    ai_batch_size: int = 32
    ai_max_batch_size: int = 64
    use_fp16: bool = True
    cpu_workers: int = max(2, min(8, (os.cpu_count() or 4) - 2))
    hdd_scan_workers: int = 1          # per mechanical drive
    ssd_scan_workers: int = 4
    allow_gpu: bool = True
    scan_cpu_slots: int = 0            # 0 = auto: cpu_workers, capped by CPU count and the scanner RAM budget
    scan_cpu_processes: bool = True    # process buffered images outside the scanner's GIL


@dataclass
class ProcessingPrefs:
    thumbnail_size: int = 384          # longest edge, WebP
    thumbnail_quality: int = 82
    min_image_dimension: int = 16      # below this => likely icon/asset (penalized, not dropped)
    hash_chunk_bytes: int = 4 * 1024 * 1024
    max_decode_pixels: int = 200_000_000
    read_retry_limit: int = 1          # S-14: no aggressive retries
    use_exiftool_if_available: bool = True
    dedup_phash_radius: int = 12
    dedup_pdq_radius: int = 70
    dedup_profile: str = "balanced"    # conservative|balanced|aggressive (dedup.profiles)
    classification_model: str = "google/siglip2-base-patch16-224"
    face_grouping_enabled: bool = False
    face_detection_max_side: int = 1024   # faces: decode sources up to this size (thumbnail size = thumbnails only)
    performance_profile: str = "balanced"  # low_resource|balanced|max_performance|max_accuracy|custom (performance.py)
    inference_runtime: str = "pytorch"     # stable default; alternatives are benchmarked, not adopted (docs)
    caption_model: str = "florence-community/Florence-2-base"
    caption_beams: int = 3                 # 1 = greedy: 38 % faster, slightly more hallucinated objects (eval_captions)
    # Automatic workflow after each scan (never approves duplicates or runs a copy)
    auto_detect_duplicates: bool = True
    auto_classify: bool = False
    # Bulk review of redundant derivatives (archive exclusion only; never source removal)
    bulk_review_min_confidence: float = 0.9
    bulk_review_classes: str = ("compressed_derivative,web_optimized_derivative,resized_derivative,"
                                "upscaled_derivative,exact_duplicate,equivalent_quality_duplicate")
    bulk_review_include_protected: bool = True   # archive exclusion is harmless; protected assets are never removal-planned
    # --- v0.3.0 AI (Codex A) ---
    ai_mode: str = "balanced"              # fast|balanced|advanced (see docs/CONTRACT-v0.3.0.md)
    ocr_enabled: bool = True               # OCR text-like images (documents/screenshots/logos) for search + names
    ocr_all_images: bool = False           # advanced: OCR every image, not only text-like ones
    captions_for_search: bool = False      # caption images in the workflow so captions become searchable
    ambiguity_margin: float = 0.05         # advanced mode: re-check images whose top category scores are this close
    use_path_context: bool = True          # folder / filename keywords as weak category evidence
    face_multiscale: bool = True           # second, tiled/upscaled face pass for small faces
    # --- v0.3.0 workflow (Codex B) ---
    workflow_scan: bool = True
    workflow_dedup: bool = True            # mirrors auto_detect_duplicates (kept for compatibility)
    workflow_classify: bool = False        # mirrors auto_classify
    workflow_faces: bool = False
    workflow_ocr: bool = False
    workflow_captions: bool = False
    workflow_index: bool = True
    backup_keep: int = 10                  # automatic backups kept per library (manual backups are never pruned)


@dataclass
class Settings:
    # data_dir = the ACTIVE LIBRARY folder (db, thumbs, manifests, logs, backups).
    # app_dir  = the app home (libraries.json, libraries/<id>/, shared models/). The legacy library IS app_dir
    #            itself (library id "default"), so existing installs are never moved.
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("IMAGEVAULT_DATA_DIR", DEFAULT_DATA_DIR)))
    app_dir: Path | None = None            # None -> same as data_dir (tests / single-library)
    models_root: Path | None = None        # None -> app_dir / "models"; set from IMAGEVAULT_MODELS_DIR (dev: shared, read-only)
    host: str = "127.0.0.1"           # local only; never bind 0.0.0.0 by default
    port: int = int(os.environ.get("IMAGEVAULT_PORT", "8765"))
    limits: ResourceLimits = field(default_factory=ResourceLimits)
    prefs: ProcessingPrefs = field(default_factory=ProcessingPrefs)
    theme: str = "dark"

    def __post_init__(self) -> None:
        # Canonical long-form path (expands 8.3 short names like ICEBER~1). Handle-based safety
        # checks compare against GetFinalPathNameByHandle output, which is always long-form.
        self.data_dir = Path(os.path.realpath(os.path.abspath(self.data_dir)))
        self.app_dir = Path(os.path.realpath(os.path.abspath(self.app_dir))) if self.app_dir else self.data_dir
        if self.models_root:
            self.models_root = Path(os.path.realpath(os.path.abspath(self.models_root)))

    @property
    def models_shared_readonly(self) -> bool:
        """True when models come from IMAGEVAULT_MODELS_DIR (dev worktree sharing the live models):
        model removal must be refused. Downloads (additive) are still allowed."""
        return self.models_root is not None

    @property
    def backups_dir(self) -> Path:
        return self.data_dir / "backups"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "imagevault.db"

    @property
    def thumbs_dir(self) -> Path:
        return self.data_dir / "thumbs"

    @property
    def models_dir(self) -> Path:
        return self.models_root or (self.app_dir / "models")

    @property
    def manifests_dir(self) -> Path:
        return self.data_dir / "manifests"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.thumbs_dir, self.models_dir, self.manifests_dir, self.logs_dir, self.backups_dir):
            p.mkdir(parents=True, exist_ok=True)

    def to_public_dict(self) -> dict:
        d = {"data_dir": str(self.data_dir), "app_dir": str(self.app_dir), "models_dir": str(self.models_dir), "host": self.host, "port": self.port, "theme": self.theme,
             "limits": asdict(self.limits), "prefs": asdict(self.prefs)}
        return d

    def apply_update(self, patch: dict) -> None:
        """Apply a partial update from the API (limits/prefs/theme only)."""
        for section in ("limits", "prefs"):
            if section in patch and isinstance(patch[section], dict):
                obj = getattr(self, section)
                for k, v in patch[section].items():
                    if hasattr(obj, k):
                        cur = getattr(obj, k)
                        setattr(obj, k, type(cur)(v) if cur is not None else v)
        if "theme" in patch and patch["theme"] in ("dark", "light"):
            self.theme = patch["theme"]

    def dump(self) -> str:
        return json.dumps(self.to_public_dict())


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        env_models = os.environ.get("IMAGEVAULT_MODELS_DIR")
        _settings = Settings(models_root=Path(env_models) if env_models else None)
    return _settings


def set_settings(s: Settings) -> None:
    """Used by tests to point the app at a temp data dir."""
    global _settings
    _settings = s
