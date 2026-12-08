"""HTTP API contract (lead-owned). Frontend types in frontend/src/api/types.ts mirror this.

All endpoints are under ``/api``. JSON field names are snake_case. Timestamps ISO-8601.
Changing a model here requires updating docs/API.md and frontend/src/api/types.ts.

Score semantics (R-F4, R-E4):
- ``*_similarity`` / ``semantic_score``: raw cosine similarity, NOT a probability.
- ``*_confidence`` / ``origin_score``: heuristic 0..1 confidence, uncalibrated.
- ``quality_score``: 0..100 heuristic.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

JobState = Literal["queued", "running", "paused", "cancelling", "cancelled", "completed", "failed", "interrupted"]
Origin = Literal["user", "uncertain", "system", "unknown"]
DupStatus = Literal["unique", "duplicate", "any", "in_group", "exact_dup", "visual_dup"]


# ---------- system / settings ----------
class GpuInfo(BaseModel):
    name: Optional[str] = None
    vram_total_mb: Optional[int] = None
    vram_used_mb: Optional[int] = None
    utilization_pct: Optional[float] = None
    driver: Optional[str] = None
    cuda_available: bool = False
    torch_version: Optional[str] = None


class SystemMetrics(BaseModel):
    cpu_pct: float
    cpu_count: int
    ram_total_mb: int
    ram_used_mb: int
    process_rss_mb: int
    disk_read_mb_s: float
    disk_write_mb_s: float
    gpu: GpuInfo
    images_per_sec: float = 0.0       # current running job throughput
    active_job_id: Optional[int] = None
    loaded_models: list[str] = []


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    data_dir: str
    db_path: str


# ---------- dashboard ----------
class Stats(BaseModel):
    sources: int
    files_discovered: int            # all indexed files (incl. excluded)
    files_included: int              # not excluded
    unique_contents: int             # distinct BLAKE3 among included files
    exact_duplicate_files: int       # included files beyond the first per content
    visual_groups_confirmed: int
    visual_groups_uncertain: int
    excluded_files: int
    excluded_dirs: int
    uncertain_origin: int
    corrupt_files: int
    errors: int
    total_bytes: int
    recoverable_bytes_exact: int     # bytes of redundant byte-identical copies
    recoverable_bytes_visual: int    # bytes of non-recommended members of confirmed visual groups
    formats: dict[str, int] = {}
    ai_done: int = 0
    ai_pending: int = 0
    last_scan_at: Optional[str] = None


# ---------- sources ----------
class SourceIn(BaseModel):
    path: str
    label: Optional[str] = None


class SourcePatch(BaseModel):
    label: Optional[str] = None
    enabled: Optional[bool] = None
    drive_type: Optional[Literal["ssd", "hdd", "removable", "network", "unknown"]] = None


class Source(BaseModel):
    id: int
    path: str
    label: Optional[str]
    kind: str
    drive_type: str
    enabled: bool
    status: str                       # idle|scanning|offline|error
    online: bool
    created_at: str
    last_scan_at: Optional[str]
    file_count: int
    total_bytes: int
    drive_letter: Optional[str] = None
    volume_label: Optional[str] = None
    volume_serial: Optional[str] = None


class SourceBatchIn(BaseModel):
    paths: list[str]
    confirm_drive: bool = False


class SourceBatchOut(BaseModel):
    added: list["Source"]
    rejected: list[dict[str, str]]
    absorbed: list[dict[str, int]]


class FsEntry(BaseModel):
    name: str
    path: str
    kind: Literal["drive", "dir"]
    free_bytes: Optional[int] = None
    total_bytes: Optional[int] = None


class FsBrowse(BaseModel):
    path: Optional[str]               # None => list of drives
    parent: Optional[str]
    entries: list[FsEntry]


# ---------- jobs ----------
class ScanRequest(BaseModel):
    source_ids: Optional[list[int]] = None   # None => all enabled sources
    mode: Literal["incremental", "full"] = "incremental"
    run_dedup: Optional[bool] = None         # chain dedup after scan (None: prefs.auto_detect_duplicates)
    run_ai: Optional[bool] = None            # chain AI analysis after dedup (None: prefs.auto_classify)
    allow_cloud_downloads: bool = False


class Job(BaseModel):
    id: int
    kind: str
    state: JobState
    stage: Optional[str]
    progress_done: int
    progress_total: Optional[int]
    bytes_done: int
    rate: Optional[float]
    eta_seconds: Optional[float]
    error_count: int
    message: Optional[str]
    params: dict[str, Any] = {}
    created_at: str
    started_at: Optional[str]
    finished_at: Optional[str]


class JobError(BaseModel):
    id: int
    job_id: int
    path: Optional[str]
    stage: Optional[str]
    error: str
    created_at: str


# ---------- images ----------
class ImageQuery(BaseModel):
    """Combined filter. Fields are ANDed. *_any = OR, *_all = AND, *_none = NOT."""
    text: Optional[str] = None                 # filename/path substring (case-insensitive)
    semantic: Optional[str] = None             # natural-language query (phase 3)
    similar_to_content_id: Optional[int] = None
    source_ids: Optional[list[int]] = None
    path_prefix: Optional[str] = None
    formats: Optional[list[str]] = None
    date_from: Optional[str] = None            # applies to capture_time, falling back to file mtime
    date_to: Optional[str] = None
    min_width: Optional[int] = None
    min_height: Optional[int] = None
    max_width: Optional[int] = None
    max_height: Optional[int] = None
    min_quality: Optional[float] = None
    people_min: Optional[int] = None
    people_max: Optional[int] = None
    origin: Optional[list[Origin]] = None      # default: ['user','uncertain','unknown']
    min_origin_score: Optional[float] = None
    include_excluded: bool = False
    excluded_only: bool = False
    dup_status: DupStatus = "any"
    categories_all: Optional[list[int]] = None
    categories_any: Optional[list[int]] = None
    categories_none: Optional[list[int]] = None
    face_cluster_ids: Optional[list[int]] = None
    decode_status: Optional[list[str]] = None
    sort: Literal["capture_desc", "capture_asc", "size_desc", "size_asc", "name_asc", "quality_desc",
                  "resolution_desc", "relevance", "added_desc"] = "capture_desc"
    offset: int = 0
    limit: int = Field(200, le=1000)


class ImageItem(BaseModel):
    """One unique content (= one gallery tile). ``file_id``/``path`` = representative file."""
    content_id: int
    file_id: int
    path: str
    name: str
    format: Optional[str]
    width: Optional[int]
    height: Optional[int]
    size: int
    capture_time: Optional[str]
    mtime: Optional[str]
    file_count: int                     # number of byte-identical files
    quality_score: Optional[float]
    origin: Origin
    origin_score: Optional[float]
    excluded: bool
    dup_group_id: Optional[int]
    dup_role: Optional[str]
    people_count: Optional[int]
    category_ids: list[int] = []
    thumb_url: str                      # /api/thumbs/{content_id}
    semantic_score: Optional[float] = None  # cosine similarity, not a probability


class ImagePage(BaseModel):
    items: list[ImageItem]
    total: int
    offset: int
    limit: int


class FileRecord(BaseModel):
    id: int
    source_id: int
    path: str
    name: str
    ext: Optional[str]
    size: int
    mtime: Optional[str]
    detected_format: Optional[str]
    ext_mismatch: bool
    status: str
    error: Optional[str]
    origin: Origin
    origin_score: Optional[float]
    origin_reasons: list[dict[str, Any]] = []
    excluded: bool
    exclusion_rule: Optional[str]
    override: Optional[str]


class CategoryAssignment(BaseModel):
    category_id: int
    name: str
    score: Optional[float]
    source: str
    state: str


class ImageDetail(BaseModel):
    content_id: int
    blake3: str
    format: Optional[str]
    width: Optional[int]
    height: Optional[int]
    mode: Optional[str]
    bit_depth: Optional[int]
    size: int
    decode_status: str
    decode_error: Optional[str]
    capture_time: Optional[str]
    camera_make: Optional[str]
    camera_model: Optional[str]
    lens: Optional[str]
    gps_lat: Optional[float]
    gps_lon: Optional[float]
    software: Optional[str]
    exif: dict[str, Any] = {}
    quality_score: Optional[float]
    sharpness: Optional[float]
    noise: Optional[float]
    jpeg_quality_est: Optional[int]
    upscale_score: Optional[float]
    watermark_score: Optional[float]
    quality: dict[str, Any] = {}
    people_count: Optional[int]
    face_count: Optional[int]
    ai_generated_score: Optional[float]
    files: list[FileRecord]
    categories: list[CategoryAssignment] = []
    dup_group_id: Optional[int] = None
    thumb_url: str
    preview_url: str                    # /api/contents/{id}/preview (JPEG, read-only render)


class OverrideRequest(BaseModel):
    file_ids: list[int]
    action: Optional[Literal["include", "exclude"]]   # None clears the override


# ---------- exclusions / rules ----------
class Rule(BaseModel):
    id: str
    kind: Literal["dir_name", "path_glob", "path_regex", "name_regex", "ext", "min_dimension"]
    pattern: str
    action: Literal["prune", "exclude", "uncertain", "include", "boost", "penalize"]
    weight: float = 0
    description: str
    builtin: bool = False
    enabled: bool = True


class RuleIn(BaseModel):
    kind: Literal["dir_name", "path_glob", "path_regex", "name_regex", "ext", "min_dimension"]
    pattern: str
    action: Literal["prune", "exclude", "uncertain", "include", "boost", "penalize"]
    weight: float = 0
    description: str


class RulePatch(BaseModel):
    enabled: Optional[bool] = None
    pattern: Optional[str] = None
    weight: Optional[float] = None
    description: Optional[str] = None


class FolderOverride(BaseModel):
    id: int
    path: str
    action: Literal["include", "exclude"]
    note: Optional[str]
    created_at: str


class FolderOverrideIn(BaseModel):
    path: str
    action: Literal["include", "exclude"]
    note: Optional[str] = None


class ExcludedDir(BaseModel):
    id: int
    source_id: Optional[int]
    path: str
    rule_id: str
    reason: str
    created_at: str


class RuleTestResult(BaseModel):
    path: str
    pruned: bool
    excluded: bool
    origin: Origin
    origin_score: float
    reasons: list[dict[str, Any]]


# ---------- duplicates ----------
class DupMember(BaseModel):
    content_id: int
    relation: str                       # anchor|exact|visually_identical|recompressed|resized|format_converted|cropped|edited|upscaled|similar
    similarity: Optional[float]
    role: str                           # keep|duplicate|variant|candidate
    recommended: bool
    user_keep: Optional[bool]
    format: Optional[str]
    width: Optional[int]
    height: Optional[int]
    size: int
    quality_score: Optional[float]
    sharpness: Optional[float]
    jpeg_quality_est: Optional[int]
    upscale_score: Optional[float]
    watermark_score: Optional[float]
    capture_time: Optional[str]
    camera_model: Optional[str]
    has_exif: bool
    files: list[FileRecord]
    thumb_url: str
    preview_url: str
    # archival/derivative classification (heuristic confidence, uncalibrated)
    classification: Optional[str] = None      # archival_master|compressed_derivative|web_optimized_derivative|
                                              # resized_derivative|upscaled_derivative|exact_duplicate|
                                              # meaningful_variant|uncertain_match
    classification_confidence: Optional[float] = None
    classification_reasons: list[str] = []
    redundant: bool = False                   # may be excluded from the archive after review
    protected: bool = False                   # active website/project asset: never auto-excluded or removal-planned
    protected_reason: Optional[str] = None


class DupGroup(BaseModel):
    id: int
    kind: Literal["exact", "visual"]
    status: Literal["confirmed", "uncertain", "reviewed", "dismissed"]
    confidence: float
    recommended_content_id: Optional[int]
    recommendation: dict[str, Any] = {}  # {reasons:[str], confident:bool, scores:{id:score}}
    member_count: int
    file_count: int
    recoverable_bytes: int
    members: list[DupMember] = []        # filled on detail endpoint (and list endpoint when ?expand=1)


class DupGroupPage(BaseModel):
    items: list[DupGroup]
    total: int
    offset: int
    limit: int


class DupDecision(BaseModel):
    action: Literal["accept", "override", "dismiss", "reset"]
    keep_content_ids: Optional[list[int]] = None  # required for 'override'


class BulkReviewRequest(BaseModel):
    """Exclude high-confidence redundant derivatives from the consolidated ARCHIVE (export only).
    Never removes, moves or modifies source files."""
    min_confidence: Optional[float] = None    # default: settings prefs.bulk_review_min_confidence
    classes: Optional[list[str]] = None       # default: settings prefs.bulk_review_classes
    include_protected: Optional[bool] = None  # default: prefs.bulk_review_include_protected (True). Protection always blocks removal planning.


class BulkReviewItem(BaseModel):
    content_id: int
    classification: str
    confidence: float
    size: int
    width: Optional[int]
    height: Optional[int]
    format: Optional[str]
    path: Optional[str]
    protected: bool
    thumb_url: str


class BulkReviewGroup(BaseModel):
    group_id: int
    master_content_id: int
    master_path: Optional[str]
    master_thumb_url: str
    keep_content_ids: list[int]
    exclude: list[BulkReviewItem]
    bytes: int


class BulkReviewPreview(BaseModel):
    token: str                                # must be echoed back to apply exactly this preview
    min_confidence: float
    classes: list[str]
    include_protected: bool
    groups: list[BulkReviewGroup]
    total_groups: int
    total_items: int
    total_bytes: int
    skipped_protected: int
    skipped_low_confidence: int
    skipped_uncertain_groups: int
    skipped_stale_groups: int = 0             # confirmed by an older analysis; re-analyze duplicates first


class BulkReviewApply(BulkReviewRequest):
    token: str
    confirm: bool = False


class BulkReviewResult(BaseModel):
    batch_id: str
    groups_updated: int
    items_excluded: int
    bytes: int


class DupSummary(BaseModel):
    exact_groups: int
    exact_redundant_files: int
    visual_confirmed: int
    visual_uncertain: int
    reviewed: int
    dismissed: int
    recoverable_bytes_exact: int
    recoverable_bytes_visual: int


# ---------- export / consolidation ----------
NamingTemplate = Literal["original", "description", "date_description", "category_description",
                         "date_category_description", "person_description", "custom"]


class NamingOptions(BaseModel):
    """Intelligent file naming for destination copies (sources are never renamed).
    Template fields: {date} {year} {month} {category} {description} {person} {original_name}
    {sequence} {short_hash} {text}. Separators (- _ space) between fields become ``separator``;
    empty fields collapse."""
    enabled: bool = False
    mode: Literal["fast", "detailed"] = "fast"
    template: NamingTemplate = "date_description"
    custom_template: Optional[str] = Field(None, max_length=200)
    separator: Literal["-", "_", " "] = "-"
    case: Literal["lower", "title", "sentence", "keep"] = "lower"
    max_length: int = Field(80, ge=16, le=200)            # stem length, before the extension
    max_words: int = Field(6, ge=1, le=16)                # description words
    sequence: Literal["collisions", "always"] = "collisions"
    collision_suffix: Literal["number", "hash"] = "number"
    keep_original_name: bool = False                      # append the original stem


class ExportRequest(BaseModel):
    dest_root: str
    layout: Literal["category", "date", "person", "original", "custom", "organized", "ai_organized"] = "date"   # organized: v0.4.0 primary category -> folder
    template: Optional[str] = None       # for 'custom', e.g. "{year}/{month:02}/{category}/{name}"
    filter: ImageQuery = ImageQuery()
    include_uncertain_duplicates: bool = True   # keep all members of non-confirmed groups
    dry_run: bool = True
    naming: Optional[NamingOptions] = None      # None/disabled = keep original filenames


class ExportItem(BaseModel):
    id: int
    content_id: int
    file_id: int
    src_path: str
    dest_path: str
    size: int
    status: str
    note: Optional[str]
    error: Optional[str]


class Export(BaseModel):
    id: int
    job_id: Optional[int]
    dest_root: str
    layout: str
    template: Optional[str]
    dry_run: bool
    state: str
    manifest_path: Optional[str]
    files_planned: int
    files_copied: int
    files_verified: int
    bytes_planned: int
    conflicts: int
    errors: int
    dest_free_bytes: Optional[int]
    created_at: str
    finished_at: Optional[str]
    tree_preview: list[dict[str, Any]] = []   # [{path, count, bytes}] top directories
    naming: Optional[NamingOptions] = None
    naming_stats: Optional[dict[str, Any]] = None


class NamingItem(BaseModel):
    """One planned destination copy, original vs proposed filename."""
    id: int
    content_id: int
    src_path: str
    original_name: str                 # source file name (never changed)
    base_name: str                     # name the layout planned (restore target)
    desired_name: str                  # proposed name before collision suffixes
    dest_name: str                     # final proposed filename
    dest_folder: str
    dest_path: str
    name_mode: Literal["auto", "manual", "original"]
    name_source: str                   # original|generated|manual|fallback|pending
    description: Optional[str] = None
    ocr_text: Optional[str] = None
    collision: bool = False
    status: str


class NamingSummary(BaseModel):
    export_id: int
    editable: bool
    naming: NamingOptions
    stats: Optional[dict[str, Any]] = None
    job_id: Optional[int] = None
    items: int = 0
    generated: int = 0
    manual: int = 0
    original: int = 0
    fallback: int = 0
    pending: int = 0
    collisions: int = 0


class NamingItemPatch(BaseModel):
    mode: Literal["auto", "manual", "original"]
    name: Optional[str] = Field(None, max_length=255)   # required for 'manual'; extension is kept


class NamingGenerate(BaseModel):
    force: bool = False                      # ignore cached captions (bulk regeneration)
    item_ids: Optional[list[int]] = None     # only these items (default: all planned)


class QuarantinePlan(BaseModel):
    """Dry-run only (S-12): what *would* be moved, never executed in MVP."""
    generated_at: str
    groups: int
    files: int
    bytes: int
    manifest_path: str
    protected_skipped: int = 0               # active website/project assets never listed


# ---------- categories / AI / people ----------
class Category(BaseModel):
    id: int
    name: str
    kind: str
    prompts: list[str]
    threshold: float
    color: Optional[str]
    enabled: bool
    image_count: int = 0


class CategoryIn(BaseModel):
    name: str
    prompts: list[str] = []
    threshold: float = 0.5
    color: Optional[str] = None


class CategoryPatch(BaseModel):
    name: Optional[str] = None
    prompts: Optional[list[str]] = None
    threshold: Optional[float] = None
    color: Optional[str] = None
    enabled: Optional[bool] = None


class BulkCategoryRequest(BaseModel):
    content_ids: list[int]
    category_id: int
    action: Literal["add", "remove", "confirm", "reject"]


class AiStatus(BaseModel):
    device: str                         # 'cuda' | 'cpu'
    model: str
    model_loaded: bool
    embedded: int
    pending: int
    faces_detected: int
    face_clusters: int
    fp16: bool
    batch_size: int


class SemanticHit(BaseModel):
    content_id: int
    semantic_score: float               # cosine similarity, NOT a probability


class FaceCluster(BaseModel):
    id: int
    name: Optional[str]
    face_count: int
    image_count: int
    cover_face_id: Optional[int]
    cover_url: Optional[str]            # /api/faces/{face_id}/crop


class Face(BaseModel):
    id: int
    content_id: int
    bbox: list[float]
    score: float
    cluster_id: Optional[int]
    crop_url: str


class ActivityEntry(BaseModel):
    id: int
    ts: str
    level: str
    component: str
    message: str
    data: Optional[dict[str, Any]] = None


# ---------- maintenance ----------
class ResetRequest(BaseModel):
    """Full library reset. Source images, export destinations and AI models are never touched."""
    confirm: str                       # must be exactly "RESET"
    keep_settings: bool = True
    keep_manifests: bool = True
    keep_export_folders: bool = True
    backup: bool = True
