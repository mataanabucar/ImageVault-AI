export type HardReason = string | { rule?: string; detail?: string; reason?: string };
// Mirrors backend/imagevault/api/schemas.py. Keep in sync.
export type JobState = "queued" | "running" | "paused" | "cancelling" | "cancelled" | "completed" | "failed" | "interrupted";
export type Origin = "user" | "uncertain" | "system" | "unknown";
export type DupStatus = "unique" | "duplicate" | "any" | "in_group" | "exact_dup" | "visual_dup";
export type SortKey = "capture_desc" | "capture_asc" | "size_desc" | "size_asc" | "name_asc" | "quality_desc" | "resolution_desc" | "relevance" | "added_desc";
export type DriveType = "ssd" | "hdd" | "removable" | "network" | "unknown";
export type RuleKind = "dir_name" | "path_glob" | "path_regex" | "name_regex" | "ext" | "min_dimension";
export type RuleAction = "prune" | "exclude" | "uncertain" | "include" | "boost" | "penalize";

export interface GpuInfo {
  name: string | null; vram_total_mb: number | null; vram_used_mb: number | null; utilization_pct: number | null;
  driver: string | null; cuda_available: boolean; torch_version: string | null;
}
export interface SystemMetrics {
  cpu_pct: number; cpu_count: number; ram_total_mb: number; ram_used_mb: number; process_rss_mb: number;
  disk_read_mb_s: number; disk_write_mb_s: number; gpu: GpuInfo; images_per_sec: number;
  active_job_id: number | null; loaded_models: string[];
}
export interface Health { status: "ok"; version: string; data_dir: string; db_path: string }
export interface Stats {
  sources: number; files_discovered: number; files_included: number; unique_contents: number;
  exact_duplicate_files: number; visual_groups_confirmed: number; visual_groups_uncertain: number;
  excluded_files: number; excluded_dirs: number; uncertain_origin: number; corrupt_files: number; errors: number;
  total_bytes: number; recoverable_bytes_exact: number; recoverable_bytes_visual: number;
  formats: Record<string, number>; ai_done: number; ai_pending: number; last_scan_at: string | null;
}
export interface SourceIn { path: string; label?: string | null }
export interface SourcePatch { label?: string | null; enabled?: boolean; drive_type?: DriveType }
export interface Source {
  id: number; path: string; label: string | null; kind: string; drive_type: string; enabled: boolean;
  status: string; online: boolean; created_at: string; last_scan_at: string | null; file_count: number; total_bytes: number;
  drive_letter?: string | null; volume_label?: string | null; volume_serial?: string | null;
}
export interface FsEntry { name: string; path: string; kind: "drive" | "dir"; free_bytes: number | null; total_bytes: number | null }
export interface FsBrowse { path: string | null; parent: string | null; entries: FsEntry[] }
export interface ScanRequest { source_ids?: number[] | null; mode?: "incremental" | "full"; run_dedup?: boolean; run_ai?: boolean; allow_cloud_downloads?: boolean }
export interface Job {
  id: number; kind: string; state: JobState; stage: string | null; progress_done: number; progress_total: number | null;
  bytes_done: number; rate: number | null; eta_seconds: number | null; error_count: number; message: string | null;
  params: Record<string, unknown>; created_at: string; started_at: string | null; finished_at: string | null;
}
export interface JobError { id: number; job_id: number; path: string | null; stage: string | null; error: string; created_at: string }

export interface ImageQuery {
  text?: string | null; semantic?: string | null; similar_to_content_id?: number | null;
  source_ids?: number[] | null; path_prefix?: string | null; formats?: string[] | null;
  date_from?: string | null; date_to?: string | null;
  min_width?: number | null; min_height?: number | null; max_width?: number | null; max_height?: number | null;
  min_quality?: number | null; people_min?: number | null; people_max?: number | null;
  origin?: Origin[] | null; min_origin_score?: number | null;
  include_excluded?: boolean; excluded_only?: boolean; dup_status?: DupStatus;
  categories_all?: number[] | null; categories_any?: number[] | null; categories_none?: number[] | null;
  face_cluster_ids?: number[] | null; decode_status?: string[] | null; garment_types?: string[] | null; photo_attributes?: string[] | null;
  sort?: SortKey; offset?: number; limit?: number;
}
export interface ImageItem {
  content_id: number; file_id: number; path: string; name: string; format: string | null;
  width: number | null; height: number | null; size: number; capture_time: string | null; mtime: string | null;
  file_count: number; quality_score: number | null; origin: Origin; origin_score: number | null; excluded: boolean;
  dup_group_id: number | null; dup_role: string | null; people_count: number | null; category_ids: number[];
  thumb_url: string; semantic_score?: number | null;
}
export interface ImagePage { items: ImageItem[]; total: number; offset: number; limit: number }
export interface FileRecord {
  id: number; source_id: number; path: string; name: string; ext: string | null; size: number; mtime: string | null;
  detected_format: string | null; ext_mismatch: boolean; status: string; error: string | null; origin: Origin;
  origin_score: number | null; origin_reasons: Record<string, unknown>[]; excluded: boolean; exclusion_rule: string | null; override: string | null;
}
export interface CategoryAssignment { category_id: number; name: string; score: number | null; source: string; state: string }
export interface ImageDetail {
  content_id: number; blake3: string; format: string | null; width: number | null; height: number | null;
  mode: string | null; bit_depth: number | null; size: number; decode_status: string; decode_error: string | null;
  capture_time: string | null; camera_make: string | null; camera_model: string | null; lens: string | null;
  gps_lat: number | null; gps_lon: number | null; software: string | null; exif: Record<string, unknown>;
  quality_score: number | null; sharpness: number | null; noise: number | null; jpeg_quality_est: number | null;
  upscale_score: number | null; watermark_score: number | null; quality: Record<string, unknown>;
  people_count: number | null; face_count: number | null; ai_generated_score: number | null;
  files: FileRecord[]; categories: CategoryAssignment[]; dup_group_id: number | null; thumb_url: string; preview_url: string;
}
export interface OverrideRequest { file_ids: number[]; action: "include" | "exclude" | null }

export interface Rule { id: string; kind: RuleKind; pattern: string; action: RuleAction; weight: number; description: string; builtin: boolean; enabled: boolean }
export interface RuleIn { kind: RuleKind; pattern: string; action: RuleAction; weight: number; description: string }
export interface RulePatch { enabled?: boolean; pattern?: string; weight?: number; description?: string }
export interface FolderOverride { id: number; path: string; action: "include" | "exclude"; note: string | null; created_at: string }
export interface FolderOverrideIn { path: string; action: "include" | "exclude"; note?: string | null }
export interface ExcludedDir { id: number; source_id: number | null; path: string; rule_id: string; reason: string; created_at: string }
export interface RuleTestResult { path: string; pruned: boolean; excluded: boolean; origin: Origin; origin_score: number; reasons: Record<string, unknown>[] }

export interface DupMember {
  content_id: number; relation: string; similarity: number | null; role: string; recommended: boolean; user_keep: boolean | null;
  format: string | null; width: number | null; height: number | null; size: number; quality_score: number | null;
  sharpness: number | null; jpeg_quality_est: number | null; upscale_score: number | null; watermark_score: number | null;
  capture_time: string | null; camera_model: string | null; has_exif: boolean; files: FileRecord[]; thumb_url: string; preview_url: string;
  classification?: DerivativeClass | null; classification_confidence?: number | null; classification_reasons?: string[];
  redundant?: boolean; protected?: boolean; protected_reason?: string | null;
}
export type DerivativeClass = "archival_master" | "compressed_derivative" | "web_optimized_derivative" | "resized_derivative"
  | "upscaled_derivative" | "exact_duplicate" | "equivalent_quality_duplicate" | "meaningful_variant" | "uncertain_match";
export type DupDecisionKind = "verified_equivalent" | "verified_higher_fidelity" | "verified_tradeoff" | "meaningful_variation" | "insufficient_evidence";
/** Group recommendation. Identity, variation and quality preference are reported separately (all heuristic). */
export interface DupRecommendation {
  reasons?: string[]; confident?: boolean; scores?: Record<string, number>;
  decision?: DupDecisionKind; explanation?: string; auto_status?: "confirmed" | "uncertain";
  identity_confidence?: number; variation_confidence?: number; quality_gap?: number | null; preference_confidence?: number;
  tie_break?: string | null; equivalent?: number[]; tradeoffs?: Record<string, string[]>; ambiguous?: number[]; profile?: string;
  decision_version?: number;
}
export interface BulkReviewRequest { min_confidence?: number; classes?: string[]; include_protected?: boolean }
export interface BulkReviewItem { content_id: number; classification: DerivativeClass; confidence: number; size: number; width: number | null; height: number | null; format: string | null; path: string | null; protected: boolean; thumb_url: string }
export interface BulkReviewGroup { group_id: number; master_content_id: number; master_path: string | null; master_thumb_url: string; keep_content_ids: number[]; exclude: BulkReviewItem[]; bytes: number }
export interface BulkReviewPreview { token: string; min_confidence: number; classes: string[]; include_protected: boolean; groups: BulkReviewGroup[]; total_groups: number; total_items: number; total_bytes: number; skipped_protected: number; skipped_low_confidence: number; skipped_uncertain_groups: number; skipped_stale_groups?: number }
export interface BulkReviewResult { batch_id: string; groups_updated: number; items_excluded: number; bytes: number }
export interface BulkReviewBatch { batch_id: string; created_at: string; groups: number; items: number; bytes: number; classes: string[]; min_confidence: number | null }
export interface AutoDecideRequest { mode: "recommended" | "one_per_group"; replace_decisions: boolean; replace_manual?: boolean; scope?: Scope | null }
export interface AutoDecidePreview { plan_id?: number | string | null; token: string; scope?: Scope | null; replace_manual?: boolean; mode: string; replace_decisions: boolean; groups: (BulkReviewGroup & { exclude: { content_id: number; classification: string | null; size: number; path: string; thumb_url: string }[] })[]; total_groups: number; total_items: number; total_bytes: number; exact_groups_reset: number; skipped_decided_groups: number; skipped_no_master: number; decided_groups: number }
export interface AutoDecideResult { batch_id: string; plan_id?: number | null; groups_updated: number; items_excluded: number; bytes: number }
export interface DupGroup {
  id: number; kind: "exact" | "visual"; status: "confirmed" | "uncertain" | "reviewed" | "dismissed"; confidence: number;
  recommended_content_id: number | null; recommendation: DupRecommendation;
  member_count: number; file_count: number; recoverable_bytes: number; members: DupMember[];
}
export interface DupGroupPage { items: DupGroup[]; total: number; offset: number; limit: number }
export interface DupDecision { action: "accept" | "override" | "dismiss" | "reset"; keep_content_ids?: number[] | null }
export interface DupSummary {
  exact_groups: number; exact_redundant_files: number; visual_confirmed: number; visual_uncertain: number;
  reviewed: number; dismissed: number; recoverable_bytes_exact: number; recoverable_bytes_visual: number;
}

export type ExportLayout = "category" | "date" | "person" | "original" | "custom" | "organized";
export type NamingTemplate = "original" | "description" | "date_description" | "category_description"
  | "date_category_description" | "person_description" | "custom";
export interface NamingOptions {
  enabled: boolean; mode: "fast" | "detailed"; template: NamingTemplate; custom_template?: string | null;
  separator: "-" | "_" | " "; case: "lower" | "title" | "sentence" | "keep"; max_length: number; max_words: number;
  sequence: "collisions" | "always"; collision_suffix: "number" | "hash"; keep_original_name: boolean;
}
export interface NamingStats {
  job_id?: number | null; state?: string; mode?: string; images?: number; cached?: number; generated?: number; failed?: number;
  ocr?: number; concepts?: boolean; model?: string | null; device?: string | null; fp16?: boolean | null; batch_size?: number | null;
  model_error?: string | null; error?: string | null; seconds?: number; images_per_second?: number | null; finished_at?: string;
}
export interface NamingSummary {
  export_id: number; editable: boolean; naming: NamingOptions; stats: NamingStats | null; job_id: number | null;
  items: number; generated: number; manual: number; original: number; fallback: number; pending: number; collisions: number;
}
export type NameSource = "original" | "generated" | "manual" | "fallback" | "pending";
export interface NamingItem {
  id: number; content_id: number; src_path: string; original_name: string; base_name: string; desired_name: string;
  dest_name: string; dest_folder: string; dest_path: string; name_mode: "auto" | "manual" | "original";
  name_source: NameSource; description: string | null; ocr_text: string | null; collision: boolean; status: string;
}
export interface ExportRequest {
  dest_root: string; layout: ExportLayout; template?: string | null; filter: ImageQuery;
  include_uncertain_duplicates: boolean; dry_run: boolean; naming?: NamingOptions | null; scope?: Scope | null;
}
export interface ExportItem {
  id: number; content_id: number; file_id: number; src_path: string; dest_path: string; size: number;
  status: string; note: string | null; error: string | null;
}
export interface Export {
  id: number; job_id: number | null; dest_root: string; layout: string; template: string | null; dry_run: boolean; state: string;
  manifest_path: string | null; files_planned: number; files_copied: number; files_verified: number; bytes_planned: number;
  conflicts: number; errors: number; dest_free_bytes: number | null; created_at: string; finished_at: string | null;
  tree_preview: { path: string; count: number; bytes: number }[];
  naming?: NamingOptions | null; naming_stats?: NamingStats | null; error?: string | null; message?: string | null;
  scope?: Scope | null; plan_error?: PlanError | null;
}
export interface PlanError { stage: "naming" | "export"; message: string }
export interface QuarantinePlan { generated_at: string; groups: number; files: number; bytes: number; manifest_path: string; protected_skipped?: number }




export interface BulkCategoryRequest { content_ids: number[]; category_id: number; action: "add" | "remove" | "confirm" | "reject" }
export interface AiStatus {
  device: string; model: string; model_loaded: boolean; embedded: number; pending: number; faces_detected: number;
  face_clusters: number; fp16: boolean; batch_size: number;
}
export interface FaceCluster { id: number; name: string | null; face_count: number; image_count: number; cover_face_id: number | null; cover_url: string | null }
export interface Face { id: number; content_id: number; bbox: number[]; score: number; cluster_id: number | null; crop_url: string; ignored?: boolean }
export interface ActivityEntry { id: number; ts: string; level: string; component: string; message: string; data?: Record<string, unknown> | null }

/** Settings.to_public_dict() â€” free-form key/value map. */
export type SettingsMap = Record<string, unknown>;

export interface PickFoldersRequest { multiple?: boolean; initial?: string | null }
export interface PickFoldersResponse { paths: string[]; cancelled: boolean }
export interface SourceBatchRequest { paths: string[]; confirm_drive?: boolean }
export interface SourceBatchResponse {
  added: Source[]; rejected: { path: string; reason: string }[]; absorbed: { child_id: number; into_id: number }[];
}

export interface ResetPreview {
  sources: number; files: number; images: number; duplicate_groups: number; reviewed_groups: number; categories_custom: number;
  people_named: number; exports: number; jobs: number; thumbnails: number; thumbnail_bytes: number; manifests: number;
  manifest_bytes: number; export_folders: string[]; active_jobs: number; database_bytes: number;
}
export interface ResetRequest { confirm: string; keep_settings: boolean; keep_manifests: boolean; keep_export_folders: boolean; backup: boolean }
export interface ResetResult {
  rows_deleted: Record<string, number>; thumbnails_deleted: number; manifests_deleted: number; skipped: string[];
  backup_path: string | null; reserved_export_roots: string[];
}

export interface PerformanceProfile { id: string; label: string; limits: Record<string, unknown>; prefs: Record<string, unknown> }
export interface HardwareInfo { cpu_threads: number; cpu_cores: number; ram_gb: number; gpu: string | null; vram_gb: number | null; cuda: boolean }
export interface QuickBenchmark { at: string; hardware: HardwareInfo; scan_scaling: { slots: number; images_per_s: number }[]; gpu_batch: { batch: number; images_per_s: number }[] }
export interface ModelInfo { id: string; role: string; stage: number; status: string; license: string; download_gb: number; vram_gb: number; measured: string }
export interface PerformanceOverview {
  hardware: HardwareInfo; active_profile: string; profiles: PerformanceProfile[]; benchmark: QuickBenchmark | null;
  recommendation: { profile: string; label: string; reasons: string[]; settings: { limits: Record<string, unknown>; prefs: Record<string, unknown> } };
  models: ModelInfo[];
}
export interface StageMetric { calls: number; busy_s: number; max_ms: number; items: number; bytes: number; ms_per_item: number | null; items_per_busy_s: number | null }
export interface StageSnapshot { elapsed_s: number; stages: Record<string, StageMetric> }

// ---------------- v0.3.0 (docs/CONTRACT-v0.3.0.md) ----------------
export interface Library { id: string; name: string; path: string; legacy: boolean; created_at: string; images: number | null; db_bytes: number }
export interface LibraryList { active: string; libraries: Library[] }
export interface Backup { name: string; kind: "manual" | "pre-migration" | "pre-restore" | "auto"; size_bytes: number; created_at: string; schema_version: number | null }
export interface CrossDupItem { content_id: number; other_library_id: string; other_content_id: number; other_path: string; kind: string; distance: number | null }

export interface AiModel {
  id: string; role: string; stage: string; status: string; installed: boolean; size_bytes: number | null; loaded: boolean;
  active: boolean; removable: boolean; license: string; vram_gb: number | null; measured: string | null;
}
export interface ExplainSignal { kind: "prompt" | "negative" | "detector" | "path" | "examples" | "advanced"; label: string; delta: number }
export interface ExplainCategory {
  category_id: number; name: string; score: number; threshold: number; state: string; source: string; signals: ExplainSignal[];
  decision?: EvidenceTier | null; tier?: EvidenceTier | null; hard_reasons?: HardReason[]; stale?: boolean; conflict?: boolean;
}
export interface Explain { categories: ExplainCategory[]; caption: string | null; ocr_text: string | null; people: string[] }

export type SearchMode = "visual" | "text" | "metadata" | "people";
export type Relevance = "strict" | "balanced" | "broad";
export type SearchTier = "strong" | "possible" | "weak";
export type UnknownPeople = "include" | "exclude" | "only";
export interface SearchPeopleFilter { min?: number | null; max?: number | null; unknown: UnknownPeople }
export interface SearchRequest {
  q: string; modes?: SearchMode[]; filters?: ImageQuery; limit?: number; offset?: number;
  relevance?: Relevance; min_relevance?: number | null; category_ids?: number[]; exclude_category_ids?: number[]; people?: SearchPeopleFilter | null;
}
export interface SearchHit { content_id: number; score: number; matched: SearchMode[]; snippet: string | null; tier?: SearchTier }
export interface SearchResult { items: SearchHit[]; total: number; tier_counts?: Partial<Record<SearchTier, number>>; min_relevance?: number; relevance?: Relevance }

export interface SavedSearch { id: number; name: string; kind: string; query: Record<string, unknown>; pinned: boolean }

export type WorkflowStages = { scan: boolean; dedup: boolean; classify: boolean; faces: boolean; ocr: boolean; captions: boolean; index: boolean };
export interface ReviewQueue {
  uncertain_duplicates: number; low_confidence_categories: number; unnamed_people: number; failed_files: number; unverified_exports: number;
  ambiguous_categories?: number; category_conflicts?: number;
  items: ReviewQueueItem[];
}
export interface ReviewQueueCategory { category_id: number; name: string; count: number; link: string }
export interface ReviewQueueItem { kind: string; count: number; link: string; categories?: ReviewQueueCategory[] }

export interface VerifyStart { export_id?: number | null; dest_root?: string | null; manifest_path?: string | null }
export interface Verification {
  id: number; state?: string; export_id?: number | null; dest_root?: string | null; manifest_path?: string | null; created_at?: string;
  job_id?: number | null; totals?: Record<string, number>; [k: string]: unknown;
}
export interface VerificationItem { id?: number; path?: string; status: string; expected?: string | null; actual?: string | null; note?: string | null; error?: string | null; [k: string]: unknown }

export interface StorageSummary {
  library: Record<string, number>; models_bytes: number; sources: { id: number; path: string; bytes: number; files: number }[];
  duplicates: { redundant_files: number; recoverable_bytes: number }; protected_assets: number;
}
export interface StorageRecs { items: { file_id: number; path: string; size: number; reason: string; keep_path: string | null; protected: boolean }[]; total: number; recoverable_bytes: number }
export type StorageTarget = "thumbs" | "logs" | "auto_backups" | "orphan_thumbs" | "search_index" | "captions";

// ---------------- v0.3.1 (docs/CONTRACT-v0.4.0.md C1-C6) ----------------
/** Shared scope for auto-decide and export planning. Empty = whole library. */
export interface Scope { content_ids?: number[]; category_ids?: number[]; source_ids?: number[]; filter?: ImageQuery }

export interface CategoryRules {
  require?: string[][]; prefer?: string[]; exclude?: string[]; avoid?: string[];
  people?: { min?: number | null; max?: number | null };
  objects?: { require?: string[]; exclude?: string[] };
  context?: { mode?: "off" | "boost" | "require"; include?: string[]; exclude?: string[] };
  sensitivity?: "strict" | "balanced" | "loose"; verification?: "fast" | "balanced" | "advanced";
  references?: { positive?: number[]; negative?: number[] };
}
export interface CategoryCounts { assigned?: number; strong?: number; possible?: number; review?: number; conflicts?: number; stale?: number }
export interface Category {
  id: number; name: string; kind: string; prompts: string[]; negative_prompts?: string[]; threshold: number; color: string | null; enabled: boolean; image_count: number;
  description?: string | null; parent_id?: number | null; priority?: number; organizational?: boolean; rules?: CategoryRules | null; rules_digest?: string | null; counts?: CategoryCounts | null;
}
export interface CategoryIn { name: string; prompts: string[]; negative_prompts?: string[]; threshold: number; color?: string | null; description?: string | null; rules?: CategoryRules | null }
export interface CategoryPatch { organizational?: boolean; priority?: number; parent_id?: number | null; name?: string; prompts?: string[]; negative_prompts?: string[]; threshold?: number; color?: string | null; enabled?: boolean; description?: string | null; rules?: CategoryRules | null; clear_rules?: boolean }
export type EvidenceTier = "strong" | "possible" | "review" | "rejected";
export interface CategoryDraft { prompts: string[]; negative_prompts: string[]; rules: CategoryRules | null; threshold: number }
export interface DestinationImpact { rel_dir: string; before: number; after: number }
export interface PreviewSample { content_id: number; score: number; decision: string; hard_reasons?: HardReason[]; signals?: ({ label?: string; kind?: string; delta?: number } | string)[] }
export interface CategoryPreview {
  counts: Partial<Record<EvidenceTier, number>>; before?: { assigned?: number }; after?: { assigned?: number };
  samples: Partial<Record<EvidenceTier, PreviewSample[]>>;
  destination_impact?: DestinationImpact[] | null;
}
export interface CategoryConflict { content_id: number; state?: string; source?: string; hard_reasons?: HardReason[] }

export interface AiAction { id: string; label: string; description: string; uses_cache: boolean; affected: number }
export interface AiActionRun { content_ids?: number[]; category_ids?: number[] }

// ---- v0.4.0 managed archives (M2) ----
export type ArchiveStatus = "up_to_date" | "out_of_sync" | "awaiting_review" | "processing" | "conflicts" | "offline";
export interface ArchiveOrganization { layout: ExportLayout | "organized"; fallback?: string; template?: string | null; [k: string]: unknown }
export interface ArchiveCounts { entries: number; active: number; quarantined: number; conflicts: number; missing: number; untracked: number }
export interface ManagedArchive {
  id: number; name: string; root: string; status: ArchiveStatus; dirty: boolean; online: boolean; counts: ArchiveCounts;
  latest_plan_id: number | null; latest_plan_state: string | null;
  organization: ArchiveOrganization | null; naming: NamingOptions | null; scope: Scope | null;
  adopted_from_export_id: number | null; created_at: string; last_sync_at: string | null; last_verified_at: string | null;
}
export interface ArchiveCreate { name: string; root: string; organization: ArchiveOrganization; naming: NamingOptions; scope: Scope | null }
export interface ArchivePatch { name?: string; organization?: ArchiveOrganization; naming?: NamingOptions; scope?: Scope | null }
export interface AdoptPreviewRequest { root: string; name?: string; export_ids?: number[]; manifest_paths?: string[] }
export interface AdoptEntry {
  rel_path: string; size?: number | null; reason?: string | null; detail?: string | null; blake3?: string | null;
  expected_blake3?: string | null; content_id?: number | null; export_id?: number | null;
}
export interface AdoptResult {
  job_id?: number; root: string | null; name: string | null; export_ids: number[];
  verified?: AdoptEntry[]; missing?: AdoptEntry[]; changed?: AdoptEntry[]; untracked?: AdoptEntry[];
  matched_untracked?: AdoptEntry[]; conflicts?: AdoptEntry[]; totals: Record<string, number>;
}
export interface AdoptApplyReport { entries: number; missing: number; untracked: number; claimed: number; unclaimed_verified?: number; claim_all_verified?: boolean; skipped_claims: { rel_path: string; reason: string }[] }
export type ArchiveOpKind = "copy" | "move" | "rename" | "replace" | "quarantine" | "restore" | "conflict";
export interface ArchivePlanSummary {
  copy?: number; move?: number; rename?: number; replace?: number; quarantine?: number; restore?: number; conflict?: number;
  unchanged?: number; missing?: number; eligible?: number; bytes_to_copy?: number; bytes_to_quarantine?: number;
  hashed?: number; entries_checked?: number; verify?: boolean;
}
export interface ArchiveOp {
  id: number; seq: number; op: ArchiveOpKind; content_id: number | null; entry_id: number | null; file_id: number | null;
  from_rel: string | null; to_rel: string | null; reason: string | null; blake3: string | null; size: number | null;
  selected: boolean; status: string; error: string | null;
}
export interface ArchivePlan {
  id: number; plan_id: number; archive_id: number; state: string; token: string | null; state_digest: string; stale: boolean; latest: boolean;
  created_at: string; executed_at: string | null; job_id: number | null;
  summary: ArchivePlanSummary; selected: Record<string, number>; status_counts: Record<string, number>;
  ops: ArchiveOp[]; total: number; limit: number; offset: number;
}
export interface ArchiveHistoryPlan {
  id: number; state: string; created_at: string | null; executed_at: string | null; job_id: number | null;
  summary: ArchivePlanSummary; status_counts: Record<string, number>; undoable: boolean;
}
export interface ArchiveQuarantineEntry { id: number; entry_id: number; content_id: number | null; rel_path: string; size: number | null; plan_id: number | null; quarantined_at: string | null }
export interface ArchiveHistory { plans: ArchiveHistoryPlan[]; quarantine: ArchiveQuarantineEntry[] }

// ---- v0.4.0 organization model (M3) ----
export interface OrgTag { tag: string; source?: string }
export interface OrgDestination { archive_id: number; name?: string; rel_dir: string }
export interface OrgArchiveInfo { archive_id: number; name?: string; layout?: string; planned_dir?: string | null; current_rel_path?: string | null; filename_override?: string | null }
export interface OrgInfo {
  primary_id?: number | null; primary_name?: string | null; sub_id?: number | null; sub_name?: string | null; conflict?: boolean;
  file_id?: number | null; file_name?: string | null; archives?: OrgArchiveInfo[];
  /** manual override, when one exists */
  override?: { primary_category_id?: number | null; subcategory_id?: number | null } | null;
  manual?: boolean; reason?: string | null; rel_dir?: string | null;
  tags?: (string | OrgTag)[]; destinations?: OrgDestination[];
}
export interface OrgMapping { category_id: number; category_name?: string; inherited?: boolean; template: string; archive_id?: number | null; scope?: "archive" | "default" | string }
export interface OrgPreview { destinations: { rel_dir: string; count: number }[]; unsorted?: number; conflicts?: number; total?: number; destination_count?: number; archive_id?: number | null }
