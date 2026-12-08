-- ImageVault AI schema v1. Owned by the lead (architecture). Changes require a
-- DECISIONS.md entry and a new numbered migration in migrations.py.
-- Conventions: timestamps are ISO-8601 UTC TEXT; 64-bit hashes stored as signed INTEGER;
-- JSON stored as TEXT; booleans INTEGER 0/1.

CREATE TABLE IF NOT EXISTS settings (
  key        TEXT PRIMARY KEY,
  value_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sources (
  id            INTEGER PRIMARY KEY,
  path          TEXT NOT NULL UNIQUE,          -- normalized absolute path (no trailing sep except drive root)
  label         TEXT,
  kind          TEXT NOT NULL DEFAULT 'folder',-- 'drive' | 'folder'
  volume_serial TEXT,                          -- detect remapped / disconnected volumes
  drive_letter  TEXT,                          -- e.g. 'D:' (R-A14)
  volume_label  TEXT,
  drive_type    TEXT NOT NULL DEFAULT 'unknown', -- 'ssd'|'hdd'|'removable'|'network'|'unknown'
  enabled       INTEGER NOT NULL DEFAULT 1,
  status        TEXT NOT NULL DEFAULT 'idle',  -- 'idle'|'scanning'|'offline'|'error'
  created_at    TEXT NOT NULL,
  last_scan_at  TEXT,
  file_count    INTEGER NOT NULL DEFAULT 0,
  total_bytes   INTEGER NOT NULL DEFAULT 0
);

-- One row per unique byte content (BLAKE3). All expensive analysis keys on contents.
CREATE TABLE IF NOT EXISTS contents (
  id               INTEGER PRIMARY KEY,
  blake3           TEXT NOT NULL UNIQUE,       -- hex digest of full file bytes
  size             INTEGER NOT NULL,
  format           TEXT,                       -- detected real format: jpeg|png|webp|gif|bmp|tiff|heif|raw|...
  width            INTEGER,
  height           INTEGER,
  mode             TEXT,                       -- PIL mode after decode
  bit_depth        INTEGER,
  has_alpha        INTEGER,
  frames           INTEGER,
  decode_status    TEXT NOT NULL DEFAULT 'pending', -- 'pending'|'ok'|'corrupt'|'unsupported'|'error'
  decode_error     TEXT,
  -- visual signatures (computed from EXIF-orientation-normalized pixels)
  phash            INTEGER,
  dhash            INTEGER,
  pdq              BLOB,                       -- 32 bytes
  pdq_quality      INTEGER,
  color_sig        BLOB,                       -- small normalized color signature (see media/analysis.py)
  -- metadata (read-only extraction; originals never modified)
  exif_json        TEXT,
  capture_time     TEXT,                       -- EXIF DateTimeOriginal normalized ISO (local, no tz) if present
  camera_make      TEXT,
  camera_model     TEXT,
  lens             TEXT,
  gps_lat          REAL,
  gps_lon          REAL,
  orientation      INTEGER,
  software         TEXT,
  -- quality metrics (quality/score.py)
  quality_score    REAL,                       -- 0..100 heuristic, NOT a probability
  sharpness        REAL,
  noise            REAL,
  jpeg_quality_est INTEGER,
  upscale_score    REAL,                       -- 0..1 likelihood-ish of artificial upscaling (heuristic)
  watermark_score  REAL,                       -- 0..1 heuristic
  quality_json     TEXT,                       -- full metric breakdown
  thumb_path       TEXT,                       -- relative to data dir
  analyzed_at      TEXT,
  -- AI (phase 3)
  ai_status        TEXT NOT NULL DEFAULT 'pending', -- 'pending'|'done'|'error'|'skipped'
  ai_model         TEXT,
  people_count     INTEGER,
  face_count       INTEGER,
  ai_generated_score REAL,                     -- heuristic, never presented as reliable
  created_at       TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_contents_size ON contents(size);
CREATE INDEX IF NOT EXISTS ix_contents_capture ON contents(capture_time);
CREATE INDEX IF NOT EXISTS ix_contents_decode ON contents(decode_status);
CREATE INDEX IF NOT EXISTS ix_contents_ai ON contents(ai_status);

CREATE TABLE IF NOT EXISTS files (
  id              INTEGER PRIMARY KEY,
  source_id       INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  path            TEXT NOT NULL UNIQUE,        -- absolute path as discovered
  path_lc         TEXT NOT NULL,               -- lowercased for case-insensitive search
  rel_path        TEXT NOT NULL,               -- relative to source root
  dir_path        TEXT NOT NULL,
  name            TEXT NOT NULL,
  ext             TEXT,                        -- lowercased extension as named ('' if none)
  size            INTEGER NOT NULL,
  mtime_ns        INTEGER NOT NULL,
  ctime_ns        INTEGER,
  attrs           INTEGER,                     -- Windows file attributes (hidden/system/reparse)
  content_id      INTEGER REFERENCES contents(id),
  detected_format TEXT,
  ext_mismatch    INTEGER NOT NULL DEFAULT 0,
  status          TEXT NOT NULL DEFAULT 'discovered', -- 'discovered'|'hashed'|'analyzed'|'error'|'missing'
  error           TEXT,
  origin          TEXT NOT NULL DEFAULT 'unknown',    -- 'user'|'uncertain'|'system'|'unknown'
  origin_score    REAL,                        -- 0..1 heuristic user-origin confidence
  origin_reasons  TEXT,                        -- JSON array of {rule_id, effect, detail}
  excluded        INTEGER NOT NULL DEFAULT 0,  -- effective exclusion (rules + overrides)
  exclusion_rule  TEXT,                        -- rule id responsible
  override        TEXT,                        -- 'include'|'exclude'|NULL (per-file user override)
  first_seen_at   TEXT NOT NULL,
  last_seen_at    TEXT NOT NULL,
  last_scan_job   INTEGER
);
CREATE INDEX IF NOT EXISTS ix_files_content ON files(content_id);
CREATE INDEX IF NOT EXISTS ix_files_source ON files(source_id);
CREATE INDEX IF NOT EXISTS ix_files_size ON files(size);
CREATE INDEX IF NOT EXISTS ix_files_status ON files(status);
CREATE INDEX IF NOT EXISTS ix_files_origin ON files(origin, excluded);
CREATE INDEX IF NOT EXISTS ix_files_dir ON files(dir_path);
-- v0.2.0: covers the gallery's default filter and representative-file choice (index-only scan).
CREATE INDEX IF NOT EXISTS ix_files_gallery ON files(origin, excluded, status, content_id, origin_score);

-- Directories pruned during discovery (with the reason) so the user can review/override.
CREATE TABLE IF NOT EXISTS excluded_dirs (
  id          INTEGER PRIMARY KEY,
  source_id   INTEGER REFERENCES sources(id) ON DELETE CASCADE,
  path        TEXT NOT NULL UNIQUE,
  rule_id     TEXT NOT NULL,
  reason      TEXT NOT NULL,
  scan_job    INTEGER,
  created_at  TEXT NOT NULL
);

-- Exclusion / origin rules. Built-ins are seeded by scanner/rules.py and can be disabled.
CREATE TABLE IF NOT EXISTS rules (
  id          TEXT PRIMARY KEY,                -- e.g. 'builtin.win.system32' or 'user.<n>'
  kind        TEXT NOT NULL,                   -- 'dir_name'|'path_glob'|'path_regex'|'name_regex'|'ext'|'min_dimension'
  pattern     TEXT NOT NULL,
  action      TEXT NOT NULL,                   -- 'prune'(skip dir) |'exclude'|'uncertain'|'include'|'boost'|'penalize'
  weight      REAL NOT NULL DEFAULT 0,         -- score delta for boost/penalize
  description TEXT NOT NULL,
  builtin     INTEGER NOT NULL DEFAULT 0,
  enabled     INTEGER NOT NULL DEFAULT 1,
  created_at  TEXT NOT NULL
);

-- User folder overrides; take precedence over rules. Longest matching prefix wins.
CREATE TABLE IF NOT EXISTS folder_overrides (
  id          INTEGER PRIMARY KEY,
  path        TEXT NOT NULL UNIQUE,
  action      TEXT NOT NULL,                   -- 'include'|'exclude'
  note        TEXT,
  created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
  id              INTEGER PRIMARY KEY,
  kind            TEXT NOT NULL,               -- 'scan'|'dedup'|'ai'|'export'|'faces'
  state           TEXT NOT NULL,               -- 'queued'|'running'|'paused'|'cancelling'|'cancelled'|'completed'|'failed'|'interrupted'
  params_json     TEXT NOT NULL DEFAULT '{}',
  stage           TEXT,
  progress_done   INTEGER NOT NULL DEFAULT 0,
  progress_total  INTEGER,
  bytes_done      INTEGER NOT NULL DEFAULT 0,
  rate            REAL,                        -- items/sec (rolling)
  eta_seconds     REAL,
  error_count     INTEGER NOT NULL DEFAULT 0,
  message         TEXT,
  checkpoint_json TEXT,                        -- stage-specific resume state
  created_at      TEXT NOT NULL,
  started_at      TEXT,
  finished_at     TEXT
);

CREATE TABLE IF NOT EXISTS job_errors (
  id         INTEGER PRIMARY KEY,
  job_id     INTEGER REFERENCES jobs(id) ON DELETE CASCADE,
  path       TEXT,
  stage      TEXT,
  error      TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_job_errors_job ON job_errors(job_id);

-- Verified pairwise relations between distinct contents (output of dedup verification).
CREATE TABLE IF NOT EXISTS dup_pairs (
  a_id        INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,  -- a_id < b_id
  b_id        INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  phash_dist  INTEGER,
  pdq_dist    INTEGER,
  ssim        REAL,
  relation    TEXT NOT NULL,   -- see dedup.relations.Relation
  confidence  REAL NOT NULL,   -- 0..1 heuristic verification confidence
  details_json TEXT,
  algo_version TEXT NOT NULL,
  created_at  TEXT NOT NULL,
  PRIMARY KEY (a_id, b_id)
);

-- Visual duplicate groups (≥2 contents). Byte-identical files share one content and are
-- reported as kind='exact' groups whose members are files of a single content.
CREATE TABLE IF NOT EXISTS dup_groups (
  id                     INTEGER PRIMARY KEY,
  kind                   TEXT NOT NULL,        -- 'exact'|'visual'
  status                 TEXT NOT NULL,        -- 'confirmed'|'uncertain'|'reviewed'|'dismissed'
  confidence             REAL NOT NULL,
  anchor_content_id      INTEGER REFERENCES contents(id),
  recommended_content_id INTEGER REFERENCES contents(id),
  recommended_file_id    INTEGER REFERENCES files(id),
  recommendation_json    TEXT,                 -- {reasons:[...], scores:{content_id:score}, confident:bool}
  user_keep_json         TEXT,                 -- user override: list of content ids to keep
  reviewed_at            TEXT,
  algo_version           TEXT NOT NULL,
  created_at             TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dup_members (
  group_id    INTEGER NOT NULL REFERENCES dup_groups(id) ON DELETE CASCADE,
  content_id  INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  relation    TEXT NOT NULL,   -- relation to the group anchor ('anchor' for the anchor)
  similarity  REAL,
  role        TEXT NOT NULL,   -- 'keep'|'duplicate'|'variant'|'candidate'
  PRIMARY KEY (group_id, content_id)
);
CREATE INDEX IF NOT EXISTS ix_dup_members_content ON dup_members(content_id);

-- Categories (phase 3) — virtual, overlapping assignment.
CREATE TABLE IF NOT EXISTS categories (
  id          INTEGER PRIMARY KEY,
  name        TEXT NOT NULL UNIQUE,
  kind        TEXT NOT NULL DEFAULT 'builtin', -- 'builtin'|'custom'|'system'
  prompts_json TEXT NOT NULL DEFAULT '[]',      -- text prompts for zero-shot classification
  threshold   REAL NOT NULL DEFAULT 0.5,
  color       TEXT,
  enabled     INTEGER NOT NULL DEFAULT 1,
  created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS content_categories (
  content_id  INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  category_id INTEGER NOT NULL REFERENCES categories(id) ON DELETE CASCADE,
  score       REAL,                            -- model score (semantic similarity-derived, not calibrated)
  source      TEXT NOT NULL,                   -- 'ai'|'user'|'rule'
  state       TEXT NOT NULL DEFAULT 'auto',    -- 'auto'|'confirmed'|'rejected'
  updated_at  TEXT NOT NULL,
  PRIMARY KEY (content_id, category_id)
);
CREATE INDEX IF NOT EXISTS ix_cc_category ON content_categories(category_id);

CREATE TABLE IF NOT EXISTS embeddings (
  content_id  INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  model       TEXT NOT NULL,
  dim         INTEGER NOT NULL,
  vector      BLOB NOT NULL,                   -- float16 little-endian, L2-normalized
  created_at  TEXT NOT NULL,
  PRIMARY KEY (content_id, model)
);

CREATE TABLE IF NOT EXISTS detections (
  id          INTEGER PRIMARY KEY,
  content_id  INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  label       TEXT NOT NULL,
  score       REAL NOT NULL,
  bbox_json   TEXT NOT NULL                    -- normalized [x0,y0,x1,y1]
);
CREATE INDEX IF NOT EXISTS ix_detections_content ON detections(content_id);

CREATE TABLE IF NOT EXISTS face_clusters (
  id            INTEGER PRIMARY KEY,
  name          TEXT,
  cover_face_id INTEGER,
  face_count    INTEGER NOT NULL DEFAULT 0,
  created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS faces (
  id          INTEGER PRIMARY KEY,
  content_id  INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  bbox_json   TEXT NOT NULL,                   -- normalized [x0,y0,x1,y1]
  score       REAL NOT NULL,
  embedding   BLOB,                            -- float32 SFace 128-d
  cluster_id  INTEGER REFERENCES face_clusters(id) ON DELETE SET NULL,
  user_assigned INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_faces_content ON faces(content_id);
CREATE INDEX IF NOT EXISTS ix_faces_cluster ON faces(cluster_id);

-- Consolidation (copy-only).
CREATE TABLE IF NOT EXISTS exports (
  id             INTEGER PRIMARY KEY,
  job_id         INTEGER REFERENCES jobs(id),
  dest_root      TEXT NOT NULL,
  layout         TEXT NOT NULL,                -- 'category'|'date'|'person'|'original'|'custom'
  template       TEXT,
  filter_json    TEXT NOT NULL DEFAULT '{}',
  dry_run        INTEGER NOT NULL DEFAULT 1,
  state          TEXT NOT NULL,                -- 'planned'|'running'|'completed'|'failed'|'cancelled'
  manifest_path  TEXT,
  files_planned  INTEGER NOT NULL DEFAULT 0,
  files_copied   INTEGER NOT NULL DEFAULT 0,
  files_verified INTEGER NOT NULL DEFAULT 0,
  bytes_planned  INTEGER NOT NULL DEFAULT 0,
  conflicts      INTEGER NOT NULL DEFAULT 0,
  errors         INTEGER NOT NULL DEFAULT 0,
  created_at     TEXT NOT NULL,
  finished_at    TEXT,
  naming_json    TEXT,                         -- NamingOptions JSON (NULL = AI naming off)
  naming_stats_json TEXT                       -- last naming run metrics
);

CREATE TABLE IF NOT EXISTS export_items (
  id          INTEGER PRIMARY KEY,
  export_id   INTEGER NOT NULL REFERENCES exports(id) ON DELETE CASCADE,
  content_id  INTEGER NOT NULL REFERENCES contents(id),
  file_id     INTEGER NOT NULL REFERENCES files(id),
  src_path    TEXT NOT NULL,
  dest_path   TEXT NOT NULL,
  blake3      TEXT NOT NULL,
  size        INTEGER NOT NULL,
  status      TEXT NOT NULL,                   -- 'planned'|'copied'|'verified'|'skipped_exists'|'conflict'|'error'
  note        TEXT,
  error       TEXT,
  -- Intelligent file naming (destination copies only; sources are never renamed)
  base_name     TEXT,                          -- filename the layout planned (restore target)
  desired_name  TEXT,                          -- proposed filename before collision suffixes
  name_mode     TEXT NOT NULL DEFAULT 'auto',  -- 'auto'|'manual'|'original'
  name_override TEXT,                          -- user-edited stem (name_mode='manual')
  name_source   TEXT                           -- 'original'|'generated'|'manual'|'fallback'|'pending'
);
CREATE INDEX IF NOT EXISTS ix_export_items_export ON export_items(export_id, status);

-- Cached image descriptions for filename generation, keyed on content (BLAKE3) so re-exports and
-- regenerated previews reuse them. generator = 'fast' | '<caption model>:<version>'.
CREATE TABLE IF NOT EXISTS content_descriptions (
  content_id    INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  generator     TEXT NOT NULL,
  status        TEXT NOT NULL,                 -- 'ok'|'empty'|'error'
  description   TEXT,                          -- cleaned, supported-details-only phrase
  raw_caption   TEXT,                          -- model output before cleaning (audit)
  ocr_text      TEXT,                          -- recognized text (detailed mode, text-like images)
  concepts_json TEXT,                          -- fast mode: [[concept, share], ...]
  error         TEXT,
  created_at    TEXT NOT NULL,
  PRIMARY KEY (content_id, generator)
);

CREATE TABLE IF NOT EXISTS activity_log (
  id         INTEGER PRIMARY KEY,
  ts         TEXT NOT NULL,
  level      TEXT NOT NULL,                    -- 'debug'|'info'|'warning'|'error'
  component  TEXT NOT NULL,
  message    TEXT NOT NULL,
  data_json  TEXT
);
CREATE INDEX IF NOT EXISTS ix_activity_ts ON activity_log(ts);

-- ===================== v0.3.0 (schema 3) =====================
-- Recognized text and captions, per content and model (Codex A). kind = 'ocr'|'caption'.
CREATE TABLE IF NOT EXISTS content_text (
  content_id  INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  kind        TEXT NOT NULL,
  model       TEXT NOT NULL,                   -- model id (+ ':' version); different models never overwrite each other
  text        TEXT NOT NULL,
  created_at  TEXT NOT NULL,
  PRIMARY KEY (content_id, kind, model)
);

-- Full-text search index, one row per content (rowid = content_id), rebuilt incrementally by Codex A.
-- Columns: OCR text, captions, file names + folder names, category names, people names.
CREATE VIRTUAL TABLE IF NOT EXISTS search_fts USING fts5(
  ocr, caption, path, categories, people, tokenize = 'unicode61 remove_diacritics 2'
);

-- Saved gallery / search filters (Codex B). kind = 'gallery'|'search'.
CREATE TABLE IF NOT EXISTS saved_searches (
  id          INTEGER PRIMARY KEY,
  name        TEXT NOT NULL,
  kind        TEXT NOT NULL DEFAULT 'gallery',
  query_json  TEXT NOT NULL,
  pinned      INTEGER NOT NULL DEFAULT 0,
  created_at  TEXT NOT NULL,
  updated_at  TEXT NOT NULL
);

-- Archive verification runs against an export's manifest / items (Codex B). Read-only on destinations.
CREATE TABLE IF NOT EXISTS archive_verifications (
  id           INTEGER PRIMARY KEY,
  export_id    INTEGER REFERENCES exports(id) ON DELETE SET NULL,
  dest_root    TEXT NOT NULL,
  manifest_path TEXT,
  job_id       INTEGER REFERENCES jobs(id),
  state        TEXT NOT NULL,                  -- 'running'|'completed'|'failed'|'cancelled'
  totals_json  TEXT NOT NULL DEFAULT '{}',     -- {"ok":n,"missing":n,"changed":n,"unreadable":n,"not_consolidated":n}
  started_at   TEXT NOT NULL,
  finished_at  TEXT
);

CREATE TABLE IF NOT EXISTS archive_verification_items (
  verification_id INTEGER NOT NULL REFERENCES archive_verifications(id) ON DELETE CASCADE,
  export_item_id  INTEGER,
  content_id      INTEGER,
  dest_path       TEXT,
  status          TEXT NOT NULL,               -- 'ok'|'missing'|'changed'|'unreadable'|'not_consolidated'
  expected_blake3 TEXT,
  actual_blake3   TEXT,
  detail          TEXT
);
CREATE INDEX IF NOT EXISTS ix_avi_ver ON archive_verification_items(verification_id, status);

-- ============================================================== v4 (v0.3.1) classification & reliability
-- Columns added to older tables live in database._ADDED_COLUMNS:
--   categories.rules_json (structured rules, NULL = legacy prompt scoring), categories.description,
--   categories.parent_id, categories.priority, categories.rules_digest (digest of everything that affects
--   classification: prompts, negatives, rules, threshold, scoring version);
--   contents.detector_version (NULL = v0.2/0.3 person-only boxes >= 0.6; 2 = all COCO labels >= 0.3 stored).

-- Per (content, category) classification outcome. Stale when rules_digest or model differ from the
-- category's current digest / the active embedding model; stale rows are never used for decisions.
CREATE TABLE IF NOT EXISTS category_evidence (
  content_id   INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  category_id  INTEGER NOT NULL REFERENCES categories(id) ON DELETE CASCADE,
  model        TEXT NOT NULL,
  rules_digest TEXT NOT NULL,
  decision     TEXT NOT NULL,                  -- 'strong'|'possible'|'review'|'rejected'
  score        REAL,                           -- final uncalibrated score (NULL when hard-rejected early)
  hard_reasons_json TEXT NOT NULL DEFAULT '[]',-- [{"rule": "people.max", "detail": "..."}] hard exclusions hit
  signals_json TEXT NOT NULL DEFAULT '[]',     -- [{"kind","label","delta"|"value"}] explanation
  updated_at   TEXT NOT NULL,
  PRIMARY KEY (content_id, category_id)
);
CREATE INDEX IF NOT EXISTS ix_category_evidence_cat ON category_evidence(category_id, decision);

-- Server-held previews that must be applied exactly as shown (auto-decide, consolidation scopes).
CREATE TABLE IF NOT EXISTS decision_plans (
  id           INTEGER PRIMARY KEY,
  kind         TEXT NOT NULL,                  -- 'auto_decide'
  scope_json   TEXT NOT NULL DEFAULT '{}',
  params_json  TEXT NOT NULL DEFAULT '{}',
  plan_json    TEXT NOT NULL,                  -- the exact decisions displayed to the user
  state_digest TEXT NOT NULL,                  -- digest of the inputs; apply refuses if it changed
  state        TEXT NOT NULL DEFAULT 'previewed', -- 'previewed'|'applied'|'stale'|'superseded'
  created_at   TEXT NOT NULL,
  applied_at   TEXT
);

-- ============================================================== v5 (v0.4.0) managed archives
-- A managed archive is a registered destination linked to this library. It is never a source and never
-- indexed; its root is pruned by the scanner (safety.reserved_export_roots). The app modifies only owned
-- entries, after identity + full BLAKE3 verification through the open handle; removal = quarantine move.
CREATE TABLE IF NOT EXISTS managed_archives (
  id            INTEGER PRIMARY KEY,
  name          TEXT NOT NULL,
  root          TEXT NOT NULL UNIQUE,
  uuid          TEXT,                           -- immutable registration id (journal key; never reused)
  root_identity_json TEXT NOT NULL,             -- [volume, file id] of the root directory
  organization_json TEXT NOT NULL DEFAULT '{}', -- layout / destination rules (M3 organization model)
  naming_json   TEXT,                           -- NamingOptions JSON (NULL = original names)
  scope_json    TEXT NOT NULL DEFAULT '{}',     -- C5 scope object; {} = whole library
  status        TEXT NOT NULL DEFAULT 'out_of_sync', -- up_to_date|out_of_sync|awaiting_review|processing|conflicts|offline
  dirty         INTEGER NOT NULL DEFAULT 1,     -- library changed since the last plan
  adopted_from_export_id INTEGER REFERENCES exports(id),
  created_at    TEXT NOT NULL,
  last_sync_at  TEXT,
  last_verified_at TEXT
);

CREATE TABLE IF NOT EXISTS archive_entries (
  id            INTEGER PRIMARY KEY,
  archive_id    INTEGER NOT NULL REFERENCES managed_archives(id) ON DELETE CASCADE,
  content_id    INTEGER REFERENCES contents(id),
  file_id       INTEGER REFERENCES files(id),   -- source file the copy came from
  rel_path      TEXT NOT NULL,                  -- relative to root (quarantined: relative path inside quarantine)
  rel_key       TEXT NOT NULL,                  -- casefolded rel_path, for case-insensitive uniqueness
  blake3        TEXT NOT NULL,
  size          INTEGER NOT NULL,
  identity_json TEXT,                           -- [volume, file id] when last verified
  mtime_ns      INTEGER,                        -- st_mtime_ns when last verified (cheap change detection)
  state         TEXT NOT NULL,                  -- active|quarantined|missing|modified|conflict
  origin        TEXT NOT NULL,                  -- export|adopted|sync
  export_item_id INTEGER REFERENCES export_items(id),
  name_digest   TEXT,                           -- naming inputs digest (sticky names)
  updated_at    TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_archive_entries_active ON archive_entries(archive_id, rel_key) WHERE state <> 'quarantined';
CREATE INDEX IF NOT EXISTS ix_archive_entries_content ON archive_entries(archive_id, content_id);

CREATE TABLE IF NOT EXISTS archive_untracked (
  archive_id    INTEGER NOT NULL REFERENCES managed_archives(id) ON DELETE CASCADE,
  rel_path      TEXT NOT NULL,
  size          INTEGER,
  mtime         REAL,
  blake3        TEXT,
  matched_content_id INTEGER,
  status        TEXT NOT NULL DEFAULT 'untracked', -- untracked|claimed|ignored
  PRIMARY KEY (archive_id, rel_path)
);

CREATE TABLE IF NOT EXISTS archive_sync_plans (
  id            INTEGER PRIMARY KEY,
  archive_id    INTEGER NOT NULL REFERENCES managed_archives(id) ON DELETE CASCADE,
  job_id        INTEGER REFERENCES jobs(id),
  state         TEXT NOT NULL,                  -- previewed|running|completed|failed|superseded|interrupted
  token         TEXT NOT NULL,
  state_digest  TEXT NOT NULL,
  summary_json  TEXT NOT NULL DEFAULT '{}',
  created_at    TEXT NOT NULL,
  executed_at   TEXT
);

CREATE TABLE IF NOT EXISTS archive_sync_ops (
  id            INTEGER PRIMARY KEY,
  plan_id       INTEGER NOT NULL REFERENCES archive_sync_plans(id) ON DELETE CASCADE,
  seq           INTEGER NOT NULL,
  op            TEXT NOT NULL,                  -- copy|move|rename|replace|quarantine|restore|conflict
  content_id    INTEGER,
  entry_id      INTEGER REFERENCES archive_entries(id),
  file_id       INTEGER,
  from_rel      TEXT,
  to_rel        TEXT,
  reason        TEXT NOT NULL,
  blake3        TEXT,
  size          INTEGER,
  selected      INTEGER NOT NULL DEFAULT 1,
  status        TEXT NOT NULL DEFAULT 'pending', -- pending|done|skipped|failed|postponed|rolled_back
  error         TEXT,
  name_digest   TEXT,                           -- naming inputs digest the planned name came from
  result_json   TEXT,                           -- exact outcome: entry ids + identities + paths (for undo)
  updated_at    TEXT
);
CREATE INDEX IF NOT EXISTS ix_archive_sync_ops_plan ON archive_sync_ops(plan_id, op, status);

-- ============================================================== v6 (v0.4.0) organization model
-- categories.organizational (in database._ADDED_COLUMNS): 1 = may be a primary (folder) category, 0 = descriptive only.

-- Manual primary/subcategory overrides only (automatic primaries are resolved at read time, organization.py).
CREATE TABLE IF NOT EXISTS content_organization (
  content_id          INTEGER PRIMARY KEY REFERENCES contents(id) ON DELETE CASCADE,
  primary_category_id INTEGER REFERENCES categories(id) ON DELETE SET NULL,
  subcategory_id      INTEGER REFERENCES categories(id) ON DELETE SET NULL,
  source              TEXT NOT NULL DEFAULT 'user',
  note                TEXT,
  updated_at          TEXT NOT NULL
);

-- User and automatic descriptive tags (category-derived tags are computed at read time).
CREATE TABLE IF NOT EXISTS content_tags (
  content_id  INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  tag         TEXT NOT NULL,
  tag_key     TEXT NOT NULL,                   -- casefolded, whitespace-collapsed
  source      TEXT NOT NULL,                   -- 'user'|'auto'
  created_at  TEXT NOT NULL,
  PRIMARY KEY (content_id, tag_key)
);
CREATE INDEX IF NOT EXISTS ix_content_tags_key ON content_tags(tag_key);

-- Destination folder template per primary category; archive_id NULL = library default.
CREATE TABLE IF NOT EXISTS destination_mappings (
  id          INTEGER PRIMARY KEY,
  archive_id  INTEGER REFERENCES managed_archives(id) ON DELETE CASCADE,
  category_id INTEGER NOT NULL REFERENCES categories(id) ON DELETE CASCADE,
  template    TEXT NOT NULL,                   -- e.g. "Diamond Dyes Products/{sub}"
  updated_at  TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_destination_mappings ON destination_mappings(COALESCE(archive_id, 0), category_id);

-- ============================================================== v7 (v0.4.0) guided organization projects
CREATE TABLE IF NOT EXISTS organization_projects (
  id          INTEGER PRIMARY KEY,
  name        TEXT NOT NULL,
  step        TEXT NOT NULL DEFAULT 'sources',  -- sources|criteria|processing|run|review|organize|preview|archive|verify|done
  state_json  TEXT NOT NULL DEFAULT '{}',       -- step inputs: source_ids, criteria, processing options, preset, job ids
  archive_id  INTEGER REFERENCES managed_archives(id) ON DELETE SET NULL,
  status      TEXT NOT NULL DEFAULT 'active',   -- active|paused|completed|archived
  created_at  TEXT NOT NULL,
  updated_at  TEXT NOT NULL
);

-- Review items the user explicitly deferred or dismissed in the review center (kind + key).
CREATE TABLE IF NOT EXISTS review_dismissals (
  kind        TEXT NOT NULL,
  item_key    TEXT NOT NULL,
  state       TEXT NOT NULL,                     -- 'dismissed'|'snoozed'
  until       TEXT,
  created_at  TEXT NOT NULL,
  PRIMARY KEY (kind, item_key)
);

-- v8: hierarchical image understanding + calibration (v0.4.0 classification refinement).
-- Model prediction per content (attributes, broad/specific node, exclusions). Recomputed from cached evidence.
CREATE TABLE IF NOT EXISTS hierarchy_results (
  content_id  INTEGER PRIMARY KEY REFERENCES contents(id) ON DELETE CASCADE,
  model       TEXT NOT NULL,
  digest      TEXT NOT NULL,                   -- taxonomy + prompts + calibration-label digest
  root_key    TEXT,                            -- broad node (NULL = ambiguous)
  sub_key     TEXT,                            -- specific node (NULL = broad only)
  status      TEXT NOT NULL,                   -- 'specific'|'broad'|'ambiguous'
  confidence  REAL,
  reason      TEXT,
  result_json TEXT NOT NULL,
  updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_hier_status ON hierarchy_results(status, root_key);
-- Human calibration / evaluation labels. split 'calibration' teaches (reference examples); 'holdout' never does.
CREATE TABLE IF NOT EXISTS calibration_items (
  content_id  INTEGER PRIMARY KEY REFERENCES contents(id) ON DELETE CASCADE,
  sample      TEXT NOT NULL,                   -- 'challenge'|'random'|'manual'
  split       TEXT NOT NULL,                   -- 'calibration'|'holdout'
  position    INTEGER NOT NULL,
  status      TEXT NOT NULL DEFAULT 'pending', -- 'pending'|'confirmed'|'skipped'
  label_json  TEXT,                            -- {person, garment, garment_type, dye, composition, graphic_type, node, note}
  updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_calib_order ON calibration_items(position);
-- v0.4.0 user-managed garment taxonomy (ai/garments.py). key is stable; name / parent / synonyms are editable.
CREATE TABLE IF NOT EXISTS garment_types (
  id            INTEGER PRIMARY KEY,
  key           TEXT NOT NULL UNIQUE,
  name          TEXT NOT NULL,
  parent_key    TEXT,                          -- parent garment category (key) or NULL
  synonyms_json TEXT NOT NULL DEFAULT '[]',    -- alternative names (search + derived prompts)
  prompts_json  TEXT NOT NULL DEFAULT '[]',    -- explicit SigLIP prompts; empty = derived from name / synonyms
  builtin       INTEGER NOT NULL DEFAULT 0,
  enabled       INTEGER NOT NULL DEFAULT 1,
  shared        INTEGER NOT NULL DEFAULT 0,    -- also kept in the app-level shared registry
  merged_into   TEXT,                          -- merged into this key (row kept so old labels resolve)
  created_at    TEXT NOT NULL,
  updated_at    TEXT NOT NULL
);
-- Garment type per image. 'user' rows (confirmed labels) are never replaced by re-evaluation ('auto' rows).
CREATE TABLE IF NOT EXISTS content_garment_types (
  content_id  INTEGER PRIMARY KEY REFERENCES contents(id) ON DELETE CASCADE,
  type_key    TEXT NOT NULL,
  source      TEXT NOT NULL,                   -- 'auto'|'user'
  level       TEXT,                            -- 'type' | 'group' (parent decided because the type is uncertain)
  confidence  REAL,
  updated_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_cgt_type ON content_garment_types(type_key);
-- User-configurable photography attributes (v0.4.0): person presence, framing, focus, view angle, garment
-- presentation, face visibility + custom attributes. Values with prompts are scored (SigLIP + calibration
-- examples); label-only values (e.g. 'Uncertain') can be chosen by reviewers but are never predicted.
CREATE TABLE IF NOT EXISTS photo_attributes (
  key           TEXT PRIMARY KEY,
  name          TEXT NOT NULL,
  description   TEXT,
  position      INTEGER NOT NULL DEFAULT 0,
  optional      INTEGER NOT NULL DEFAULT 1,    -- shown in the collapsible "photography details" section
  template      TEXT,                          -- prompt template for values without explicit prompts
  builtin       INTEGER NOT NULL DEFAULT 0,
  enabled       INTEGER NOT NULL DEFAULT 1,
  shared        INTEGER NOT NULL DEFAULT 0,
  created_at    TEXT NOT NULL,
  updated_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS photo_attribute_values (
  attribute_key TEXT NOT NULL,
  key           TEXT NOT NULL,
  name          TEXT NOT NULL,
  synonyms_json TEXT NOT NULL DEFAULT '[]',
  prompts_json  TEXT NOT NULL DEFAULT '[]',
  label_only    INTEGER NOT NULL DEFAULT 0,
  position      INTEGER NOT NULL DEFAULT 0,
  builtin       INTEGER NOT NULL DEFAULT 0,
  enabled       INTEGER NOT NULL DEFAULT 1,
  merged_into   TEXT,
  created_at    TEXT NOT NULL,
  updated_at    TEXT NOT NULL,
  PRIMARY KEY (attribute_key, key)
);
-- Attribute value per image. 'user' rows (confirmed labels) are never replaced by re-evaluation ('auto').
CREATE TABLE IF NOT EXISTS content_photo_attributes (
  content_id    INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  attribute_key TEXT NOT NULL,
  value_key     TEXT NOT NULL,
  source        TEXT NOT NULL,                 -- 'auto'|'user'
  confidence    REAL,
  updated_at    TEXT NOT NULL,
  PRIMARY KEY (content_id, attribute_key)
);
CREATE INDEX IF NOT EXISTS ix_cpa_value ON content_photo_attributes(attribute_key, value_key);

-- v0.4.0 layout evidence: straight panel seams measured on the app-owned thumbnail (multi-photo layouts).
CREATE TABLE IF NOT EXISTS layout_evidence (
  content_id  INTEGER PRIMARY KEY REFERENCES contents(id) ON DELETE CASCADE,
  panel_seam  REAL NOT NULL,
  version     INTEGER NOT NULL,
  thumb_path  TEXT,
  updated_at  TEXT NOT NULL
);

-- v12 (v0.5.0 experimental): autonomous calibration. Human labels stay in calibration_items and are never
-- copied here as human-verified. Every row records model, prompt version, evidence and learning round.
CREATE TABLE IF NOT EXISTS learning_runs (
  id          INTEGER PRIMARY KEY,
  job_id      INTEGER,
  status      TEXT NOT NULL,                   -- 'running'|'paused'|'completed'|'stopped'|'failed'|'cancelled'
  state       TEXT NOT NULL,                   -- state-machine state (learning/agent.py STATES)
  round       INTEGER NOT NULL DEFAULT 0,
  config_json TEXT NOT NULL,                   -- scope, strategy, budgets, teacher, involvement
  progress_json TEXT,                          -- counters for the Learning Center
  summary_json  TEXT,                          -- per-round evaluation, stop reason
  created_at  TEXT NOT NULL,
  updated_at  TEXT NOT NULL
);
-- Raw, validated teacher output (first, independent pass) per image and run.
CREATE TABLE IF NOT EXISTS teacher_labels (
  id             INTEGER PRIMARY KEY,
  run_id         INTEGER REFERENCES learning_runs(id) ON DELETE CASCADE,
  content_id     INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  content_hash   TEXT,                         -- content identity at labelling time
  round          INTEGER NOT NULL,
  backend        TEXT NOT NULL,
  model          TEXT NOT NULL,
  prompt_version TEXT NOT NULL,
  ok             INTEGER NOT NULL,
  label_json     TEXT,                         -- validated, closed-vocabulary label (teacher.validate)
  raw_text       TEXT,
  error          TEXT,
  seconds        REAL,
  verification_json TEXT,                      -- focused verification passes (pairwise / person)
  created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_teacher_content ON teacher_labels(content_id, model, prompt_version);
-- Provisional / derived labels with provenance. provenance: 'ai_teacher' | 'multi_model' | 'teacher_verified'
-- | 'human_group' (a person approved a group suggestion) | 'unresolved'. status: 'accepted' | 'rejected' |
-- 'pending' (queued for a person) | 'superseded'.
CREATE TABLE IF NOT EXISTS learning_labels (
  id             INTEGER PRIMARY KEY,
  run_id         INTEGER REFERENCES learning_runs(id) ON DELETE CASCADE,
  content_id     INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  round          INTEGER NOT NULL,
  provenance     TEXT NOT NULL,
  status         TEXT NOT NULL,
  root           TEXT,                         -- broad domain (hierarchy root key)
  node           TEXT,                         -- destination node key
  attributes_json TEXT,                        -- attribute values usable for attribute classifiers
  excluded_fields_json TEXT,                   -- unknown / not-applicable fields (never trained)
  weight         REAL NOT NULL DEFAULT 0,
  agreement_json TEXT,                         -- teacher vs trusted classifier vs detectors vs OCR
  reason         TEXT,
  teacher_label_id INTEGER REFERENCES teacher_labels(id) ON DELETE SET NULL,
  created_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_learning_labels ON learning_labels(content_id, status);
CREATE INDEX IF NOT EXISTS ix_learning_labels_run ON learning_labels(run_id, round, provenance);
-- Versioned experimental classifiers over frozen embeddings. status: 'candidate' | 'retained' | 'rejected' |
-- 'active' | 'retired'. Only an explicit person action makes a model 'active'.
CREATE TABLE IF NOT EXISTS learning_models (
  id             INTEGER PRIMARY KEY,
  run_id         INTEGER REFERENCES learning_runs(id) ON DELETE SET NULL,
  round          INTEGER NOT NULL,
  target         TEXT NOT NULL,                -- 'broad' | 'person_presence' | ...
  algo           TEXT NOT NULL,
  embedding_model TEXT NOT NULL,
  params_json    TEXT NOT NULL,
  blob           BLOB NOT NULL,
  training_json  TEXT NOT NULL,                -- counts by provenance / class, training digest
  metrics_json   TEXT NOT NULL,                -- grouped development validation vs human labels
  status         TEXT NOT NULL,
  decision_json  TEXT,                         -- why retained / rejected (regression checks)
  created_at     TEXT NOT NULL,
  activated_at   TEXT,
  deactivated_at TEXT
);
CREATE INDEX IF NOT EXISTS ix_learning_models ON learning_models(target, status);

-- ============================================================================ v13: hybrid vision intelligence
-- Visual observations from the local vision model, kept apart from manual labels and from experimental training
-- labels. Keyed by content hash + model + runtime + method version + resolution: observations stay valid when
-- rules, taxonomy or preferences change and are recomputed only when one of these inputs changes.
CREATE TABLE IF NOT EXISTS visual_observations (
  id              INTEGER PRIMARY KEY,
  content_id      INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  content_hash    TEXT NOT NULL,
  model           TEXT NOT NULL,
  runtime         TEXT NOT NULL,               -- e.g. 'llama.cpp b13053'
  method          TEXT NOT NULL,               -- 'staged' | 'focused' | 'verify_pair' | 'verify_person' ...
  method_version  TEXT NOT NULL,
  resolution      INTEGER NOT NULL,            -- longest side of the image the model saw
  image_source    TEXT NOT NULL,               -- 'thumbnail' | 'original'
  ok              INTEGER NOT NULL,
  observation_json TEXT NOT NULL,              -- kind, visible content, broad, specific, attributes, alternatives,
                                               -- evidence or verification outcome; never a human label
  broad           TEXT,
  node            TEXT,
  seconds         REAL,
  created_at      TEXT NOT NULL,
  UNIQUE(content_hash, model, method, method_version, resolution)
);
CREATE INDEX IF NOT EXISTS ix_visual_obs_content ON visual_observations(content_id, method);
-- A hybrid analysis run (job kind 'hybrid'). status: 'running' | 'completed' | 'failed' | 'cancelled' |
-- 'stopped' (budget) | 'active' | 'rolled_back'. Only an explicit person action makes a completed run active.
CREATE TABLE IF NOT EXISTS hybrid_runs (
  id            INTEGER PRIMARY KEY,
  job_id        INTEGER REFERENCES jobs(id) ON DELETE SET NULL,
  mode          TEXT NOT NULL,                 -- 'fast' | 'balanced' | 'deep'
  status        TEXT NOT NULL,
  phase         TEXT,
  config_json   TEXT NOT NULL,
  progress_json TEXT,
  summary_json  TEXT,
  created_at    TEXT NOT NULL,
  updated_at    TEXT NOT NULL,
  activated_at  TEXT,
  deactivated_at TEXT
);
-- Versioned hybrid classification proposals, separate from the trusted classifier until explicitly activated.
-- decision: 'keep' (no teacher evidence / not escalated) | 'confirm' | 'refine' | 'fill' | 'correct' |
--           'unresolved' | 'human' (a human decision exists and wins) | 'blocked' (strict exclusion)
-- review_state: 'auto' | 'approved' | 'rejected' | 'corrected' | 'excluded' (group review; never 'verified')
CREATE TABLE IF NOT EXISTS hybrid_proposals (
  run_id         INTEGER NOT NULL REFERENCES hybrid_runs(id) ON DELETE CASCADE,
  content_id     INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  trusted_node   TEXT,
  trusted_status TEXT,
  teacher_node   TEXT,
  proposed_node  TEXT,
  decision       TEXT NOT NULL,
  reason         TEXT,
  evidence_json  TEXT NOT NULL,                -- observations used, contradictions, alternatives, verification
  passes         INTEGER NOT NULL DEFAULT 0,
  review_state   TEXT NOT NULL DEFAULT 'auto',
  review_node    TEXT,                         -- destination chosen in group review (corrected)
  review_json    TEXT,                         -- group id, attribute corrections, reviewed_at
  updated_at     TEXT NOT NULL,
  PRIMARY KEY(run_id, content_id)
);
CREATE INDEX IF NOT EXISTS ix_hybrid_proposals ON hybrid_proposals(run_id, decision, review_state);

-- v0.5.0 Phase 1: image intelligence produced by an external (hosted) vision agent that inspected a reduced,
-- EXIF-stripped copy. Descriptive AI output only: never a human label, never training data, never a folder decision.
CREATE TABLE IF NOT EXISTS external_analyses (
  id              INTEGER PRIMARY KEY,
  content_id      INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  content_hash    TEXT NOT NULL,
  provider        TEXT NOT NULL,               -- e.g. 'anthropic'
  model           TEXT NOT NULL,               -- e.g. 'claude-opus-5-5'
  prompt_version  TEXT NOT NULL,
  batch           INTEGER,
  resolution      INTEGER NOT NULL,            -- longest side of the copy the agent saw
  image_type      TEXT,
  category        TEXT,                        -- the agent's suggested category (free-form, not the taxonomy)
  subcategory     TEXT,
  description     TEXT,
  tags_json       TEXT NOT NULL DEFAULT '[]',
  suggested_name  TEXT,
  uncertainty     TEXT,                        -- 'low' | 'medium' | 'high'
  record_json     TEXT NOT NULL,               -- the full validated record
  imported_at     TEXT NOT NULL,
  UNIQUE(content_hash, provider, model, prompt_version)
);
CREATE INDEX IF NOT EXISTS ix_external_analyses_content ON external_analyses(content_id);
-- Proposed folder assignment derived from external intelligence + a consolidated hierarchy. A proposal only:
-- human decisions (content_organization, confirmed labels) are never overwritten and nothing is copied from here
-- without an explicitly approved export.
CREATE TABLE IF NOT EXISTS external_assignments (
  content_id      INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
  taxonomy_version TEXT NOT NULL,
  folder          TEXT,                        -- POSIX relative folder; NULL = unresolved
  status          TEXT NOT NULL,               -- 'assigned' | 'unresolved' | 'not_analysed' | 'human' (a human decision exists)
  reason          TEXT,
  file_stem       TEXT,                        -- proposed descriptive filename stem (no extension)
  updated_at      TEXT NOT NULL,
  PRIMARY KEY(content_id, taxonomy_version)
);
-- Owner edits of the proposed organization (made in the AI Organization page). Applied last by every
-- regeneration, independent of taxonomy version and of the AI records; never written by automation.
CREATE TABLE IF NOT EXISTS external_edits (
  content_id      INTEGER PRIMARY KEY REFERENCES contents(id) ON DELETE CASCADE,
  folder          TEXT,                        -- owner-chosen folder (NULL = keep the proposal)
  file_stem       TEXT,                        -- owner-chosen filename stem (NULL = keep the proposal)
  updated_at      TEXT NOT NULL
);
-- Owner folder renames (prefix -> prefix), applied to every proposed and owner-chosen folder.
CREATE TABLE IF NOT EXISTS external_folder_renames (
  from_path       TEXT PRIMARY KEY,
  to_path         TEXT NOT NULL,
  updated_at      TEXT NOT NULL
);
