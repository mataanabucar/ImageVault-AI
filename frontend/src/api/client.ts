import type * as T from "./types";

export class ApiError extends Error {
  status: number;
  detail?: unknown;
  constructor(status: number, message: string, detail?: unknown) { super(message); this.status = status; this.detail = detail; }
  /** detail.code for structured errors such as plan_stale. */
  get code(): string | undefined { const d = this.detail as { code?: string } | undefined; return d && typeof d === "object" ? d.code : undefined; }
  get safety() { return this.message.startsWith("SAFETY:"); }
  get missing() { return this.status === 404 || this.status === 405 || this.status === 501 || this.status === 0; }
}

const BASE = "/api";

async function req<R>(method: string, path: string, body?: unknown, form?: FormData, signal?: AbortSignal): Promise<R> {
  let res: Response;
  let detail: unknown;
  try {
    res = await fetch(BASE + path, {
      method,
      headers: body !== undefined ? { "Content-Type": "application/json" } : undefined,
      body: form ?? (body !== undefined ? JSON.stringify(body) : undefined),
      signal,
    });
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError(0, "Backend unreachable (is it running?)");
  }
  if (!res.ok) {
    let msg = res.statusText || `HTTP ${res.status}`;
    try {
      const j = await res.json();
      detail = j?.detail;
      if (typeof j?.detail === "string") msg = j.detail;
      else if (typeof j?.detail?.message === "string") msg = j.detail.message;
      else if (j?.detail) msg = JSON.stringify(j.detail);
    } catch { /* ignore */ }
    throw new ApiError(res.status, msg, detail);
  }
  if (res.status === 204) return undefined as R;
  const ct = res.headers.get("content-type") ?? "";
  if (!ct.includes("json")) return undefined as R;
  return (await res.json()) as R;
}

const qs = (o: Record<string, unknown>) => {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(o)) if (v !== undefined && v !== null && v !== "") p.set(k, String(v));
  const s = p.toString();
  return s ? "?" + s : "";
};
const get = <R,>(p: string) => req<R>("GET", p);
const post = <R,>(p: string, b?: unknown) => req<R>("POST", p, b ?? {});
const patch = <R,>(p: string, b: unknown) => req<R>("PATCH", p, b);
const put = <R,>(p: string, b: unknown) => req<R>("PUT", p, b);
const del = <R,>(p: string) => req<R>("DELETE", p);

export const api = {
  health: () => get<T.Health>("/health"),
  system: () => get<T.SystemMetrics>("/system"),
  settings: () => get<T.SettingsMap>("/settings"),
  putSettings: (s: T.SettingsMap) => put<T.SettingsMap>("/settings", s),
  stats: () => get<T.Stats>("/stats"),
  activity: (level?: string, limit = 200) => get<T.ActivityEntry[]>("/activity" + qs({ level, limit })),
  resetPreview: () => get<T.ResetPreview>("/system/reset-preview"),
  performance: () => get<T.PerformanceOverview>("/system/performance"),
  applyProfile: (profile: string) => post<T.SettingsMap>("/system/performance/profile", { profile }),
  startBenchmark: () => post<T.Job>("/system/benchmark"),
  stages: () => get<T.StageSnapshot>("/system/stages"),
  resetAll: (b: T.ResetRequest) => post<T.ResetResult>("/system/reset", b),

  sources: () => get<T.Source[]>("/sources"),
  addSource: (b: T.SourceIn) => post<T.Source>("/sources", b),
  patchSource: (id: number, b: T.SourcePatch) => patch<T.Source>(`/sources/${id}`, b),
  deleteSource: (id: number) => del<void>(`/sources/${id}`),
  pickFolders: (b: T.PickFoldersRequest) => post<T.PickFoldersResponse>("/fs/pick-folders", b),
  addSourcesBatch: (b: T.SourceBatchRequest) => post<T.SourceBatchResponse>("/sources/batch", b),
  browse: (path?: string | null) => get<T.FsBrowse>("/fs/browse" + qs({ path })),

  scan: (b: T.ScanRequest) => post<T.Job>("/scan", b),
  jobs: (limit = 50) => get<T.Job[]>("/jobs" + qs({ limit })),
  job: (id: number) => get<T.Job>(`/jobs/${id}`),
  jobErrors: (id: number) => get<T.JobError[]>(`/jobs/${id}/errors`),
  jobAction: (id: number, a: "pause" | "resume" | "cancel") => post<T.Job>(`/jobs/${id}/${a}`),

  queryImages: (q: T.ImageQuery) => post<T.ImagePage>("/images/query", q),
  content: (id: number) => get<T.ImageDetail>(`/contents/${id}`),
  override: (b: T.OverrideRequest) => post<{ updated: number }>("/files/override", b),

  rules: () => get<T.Rule[]>("/rules"),
  addRule: (b: T.RuleIn) => post<T.Rule>("/rules", b),
  patchRule: (id: string, b: T.RulePatch) => patch<T.Rule>(`/rules/${encodeURIComponent(id)}`, b),
  deleteRule: (id: string) => del<void>(`/rules/${encodeURIComponent(id)}`),
  testRule: (path: string) => post<T.RuleTestResult>("/rules/test", { path }),
  overrides: () => get<T.FolderOverride[]>("/overrides"),
  addOverride: (b: T.FolderOverrideIn) => post<T.FolderOverride>("/overrides", b),
  deleteOverride: (id: number) => del<void>(`/overrides/${id}`),
  excludedDirs: (offset = 0, limit = 200) => get<{ items: T.ExcludedDir[]; total: number }>("/exclusions/dirs" + qs({ offset, limit })),
  excludedFiles: (offset = 0, limit = 200) => get<T.ImagePage>("/exclusions/files" + qs({ offset, limit })),

  dupSummary: () => get<T.DupSummary>("/duplicates/summary"),
  dupGroups: (p: { kind?: string; status?: string; offset?: number; limit?: number; expand?: boolean }) =>
    get<T.DupGroupPage>("/duplicates/groups" + qs({ ...p, expand: p.expand ? 1 : undefined })),
  dupGroup: (id: number) => get<T.DupGroup>(`/duplicates/groups/${id}`),
  dupDecision: (id: number, b: T.DupDecision) => post<T.DupGroup>(`/duplicates/groups/${id}/decision`, b),
  bulkPreview: (b: T.BulkReviewRequest) => post<T.BulkReviewPreview>("/duplicates/bulk-review/preview", b),
  bulkApply: (b: T.BulkReviewRequest & { token: string; confirm: boolean }) => post<T.BulkReviewResult>("/duplicates/bulk-review/apply", b),
  bulkBatches: () => get<T.BulkReviewBatch[]>("/duplicates/bulk-review/batches"),
  bulkUndo: (batch_id: string) => post<{ batch_id: string; restored: number; skipped_changed: number }>("/duplicates/bulk-review/undo", { batch_id }),
  runDedup: () => post<T.Job>("/dedup/run"),
  autoDecidePreview: (b: T.AutoDecideRequest) => post<T.AutoDecidePreview>("/duplicates/auto-decide/preview", b),
  autoDecideApply: (b: { plan_id: number | string | null | undefined; token: string; confirm: true }) => post<T.AutoDecideResult>("/duplicates/auto-decide/apply", b),

  planExport: (b: T.ExportRequest) => post<T.Export>("/exports/plan", b),
  exports: () => get<T.Export[]>("/exports"),
  exportById: (id: number) => get<T.Export>(`/exports/${id}`),
  exportItems: (id: number, status?: string, offset = 0, limit = 200) =>
    get<{ items: T.ExportItem[]; total: number }>(`/exports/${id}/items` + qs({ status, offset, limit })),
  executeExport: (id: number, confirm = false) => post<T.Job>(`/exports/${id}/execute` + qs({ confirm: confirm ? 1 : undefined })),
  quarantinePlan: () => post<T.QuarantinePlan>("/exports/quarantine-plan"),
  naming: (id: number) => get<T.NamingSummary>(`/exports/${id}/naming`),
  putNaming: (id: number, o: T.NamingOptions) => put<T.NamingSummary>(`/exports/${id}/naming`, o),
  namingItems: (id: number, filter = "all", offset = 0, limit = 100) =>
    get<{ items: T.NamingItem[]; total: number }>(`/exports/${id}/naming/items` + qs({ filter, offset, limit })),
  patchNamingItem: (id: number, itemId: number, b: { mode: "auto" | "manual" | "original"; name?: string | null }) =>
    patch<T.NamingItem>(`/exports/${id}/naming/items/${itemId}`, b),
  generateNames: (id: number, b: { force?: boolean; item_ids?: number[] | null }) => post<T.Job>(`/exports/${id}/naming/generate`, b),
  restoreNames: (id: number) => post<T.NamingSummary>(`/exports/${id}/naming/restore`),

  categories: () => get<T.Category[]>("/categories"),
  addCategory: (b: T.CategoryIn) => post<T.Category>("/categories", b),
  patchCategory: (id: number, b: T.CategoryPatch) => patch<T.Category>(`/categories/${id}`, b),
  deleteCategory: (id: number) => del<void>(`/categories/${id}`),
  bulkCategory: (b: T.BulkCategoryRequest) => post<{ updated: number }>("/categories/bulk", b),
  previewCategory: (b: { category_id?: number; draft: T.CategoryDraft; sample_per_tier?: number; content_ids?: number[] }) => post<T.CategoryPreview>("/categories/preview", b),
  addCategoryReference: (id: number, content_id: number, polarity: "positive" | "negative") => post<unknown>(`/categories/${id}/references`, { content_id, polarity }),
  removeCategoryReference: (id: number, content_id: number) => del<unknown>(`/categories/${id}/references` + qs({ content_id })),
  orgGet: (cid: number) => get<T.OrgInfo>(`/organization/${cid}`),
  orgPut: (cid: number, b: { primary_category_id: number | null; subcategory_id: number | null }) => put<T.OrgInfo>(`/organization/${cid}`, b),
  orgBulk: (b: { content_ids: number[]; primary_category_id: number | null; subcategory_id?: number | null }) => post<{ updated?: number }>("/organization/bulk", b),
  tagAdd: (cid: number, tag: string) => post<unknown>(`/tags/${cid}`, { tags: [tag] }),
  tagRemove: (cid: number, tag: string) => del<unknown>(`/tags/${cid}` + qs({ tag })),
  tagsBulk: (b: { content_ids: number[]; add?: string[]; remove?: string[] }) => post<{ content_ids?: number[]; added?: number; removed?: number }>("/tags/bulk", b),
  orgMappings: (archive_id?: number | null) => get<T.OrgMapping[]>("/organization/mappings" + qs({ archive_id })),
  orgMappingsPut: (maps: { category_id: number; template: string }[], archive_id?: number | null) => put<T.OrgMapping[]>("/organization/mappings" + qs({ archive_id }), maps),
  orgPreview: (archive_id?: number | null, limit = 50) => get<T.OrgPreview>("/organization/preview" + qs({ archive_id, limit })),
  applyCategory: (id: number) => post<T.Job>(`/categories/${id}/apply`),
  categoryConflicts: (id: number) => get<T.CategoryConflict[]>(`/categories/${id}/conflicts`),
  categoryFeedback: (id: number, content_id: number, verdict: "confirm" | "reject") => post<unknown>(`/categories/${id}/feedback`, { content_id, verdict }),
  aiActions: (content_ids?: number[]) => get<T.AiAction[]>("/ai/actions" + qs({ content_ids: content_ids?.length ? content_ids.join(",") : undefined })),
  runAiAction: (id: string, b: T.AiActionRun) => post<T.Job>(`/ai/actions/${encodeURIComponent(id)}/run`, b),
  aiStatus: () => get<T.AiStatus>("/ai/status"),
  aiRun: () => post<T.Job>("/ai/run"),
  aiRescore: () => post<T.Job>("/ai/run", { rescore: true }),
  searchSemantic: (query: string, filter?: T.ImageQuery, limit = 200) =>
    post<{ items: T.ImageItem[] }>("/search/semantic", { query, filter, limit }),
  searchImageById: (content_id: number, filter?: T.ImageQuery, limit = 200) =>
    post<{ items: T.ImageItem[] }>("/search/image", { content_id, filter, limit }),
  searchImageFile: (file: File, limit = 200) => {
    const f = new FormData();
    f.append("file", file);
    f.append("limit", String(limit));
    return req<{ items: T.ImageItem[] }>("POST", "/search/image", undefined, f);
  },
  clusters: () => get<T.FaceCluster[]>("/people/clusters"),
  renameCluster: (id: number, name: string) => patch<T.FaceCluster>(`/people/clusters/${id}`, { name }),
  clusterFaces: (id: number) => get<T.Face[]>(`/people/clusters/${id}/faces`),
  assignFace: (faceId: number, cluster_id: number) => post<T.Face>(`/people/faces/${faceId}/assign`, { cluster_id }),

  // ---- v0.3.0 ----
  libraries: () => get<T.LibraryList>("/libraries"),
  createLibrary: (name: string) => post<T.Library>("/libraries", { name }),
  renameLibrary: (id: string, name: string) => patch<T.Library>(`/libraries/${encodeURIComponent(id)}`, { name }),
  activateLibrary: (id: string) => post<{ active: string }>(`/libraries/${encodeURIComponent(id)}/activate`),
  unregisterLibrary: (id: string) => del<void>(`/libraries/${encodeURIComponent(id)}`),
  crossDupStart: (library_ids: string[], mode: "exact" | "visual") => post<T.Job>("/libraries/cross-duplicates", { library_ids, mode }),
  crossDupResult: (jobId: number) => get<{ items: T.CrossDupItem[] }>(`/libraries/cross-duplicates/${jobId}`),
  backups: () => get<T.Backup[]>("/backups"),
  createBackup: (label?: string) => post<T.Backup>("/backups", label ? { label } : {}),
  restoreBackup: (name: string) => post<{ restored: string; pre_restore_backup: string }>(`/backups/${encodeURIComponent(name)}/restore`, { confirm: name }),

  aiModels: () => get<T.AiModel[]>("/ai/models"),
  installModel: (id: string) => post<T.Job>(`/ai/models/${id}/install`),
  unloadModels: () => post<{ unloaded: string[] }>("/ai/models/unload"),
  removeModel: (id: string) => del<{ removed: boolean; freed_bytes: number }>(`/ai/models/${id}`),
  selectModel: (role: string, id: string) => post<T.SettingsMap>("/ai/models/select", { role, id }),
  aiAnalyze: (content_ids: number[], detailed = true) => post<T.Job>("/ai/analyze", { content_ids, detailed }),
  explain: (id: number) => get<T.Explain>(`/ai/explain/${id}`),
  search: (b: T.SearchRequest, signal?: AbortSignal) => req<T.SearchResult>("POST", "/search", b, undefined, signal),

  splitCluster: (cid: number, face_ids: number[]) => post<T.FaceCluster>(`/people/clusters/${cid}/split`, { face_ids }),
  unassignFace: (fid: number) => post<T.Face>(`/people/faces/${fid}/unassign`),
  ignoreFace: (fid: number, ignored: boolean) => post<T.Face>(`/people/faces/${fid}/ignore`, { ignored }),
  recluster: () => post<T.Job>("/people/recluster"),
  clusterSuggestions: (cid: number) => get<T.Face[]>(`/people/clusters/${cid}/suggestions`),

  savedSearches: () => get<T.SavedSearch[]>("/saved-searches"),
  addSavedSearch: (b: { name: string; kind: string; query: Record<string, unknown>; pinned?: boolean }) => post<T.SavedSearch>("/saved-searches", b),
  patchSavedSearch: (id: number, b: { name?: string; pinned?: boolean; query?: Record<string, unknown> }) => patch<T.SavedSearch>(`/saved-searches/${id}`, b),
  deleteSavedSearch: (id: number) => del<void>(`/saved-searches/${id}`),

  workflow: () => get<{ stages: T.WorkflowStages }>("/workflow"),
  putWorkflow: (stages: T.WorkflowStages) => put<{ stages: T.WorkflowStages }>("/workflow", { stages }),
  runWorkflow: (source_ids?: number[]) => post<T.Job>("/workflow/run", source_ids ? { source_ids } : {}),
  reviewQueue: () => get<T.ReviewQueue>("/workflow/review-queue"),

  archives: () => get<T.ManagedArchive[]>("/archives"),
  archive: (id: number) => get<T.ManagedArchive>(`/archives/${id}`),
  setArchiveFilename: (archiveId: number, contentId: number, name: string | null) =>
    put<{ name: string | null }>(`/archives/${archiveId}/filenames/${contentId}`, { name }),
  createArchive: (b: T.ArchiveCreate) => post<T.ManagedArchive>("/archives", b),
  patchArchive: (id: number, b: T.ArchivePatch) => patch<T.ManagedArchive>(`/archives/${id}`, b),
  deleteArchive: (id: number) => del<{ id: number; unregistered: boolean; files_touched: number }>(`/archives/${id}`),
  archiveAdoptPreview: (b: T.AdoptPreviewRequest) => post<T.Job>("/archives/adopt/preview", b),
  archiveAdoptResult: (jobId: number, cls?: string, limit?: number, offset?: number) => get<T.AdoptResult>(`/archives/adopt/${jobId}` + qs({ class: cls, limit, offset })),
  archiveAdoptApply: (jobId: number, b: { name?: string; claim_rel_paths: string[]; claim_all_verified: boolean; confirm: true }) => post<T.ManagedArchive & { adoption: T.AdoptApplyReport }>(`/archives/adopt/${jobId}/apply`, b),
  archivePlan: (id: number) => post<T.Job>(`/archives/${id}/plan`, { verify: false }),
  archivePlanGet: (id: number, planId: number, op?: string, offset?: number, limit?: number, status?: string) =>
    get<T.ArchivePlan>(`/archives/${id}/plans/${planId}` + qs({ op, status, offset, limit })),
  archivePlanOps: (id: number, planId: number, b: { op_ids: number[]; selected?: boolean; postponed?: boolean }) => patch<{ plan_id: number; updated: number; selected: Record<string, number>; token?: string | null }>(`/archives/${id}/plans/${planId}/ops`, b),
  archiveExecute: (id: number, planId: number, token: string) => post<T.Job>(`/archives/${id}/plans/${planId}/execute`, { token, confirm: true }),
  archiveHistory: (id: number) => get<T.ArchiveHistory>(`/archives/${id}/history`),
  archiveRestore: (id: number, entryId: number) => post<{ entry_id: number; state: string | null; rel_path: string | null; result: unknown }>(`/archives/${id}/quarantine/${entryId}/restore`, { confirm: true }),
  archiveUndo: (id: number, planId: number) => post<T.Job>(`/archives/${id}/plans/${planId}/undo`, { confirm: true }),
  archiveVerifyEntries: (id: number) => post<T.Job>(`/archives/${id}/verify`),
  verifyArchive: (b: T.VerifyStart) => post<T.Job>("/archive/verify", b),
  verifications: () => get<T.Verification[]>("/archive/verifications"),
  verification: (id: number) => get<T.Verification>(`/archive/verifications/${id}`),
  verificationItems: (id: number, status?: string, offset = 0, limit = 200) =>
    get<{ items: T.VerificationItem[]; total: number }>(`/archive/verifications/${id}/items` + qs({ status, offset, limit })),

  storageSummary: () => get<T.StorageSummary>("/storage/summary"),
  storageRecs: (offset = 0, limit = 100) => get<T.StorageRecs>("/storage/recommendations" + qs({ offset, limit })),
  storageClear: (target: T.StorageTarget) => post<{ freed_bytes: number }>("/storage/clear", { target }),
};

export const verifyCsvUrl = (id: number) => `${BASE}/archive/verifications/${id}/report.csv`;
export const storageCsvUrl = () => `${BASE}/storage/recommendations.csv`;

export const thumbUrl = (contentId: number) => `${BASE}/thumbs/${contentId}`;
export const previewUrl = (contentId: number, max = 2048) => `${BASE}/contents/${contentId}/preview?max=${max}`;
export const faceCropUrl = (faceId: number) => `${BASE}/faces/${faceId}/crop`;

