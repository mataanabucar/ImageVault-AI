import { ApiError } from "./client";

export type ReviewKind =
  | "uncertain_duplicates" | "bulk_duplicates" | "category_conflicts" | "ambiguous_categories" | "uncertain_origin"
  | "unnamed_people" | "failed_files" | "archive_changes" | "archive_conflicts"
  | "hard_rejections" | "hierarchy_ambiguous" | "hierarchy_broad";

export const REVIEW_KINDS: ReviewKind[] = [
  "uncertain_duplicates", "bulk_duplicates", "category_conflicts", "ambiguous_categories", "hard_rejections",
  "hierarchy_ambiguous", "hierarchy_broad", "uncertain_origin",
  "unnamed_people", "failed_files", "archive_changes", "archive_conflicts",
];

export interface ReviewKindSummary { kind: ReviewKind | string; label: string; count: number; link?: string | null; informational?: boolean }
export interface ReviewQueue { category_id: number; name: string; count: number }
export interface ReviewSummary { kinds: ReviewKindSummary[] }
export interface ReviewItem {
  kind: string; key: string; content_id?: number | null; content_ids?: number[] | null; group_id?: number | null;
  category_id?: number | null; file_id?: number | null; source_id?: number | null; archive_id?: number | null; title: string; detail?: string | null; score?: number | null; created_at?: string | null;
}
export interface ReviewItemsPage { items: ReviewItem[]; total: number }
export type ReviewSort = "confidence" | "size" | "date" | "name";

async function call<R>(method: string, path: string, body?: unknown): Promise<R> {
  let res: Response;
  try {
    res = await fetch("/api" + path, { method, headers: body !== undefined ? { "Content-Type": "application/json" } : undefined, body: body !== undefined ? JSON.stringify(body) : undefined });
  } catch { throw new ApiError(0, "Backend unreachable (is it running?)"); }
  if (!res.ok) {
    let msg = res.statusText || `HTTP ${res.status}`; let detail: unknown;
    try { const j = await res.json(); detail = j?.detail; if (typeof j?.detail === "string") msg = j.detail; else if (j?.detail) msg = JSON.stringify(j.detail); } catch { /* ignore */ }
    throw new ApiError(res.status, msg, detail);
  }
  if (res.status === 204) return undefined as R;
  const ct = res.headers.get("content-type") ?? "";
  return ct.includes("json") ? ((await res.json()) as R) : (undefined as R);
}

const qs = (o: Record<string, unknown>) => {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(o)) if (v !== undefined && v !== null && v !== "") p.set(k, String(v));
  const s = p.toString();
  return s ? "?" + s : "";
};

export const reviewApi = {
  summary: (source_ids?: number[]) => call<ReviewSummary>("GET", "/review/summary" + qs({ source_ids: source_ids?.join(",") })),
  items: (p: { kind: string; sort?: string; source_ids?: number[]; limit?: number; offset?: number; category_id?: number | null }) =>
    call<ReviewItemsPage>("GET", "/review/items" + qs({ kind: p.kind, sort: p.sort, source_ids: p.source_ids?.join(","), limit: p.limit, offset: p.offset, category_id: p.category_id })),
  queues: (kind: string) => call<{ kind: string; queues: ReviewQueue[] }>("GET", "/review/queues" + qs({ kind })),
  dismiss: (kind: string, key: string, state: "dismissed" | "snoozed", until?: string) =>
    call<unknown>("POST", "/review/dismiss", { kind, key, state, until }),
  undismiss: (kind: string, key: string) =>
    call<unknown>("DELETE", `/review/dismiss/${encodeURIComponent(kind)}/${encodeURIComponent(key)}`),
};

export const KIND_HELP: Record<string, { label: string; empty: string; help: string }> = {
  uncertain_duplicates: { label: "Uncertain duplicates", empty: "No uncertain duplicate groups.", help: "Groups the app is not sure about. Confirm accepts the recommendation." },
  bulk_duplicates: { label: "Bulk duplicates", empty: "No high-confidence duplicates waiting.", help: "High-confidence groups that can be approved together." },
  category_conflicts: { label: "Category conflicts", empty: "No category conflicts.", help: "Images that match several categories." },
  ambiguous_categories: { label: "Ambiguous categories", empty: "No ambiguous category matches.", help: "Borderline category matches: confirm or reject." },
  uncertain_origin: { label: "Uncertain best original", empty: "No groups with an uncertain best original.", help: "Duplicate groups where the best original is unclear." },
  unnamed_people: { label: "Unnamed people", empty: "Every person cluster has a name.", help: "Name face clusters on the People page." },
  failed_files: { label: "Failed files", empty: "No failed files.", help: "Files that could not be decoded or read." },
  archive_changes: { label: "Archive changes", empty: "No pending archive changes.", help: "Pending operations in previewed plans." },
  archive_conflicts: { label: "Archive conflicts", empty: "No archive conflicts.", help: "Operations that need a decision before executing." },
  hard_rejections: { label: "Hard rejections", empty: "No hard rejections.", help: "Images a category rejected outright (people, excluded descriptions). Agree keeps the rejection; Assign anyway records a manual override." },
  hierarchy_ambiguous: { label: "Ambiguous images", empty: "No ambiguous images.", help: "No broad category is confident. Label them in Calibration." },
  hierarchy_broad: { label: "Broad category only", empty: "Every organized image has a specific subcategory.", help: "A broad category is reliable but the specific subcategory is uncertain; these are organized into the broad folder." },
};
