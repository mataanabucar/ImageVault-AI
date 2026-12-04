import { ApiError, api } from "./client";
import type { ArchiveOrganization, NamingOptions, ReviewQueue, Scope } from "./types";

/** Organization projects + review summary (v0.4.0 M4 contract). Separate module so the core client stays untouched. */
export type ProjectStepId = "sources" | "criteria" | "processing" | "run" | "review" | "organize" | "preview" | "archive" | "verify" | "done";
export interface ProjectCriteria {
  formats?: string[] | null; min_width?: number | null; min_height?: number | null; include_folders?: string[]; exclude_folders?: string[];
}
export interface ProjectProcessing { mode?: "fast" | "balanced" | "advanced"; dedup?: boolean; classify?: boolean; faces?: boolean; ocr?: boolean; captions?: boolean }
export interface EditableProjectState {
  source_ids?: number[]; criteria?: ProjectCriteria; processing?: ProjectProcessing;
  organize?: { organization?: ArchiveOrganization; naming?: NamingOptions }; preset?: string | null;
}
export interface ProjectState extends EditableProjectState { run?: { job_ids?: number[] } }
export interface Project {
  id: number; name: string; step: ProjectStepId; status: "active" | "paused" | "completed" | "archived";
  state: ProjectState; archive_id: number | null; archive_scope: Scope | null; created_at?: string; updated_at?: string;
}
export interface ProjectPatch { name?: string; step?: ProjectStepId; state?: EditableProjectState; status?: Project["status"]; archive_id?: number | null }
export interface ProjectPreset { id: string; name: string; description?: string; criteria?: ProjectCriteria; processing?: ProjectProcessing }
export interface ProjectStatus {
  step: string; steps: { id: string; state: "todo" | "active" | "done" | "blocked"; summary?: string | null }[];
  jobs?: { id: number; kind?: string; state?: string }[]; review_counts?: Record<string, number>; archive?: { id: number | null; status?: string | null } | null;
}
export interface ReviewKind { kind: string; label: string; count: number; link?: string }

async function call<R>(method: string, path: string, body?: unknown): Promise<R> {
  let res: Response;
  try {
    res = await fetch("/api" + path, { method, headers: body !== undefined ? { "Content-Type": "application/json" } : undefined, body: body !== undefined ? JSON.stringify(body) : undefined });
  } catch { throw new ApiError(0, "Backend unreachable (is it running?)"); }
  if (!res.ok) {
    let msg = res.statusText || `HTTP ${res.status}`; let detail: unknown;
    try { const j = await res.json(); detail = j?.detail; msg = typeof j?.detail === "string" ? j.detail : j?.detail?.message ?? (j?.detail ? JSON.stringify(j.detail) : msg); } catch { /* ignore */ }
    throw new ApiError(res.status, msg, detail);
  }
  if (res.status === 204 || !(res.headers.get("content-type") ?? "").includes("json")) return undefined as R;
  return (await res.json()) as R;
}

const qsIds = (ids?: number[]) => (ids && ids.length ? `?source_ids=${ids.join(",")}` : "");

export const projectsApi = {
  list: () => call<Project[]>("GET", "/projects"),
  presets: () => call<ProjectPreset[]>("GET", "/projects/presets"),
  get: (id: number) => call<Project>("GET", `/projects/${id}`),
  create: (b: { name: string; preset?: string }) => call<Project>("POST", "/projects", b),
  patch: (id: number, b: ProjectPatch) => call<Project>("PATCH", `/projects/${id}`, b),
  remove: (id: number) => call<void>("DELETE", `/projects/${id}`),
  status: (id: number) => call<ProjectStatus>("GET", `/projects/${id}/status`),
  run: (id: number) => call<ProjectStatus>("POST", `/projects/${id}/run`, {}),
  reviewSummary: async (ids?: number[]): Promise<ReviewKind[]> => {
    try {
      const r = await call<{ kinds: ReviewKind[] }>("GET", `/review/summary${qsIds(ids)}`);
      return r.kinds ?? [];
    } catch (e) {
      if (!(e instanceof ApiError && e.missing)) throw e;
      const q: ReviewQueue = await api.reviewQueue();
      const rows: [string, string, number | undefined][] = [
        ["uncertain_duplicates", "Uncertain duplicates", q.uncertain_duplicates], ["category_conflicts", "Category conflicts", q.category_conflicts],
        ["ambiguous_categories", "Ambiguous categories", q.ambiguous_categories], ["unnamed_people", "Unnamed people", q.unnamed_people],
        ["failed_files", "Failed files", q.failed_files],
      ];
      return rows.map(([kind, label, n]) => ({ kind, label, count: n ?? 0 }));
    }
  },
};

export const STEP_LABELS: [ProjectStepId, string][] = [
  ["sources", "Sources"], ["criteria", "Criteria"], ["processing", "Processing"], ["run", "Run"], ["review", "Review"],
  ["organize", "Organize"], ["preview", "Preview"], ["archive", "Archive"], ["verify", "Verify"], ["done", "Done"],
];
export const isProjectActive = (p: Project) => p.status === "active" || p.status === "paused";
