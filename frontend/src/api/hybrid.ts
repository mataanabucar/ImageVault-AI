import { ApiError } from "./client";

/** Hybrid analysis (v0.5.0 experimental): unattended teacher-assisted reclassification proposals. */
export type HybridMode = "fast" | "balanced" | "deep";
export type HybridScopeKind = "library" | "sources" | "new" | "needs_review" | "domains" | "nodes" | "conflicts" | "ids";
export type Decision = "keep" | "confirm" | "refine" | "fill" | "correct" | "unresolved" | "blocked";

export interface Resources { available_mb?: number; self_rss_mb?: number; llama_ws_mb?: number; llama_private_mb?: number; gpu_used_mb?: number }
export interface HybridTeacher {
  url?: string; available: boolean; model?: string; slots?: number; runtime?: string; authenticated?: boolean; instructions?: string; resources?: Resources;
}
export interface HybridProgress {
  phase?: string; scope?: unknown; protected_excluded?: number; eligible?: number; selected?: number; done?: number; cached?: number; analyzed?: number; failures?: number;
  decisions?: Record<string, number>; kept_without_teacher?: number;
  calls?: { staged?: number; focused?: number; verify_pair?: number; verify_person?: number; hires?: number };
  workers?: number; memory?: Resources; images_per_minute?: number | null; runtime?: { slots?: number; runtime?: string };
}
export interface HybridSummary {
  images?: number; decisions?: Record<string, number>; proposed_changes?: number; transitions?: Record<string, number>; before?: unknown; after?: unknown;
  teacher_passes?: number; stop_reason?: string; timings?: Record<string, number>; runtime_s?: number; resources?: { peak?: Resources }; escalation?: unknown; error?: string;
}
export interface HybridRun {
  id: number; job_id?: number | null; mode: HybridMode; status: string; phase?: string; config?: Record<string, unknown>;
  progress?: HybridProgress; summary?: HybridSummary; created_at?: string; updated_at?: string; activated_at?: string | null; deactivated_at?: string | null;
}
export interface HybridRunDetail extends HybridRun {
  job?: { id: number; state: string; stage?: string | null; done?: number; total?: number | null; message?: string | null } | null;
  counts?: HybridSummary; activatable?: boolean;
}
export interface HybridStatus {
  teacher: HybridTeacher; active_run: number | null; modes: Record<HybridMode, string>;
  observations?: { total: number; images: number }; runs: HybridRun[]; note?: string;
}
export interface Budgets { max_images: number; max_verifications: number; max_hires: number; max_runtime_s: number; ram_mb: number; min_free_ram_mb: number; vram_mb: number }
export interface HybridRunRequest {
  mode: HybridMode;
  scope: { kind: HybridScopeKind; source_ids?: number[]; folder?: string | null; domains?: string[]; nodes?: string[]; content_ids?: number[] };
  budgets: Budgets; parallel: "auto" | number; hires: boolean; order: "diverse" | "id"; activation_include_auto: boolean;
}
export interface Observation {
  method?: string; resolution?: string; image_source?: string; ok?: boolean; broad?: string; node?: string; image_kind?: string; specific?: string;
  visible_content?: string; evidence?: string[]; alternative?: string; winner?: string; consistent?: boolean; answer?: string; error?: string; cached?: boolean;
  self_reported_confidence?: number | string | null;
}
export interface Proposal {
  content_id: number; trusted_node?: string | null; trusted_status?: string | null; teacher_node?: string | null; proposed_node?: string | null;
  decision: Decision; reason?: string | null; passes?: number; review_state?: string; review_node?: string | null; human_node?: string | null;
  effective_node?: string | null; candidate_node?: string | null; contradictions?: string[]; alternatives?: string[]; escalation?: unknown; cached?: boolean;
  observations?: Record<string, Observation>;
}
export interface PreviewChild { key: string; folder?: string; before: number; after: number }
export interface PreviewNode extends PreviewChild { children?: PreviewChild[] }
export interface Preview { tree: PreviewNode[]; moves: Record<string, number>; changed?: number; note?: string }
export interface HGroup {
  id: string | number; target?: string | null; size: number; visual?: unknown; members: number[]; representatives: number[]; exceptions?: number[];
  disagreements?: number; decisions?: Record<string, number>; trusted?: Record<string, number>;
  examples?: { content_id: number; visible?: string; trusted_node?: string | null; decision?: string; contradictions?: string[] }[];
}
export interface GroupReviewBody {
  members: number[]; action: "approve" | "reject" | "correct" | "leave"; node?: string; exclude?: number[]; attributes?: Record<string, string>; group_id?: string | number;
}

async function call<R>(method: string, path: string, body?: unknown): Promise<R> {
  let res: Response;
  try {
    res = await fetch("/api" + path, { method, headers: body !== undefined ? { "Content-Type": "application/json" } : undefined, body: body !== undefined ? JSON.stringify(body) : undefined });
  } catch { throw new ApiError(0, "Backend unreachable (is it running?)"); }
  if (!res.ok) {
    let msg = res.statusText || `HTTP ${res.status}`;
    let detail: unknown;
    try {
      const j = await res.json(); detail = j?.detail;
      if (typeof j?.detail === "string") msg = j.detail;
      else if (j?.detail) msg = JSON.stringify(j.detail);
    } catch { /* ignore */ }
    throw new ApiError(res.status, msg, detail);
  }
  return (await res.json()) as R;
}
const qs = (o: Record<string, unknown>) => {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(o)) if (v !== undefined && v !== null && v !== "") p.set(k, String(v));
  const s = p.toString();
  return s ? "?" + s : "";
};

export const hybridApi = {
  status: () => call<HybridStatus>("GET", "/hybrid/status"),
  startRun: (b: HybridRunRequest) => call<{ run_id: number; job_id: number }>("POST", "/hybrid/runs", b),
  runs: () => call<{ runs: HybridRun[] }>("GET", "/hybrid/runs"),
  run: (id: number) => call<HybridRunDetail>("GET", `/hybrid/runs/${id}`),
  proposals: (id: number, q: { decision?: string; changed_only?: boolean; review_state?: string; limit?: number; offset?: number }) =>
    call<{ items: Proposal[]; total: number }>("GET", `/hybrid/runs/${id}/proposals${qs(q)}`),
  preview: (id: number) => call<Preview>("GET", `/hybrid/runs/${id}/preview`),
  groups: (id: number, q: { only_disagreements?: boolean; include_reviewed?: boolean; limit?: number }) =>
    call<{ groups: HGroup[]; total: number; note?: string }>("GET", `/hybrid/runs/${id}/groups${qs(q)}`),
  reviewGroup: (id: number, b: GroupReviewBody) =>
    call<{ updated: number; excluded: number; state: string }>("POST", `/hybrid/runs/${id}/groups/review`, b),
  activate: (id: number) => call<{ active: unknown; changed?: number; archive_previews?: unknown }>("POST", `/hybrid/runs/${id}/activate`, {}),
  rollback: () => call<{ rolled_back: unknown; active: null }>("POST", "/hybrid/rollback", {}),
};

export const DECISION_LABEL: Record<Decision, string> = {
  keep: "Unchanged", confirm: "Agrees", refine: "More specific", fill: "Fills abstention",
  correct: "Proposed correction", unresolved: "Unresolved", blocked: "Blocked (person rule)",
};
