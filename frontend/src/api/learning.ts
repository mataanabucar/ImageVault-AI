import { ApiError } from "./client";

/** Autonomous Learning Center (v0.5.0 experimental). Separate module so the core client stays untouched. */
export type Strategy = "fast" | "balanced" | "deep";
export type Involvement = "minimal" | "balanced" | "careful";
export type ScopeKind = "library" | "sources" | "new" | "needs_review" | "domains" | "conflicts" | "ids";
export interface Teacher { backend: string; model: string; available: boolean; note?: string; url?: string; local?: boolean }
export interface StrategyInfo { first_round: number; per_round: number; verify_pairs: number; algos: string[] }
export interface RunSummaryRound {
  round: number; selected?: number; labelled?: number; accepted_new?: number; model_id?: number | null; algo?: string;
  dev_correct?: number; dev_total?: number; trusted_correct?: number; human_only_correct?: number; retained?: boolean; decision?: string;
  library_changes?: number; training?: { items?: number; by_provenance?: Record<string, number> } | null;
}
export interface RunProgress {
  teacher_labels?: number; teacher_failures?: number; accepted?: number; rejected?: number; unresolved?: number;
  by_provenance?: Record<string, number>; disagreements?: number; verifications?: number; images_per_minute?: number | null; teacher_seconds?: number;
}
export interface RunSummary {
  stop_reason?: string; rounds?: RunSummaryRound[]; trusted_baseline?: unknown; anchors?: number; protected?: number; scope_images?: number; runtime_s?: number;
}
export interface RunJob { id: number; state: string; progress_json?: unknown }
export interface Run {
  id: number; job_id?: number | null; status: string; state?: string; round?: number; config?: Record<string, unknown>; progress?: RunProgress; summary?: RunSummary;
  job?: RunJob | null; label_counts?: Record<string, number>; teacher_by_round?: unknown; models?: LearnModel[];
  created_at?: string; started_at?: string; finished_at?: string;
}
export interface LearningStatus {
  active_model: number | null | { id?: number };
  teachers: Teacher[]; images: number; protected: number; human_anchors: number; pending_review: number;
  runs: Run[]; strategies: Record<Strategy, StrategyInfo>; defaults?: Record<string, unknown>; note?: string;
}
export interface RunRequest {
  scope: { kind: ScopeKind; source_ids?: number[]; folder?: string | null; domains?: string[]; content_ids?: number[] };
  strategy: Strategy;
  teacher: { backend: string; model: string; url?: string | null; batch: number };
  budgets: { max_images: number; max_rounds: number; max_runtime_s: number; ram_mb: number; vram_mb: number };
  involvement: Involvement;
}
export interface TeacherLabel {
  broad_domain?: string; destination?: string; confidence?: number | null; attributes?: Record<string, unknown>; evidence?: unknown;
  uncertain_fields?: string[]; not_applicable_fields?: string[]; alternatives?: unknown; visible_content?: string;
}
export interface LabelItem {
  content_id: number; round: number; provenance: string; status: string; root?: string | null; node?: string | null; weight?: number;
  reason?: string | null; agreement?: Record<string, unknown> | string | null; teacher?: TeacherLabel | null; model?: string; prompt_version?: string; thumb_url: string;
}
export interface QueueItem { content_id: number; run_id: number; root?: string | null; node?: string | null; reason: string; agreement?: unknown; thumb_url: string }
export interface PerClass { correct: number; actual: number; predicted: number }
export interface ModelEval { correct: number; total: number; abstained?: number; accuracy?: number | null; per_class?: Record<string, PerClass> }
export interface VsEval { improved: number[]; regressed: number[]; net: number; class_losses?: Record<string, number> }
export interface ModelMetrics {
  dev?: ModelEval; trusted?: ModelEval; human_only?: ModelEval; vs_trusted?: VsEval; vs_human_only?: VsEval;
  library?: { changed: number; total: number; churn: number; transitions?: Record<string, number>; guards?: Record<string, number>; person_to_no_person?: number; examples?: Record<string, number[]> };
  candidates?: { algo: string; kwargs?: unknown; correct: number; total: number; abstained?: number; accuracy?: number | null }[]; note?: string;
}
export interface LearnDecision {
  checks?: Record<string, boolean>; retained?: boolean; previous_correct?: number; human_only_correct?: number;
  gain_attributable_to_provisional_labels?: boolean; reason?: string;
}
export interface LearnModel {
  id: number; run_id: number; round: number; target?: string; algo?: string; status: string;
  training?: { items?: number; by_provenance?: Record<string, number>; by_class?: Record<string, number> };
  metrics?: ModelMetrics; decision?: LearnDecision;
  created_at?: string; activated_at?: string | null; deactivated_at?: string | null;
}
export interface GroupItem {
  key: string; size: number; members: number[]; representatives: number[]; proposed_destination?: string | null; basis?: string;
  shared_attributes?: Record<string, string>; teacher_destinations?: Record<string, number>; trusted_destinations?: Record<string, number>;
  outliers?: number[]; needs_individual_review?: number[]; affected?: number; cohesion?: number; disagreement?: number;
}
export interface GroupApproveBody { members: number[]; node: string; attributes: Record<string, string>; exceptions: number[] }
export interface GroupApproveResult { recorded: number; skipped: Record<string, number>; provenance?: string }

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

export const learningApi = {
  status: () => call<LearningStatus>("GET", "/learning/status"),
  startRun: (b: RunRequest) => call<{ run_id: number; job_id: number }>("POST", "/learning/runs", b),
  runs: () => call<{ runs: Run[] }>("GET", "/learning/runs"),
  run: (id: number) => call<Run>("GET", `/learning/runs/${id}`),
  labels: (id: number, q: { provenance?: string; status?: string; limit?: number; offset?: number }) =>
    call<{ total: number; items: LabelItem[] }>("GET", `/learning/runs/${id}/labels${qs(q)}`),
  queue: () => call<{ items: QueueItem[]; by_reason?: Record<string, number> }>("GET", "/learning/queue"),
  models: () => call<{ models: LearnModel[]; active: number | null | { id?: number } }>("GET", "/learning/models"),
  activate: (id: number) => call<{ active: unknown; changed?: number; guards?: unknown; archive_previews?: unknown }>("POST", `/learning/models/${id}/activate`, {}),
  rollback: () => call<{ rolled_back: unknown; active: unknown }>("POST", "/learning/rollback", {}),
  groups: (sim: number, limit = 30) => call<{ groups: GroupItem[]; total: number; note?: string }>("GET", `/learning/groups${qs({ sim, limit })}`),
  approveGroup: (b: GroupApproveBody) => call<GroupApproveResult>("POST", "/learning/groups/approve", b),
};
export const thumb = (id: number) => `/api/thumbs/${id}`;
export const activeModelId = (a: unknown): number | null =>
  typeof a === "number" ? a : a && typeof a === "object" && typeof (a as { id?: unknown }).id === "number" ? (a as { id: number }).id : null;
