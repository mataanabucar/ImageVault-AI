import { ApiError } from "./client";
import type { HardReason, Job } from "./types";

export type AttrDist = Record<string, number>;
export interface HierarchyPrediction {
  root: string | null; sub: string | null; status: "specific" | "broad" | "ambiguous"; confidence: number;
  broad_domain?: string; root_candidate: string; root_scores: Record<string, number>; child_scores: Record<string, number>;
  attributes: Record<string, AttrDist>; reason: string; person_note: string; exclusions: Record<string, string[]>;
  garment_type?: { key: string | null; level: "type" | "group" | "uncertain" | "none"; confidence: number | null; best_type?: string };
  detected: { people_count: number | null; person_score: number | null; uncertain_person_boxes: number; faces: number; caption: string | null; ocr_excerpt?: string | null; mask_geometry?: boolean };
}
/** Built-in keys plus photography attribute keys (person_presence, framing, focus, view_angle, presentation, face, x_...). */
export interface CalibrationLabel { person?: string; person_presence?: string; garment?: string; garment_type?: string; dye?: string; composition?: string; graphic_type?: string; node?: string; note?: string; [attr: string]: string | undefined }
export type FieldState = "unknown" | "not_applicable";
export type NodeScope = "fixed" | "infer";
/** Label body sent to the server: attribute values plus explicit field states and the broad-folder scope. */
export type LabelPayload = Record<string, unknown> & { field_states?: Record<string, FieldState>; node_scope?: NodeScope };
export interface CalibrationItem {
  content_id: number; sample: string; split: "calibration" | "holdout"; position: number; status: "pending" | "confirmed" | "skipped";
  provenance?: "human" | "ai_assisted" | null; label: CalibrationLabel | null; prediction: HierarchyPrediction | null; decided: Record<string, string | null> | null;
  categories: { category_id: number; name: string; decision: string; score: number | null; hard_reasons: HardReason[] }[];
  destination: { rel_dir: string | null; reason: string | null; primary: string | null; sub: string | null; manual_decision?: { node: string; scope: string } };
  field_states?: Record<string, FieldState>; node_scope?: NodeScope | null;
  automatic_destination?: { rel_dir: string | null; reason: string | null } | null;
  thumb_url: string; preview_url: string;
}
export interface TaxonomyNode { key: string; name: string; parent: string | null; folder: string; category_id: number | null }
export interface ProfileSettings {
  selected: string[]; priorities: string[]; groups: string[]; rules: string[]; legacy_fashion?: boolean;
}
export interface Taxonomy { attribute_groups: Record<string, string[]>; domain_groups: Record<string, string>;
  profile: ProfileSettings; profile_groups: string[]; profiles: { key: string; label: string }[]; profile_rules: string[];
  trial_size: number; nodes: TaxonomyNode[]; labels: Record<string, { value: string; label: string }[]>; basis: string; thresholds: Record<string, number> }
export interface PR { class: string; name: string; correct: number; predicted: number; actual: number; precision: number | null; recall: number | null }
export interface SampleMetrics { confirmed: number; ai_assisted?: number; labelled_nodes: number; automatic: number; abstained: number; root: PR[]; node: PR[]; attributes: Record<string, { labelled: number; correct: number; uncertain: number; accuracy: number | null }> }
export interface Metrics {
  state: { evaluated_at?: string; images?: number; counts?: Record<string, number>; reference_examples?: number } | null;
  coverage: { images: number; specific: number; broad: number; ambiguous: number; organized_share: number | null; specific_share: number | null };
  samples: Record<string, SampleMetrics | undefined>; note: string; holdout_used_for_selection?: string | null;
}
export interface OrgPreview { destinations: { rel_dir: string; count: number }[]; destination_count: number; unsorted: number; conflicts: number; total: number }

async function call<R>(method: string, path: string, body?: unknown): Promise<R> {
  let res: Response;
  try {
    res = await fetch("/api" + path, { method, headers: body !== undefined ? { "Content-Type": "application/json" } : undefined, body: body !== undefined ? JSON.stringify(body) : undefined });
  } catch { throw new ApiError(0, "Backend unreachable (is it running?)"); }
  if (!res.ok) {
    let msg = res.statusText || `HTTP ${res.status}`;
    try { const j = await res.json(); if (typeof j?.detail === "string") msg = j.detail; } catch { /* ignore */ }
    throw new ApiError(res.status, msg);
  }
  return (await res.json()) as R;
}
const qs = (o: Record<string, unknown>) => {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(o)) if (v !== undefined && v !== null && v !== "") p.set(k, String(v));
  const s = p.toString();
  return s ? "?" + s : "";
};

export const calibrationApi = {
  taxonomy: () => call<Taxonomy>("GET", "/hierarchy/taxonomy"),
  profiles: (b: ProfileSettings) => call<ProfileSettings>("PUT", "/hierarchy/profiles", b),
  items: (p: { sample?: string; split?: string; status?: string; archive_id?: number | null; limit?: number }) =>
    call<{ items: CalibrationItem[]; total: number; progress: Record<string, number> }>("GET", "/calibration/items" + qs({ ...p, limit: p.limit ?? 1000 })),
  seed: (random_size = 60) => call<{ added: number; total: number }>("POST", "/calibration/seed", { random_size }),
  label: (cid: number, label: LabelPayload, status: "confirmed" | "skipped" | "pending" = "confirmed", provenance: "human" | "ai_assisted" = "human") =>
    call<unknown>("PUT", `/calibration/items/${cid}`, { label, status, provenance }),
  bulk: (b: { content_ids: number[]; label: CalibrationLabel; status?: "confirmed" | "skipped" | "pending"; merge?: boolean }) =>
    call<{ updated: number }>("POST", "/calibration/bulk", b),
  metrics: () => call<Metrics>("GET", "/calibration/metrics"),
  evaluate: () => call<Job>("POST", "/hierarchy/evaluate"),
  preview: (archive_id?: number | null) => call<{ hierarchy: OrgPreview; categories: OrgPreview }>("GET", "/hierarchy/preview" + qs({ archive_id, limit: 200 })),
};

export type CalibrationSplit = CalibrationItem["split"];
export interface CalibrationError {
  kind: "attribute" | "node"; key: string; truth: string; predicted: string | null; zero_shot: string | null;
  cause: string; explanation: string; distribution?: AttrDist | null; zero_shot_distribution?: AttrDist | null;
}
export interface CalibrationErrorItem {
  content_id: number; sample: string; split: CalibrationSplit; label: CalibrationLabel; all_errors: number;
  errors: CalibrationError[];
  prediction: Pick<HierarchyPrediction, "root" | "sub" | "status" | "confidence" | "reason" | "root_scores" | "child_scores" | "exclusions" | "garment_type"> & {
    decided: Record<string, string | null>;
  };
  zero_shot_destination: string | null;
  detected: HierarchyPrediction["detected"] & { panel_seam: number | null };
  neighbours: { content_id: number; similarity: number; labels: Record<string, string>; thumb_url: string }[];
  stale: boolean; thumb_url: string; preview_url: string;
}
export interface CalibrationErrorList {
  items: CalibrationErrorItem[];
  // The backend returns an empty summary and omits these fields when no confirmed items exist.
  summary: Partial<{ items: number; with_errors: number; by_attribute: Record<string, number>; by_node: Record<string, number>; by_cause: Record<string, number> }>;
  reference_counts?: Record<string, Record<string, number>>;
  holdout_used_for_selection?: boolean;
}
export interface CalibrationSuggestion {
  content_id: number; similarity: number; seed: number; seed_split: CalibrationSplit; key: string;
  seed_truth: string; seed_predicted: string | null; current: string | null; shares_error: boolean;
  thumb_url: string; preview_url: string;
}
type ErrorScope = { attribute?: string; node?: string };
type ErrorFilters = ErrorScope & { split?: CalibrationSplit; sample?: string; cause?: string };
type SuggestionFilters = ErrorScope & { include_holdout?: boolean; limit?: number };

export const errorsApi = {
  list: (params: ErrorFilters) => call<CalibrationErrorList>("GET", "/calibration/errors" + qs(params)),
  suggestions: (params: SuggestionFilters) =>
    call<{ items: CalibrationSuggestion[]; seeds: number; used_holdout: boolean }>("GET", "/calibration/suggestions" + qs(params)),
  addLearning: (ids: number[]) => call<{ added: number; skipped: number }>("POST", "/calibration/learning", { content_ids: ids }),
  freshHoldout: (size: number) => call<{ added: number; fresh_total: number }>("POST", "/calibration/fresh-holdout", { size }),
};

// ---------------------------------------------------------------- garment taxonomy (user-managed)
export interface GarmentType {
  key: string; name: string; parent_key: string | null; synonyms: string[]; prompts: string[]; effective_prompts: string[];
  builtin: boolean; enabled: boolean; shared: boolean; depth: number; has_children: boolean; images: { auto: number; user: number };
}
export interface GarmentList { types: GarmentType[]; stale: boolean; imported?: number; registry?: string[]; job_id?: number | null }
export interface GarmentInput { name: string; parent_key?: string | null; synonyms?: string[]; prompts?: string[]; shared?: boolean; reevaluate?: boolean }
export interface GarmentPatch { name?: string; parent_key?: string | null; clear_parent?: boolean; synonyms?: string[]; prompts?: string[]; enabled?: boolean; shared?: boolean; reevaluate?: boolean }

export const garmentApi = {
  list: () => call<GarmentList>("GET", "/garment-types"),
  create: (b: GarmentInput) => call<GarmentList & { type: GarmentType }>("POST", "/garment-types", b),
  patch: (key: string, b: GarmentPatch) => call<GarmentList & { type: GarmentType }>("PATCH", `/garment-types/${encodeURIComponent(key)}`, b),
  merge: (key: string, into: string, reevaluate = false) => call<GarmentList & { type: GarmentType }>("POST", `/garment-types/${encodeURIComponent(key)}/merge`, { into, reevaluate }),
  remove: (key: string, reevaluate = false) => call<GarmentList>("DELETE", `/garment-types/${encodeURIComponent(key)}` + qs({ reevaluate })),
  state: () => call<{ stale: boolean }>("GET", "/hierarchy/state"),
};

/** Case-insensitive match on name, key or any synonym. */
export const garmentMatches = (t: GarmentType, q: string) => {
  const s = q.trim().toLowerCase();
  return !s || t.name.toLowerCase().includes(s) || t.key.includes(s.replace(/\s+/g, "_")) || t.synonyms.some((x) => x.toLowerCase().includes(s));
};

// ---------------------------------------------------------------- photography attributes (user-configurable)
export interface PhotoValue {
  key: string; name: string; synonyms: string[]; prompts: string[]; effective_prompts: string[]; label_only: boolean;
  builtin: boolean; enabled: boolean; merged_into: string | null; position: number; images?: { auto: number; user: number };
}
export interface PhotoAttribute {
  key: string; name: string; description: string | null; optional: boolean; template: string | null; builtin: boolean;
  enabled: boolean; shared: boolean; position: number; values: PhotoValue[];
}
export interface PhotoAttributeList { attributes: PhotoAttribute[]; stale: boolean; imported?: number; registry?: string[]; job_id?: number | null;
  migration?: { labels: number; migrated: number; kept_legacy_only: number; at: string } | null }
export interface PhotoValueInput { name: string; synonyms?: string[]; prompts?: string[]; label_only?: boolean; reevaluate?: boolean }
export interface PhotoValuePatch { name?: string; synonyms?: string[]; prompts?: string[]; enabled?: boolean; label_only?: boolean; reevaluate?: boolean }
export interface PhotoAttributeInput { name: string; description?: string; optional?: boolean; template?: string; values?: string[]; shared?: boolean; reevaluate?: boolean }
export interface PhotoAttributePatch { name?: string; description?: string; optional?: boolean; enabled?: boolean; shared?: boolean; template?: string; reevaluate?: boolean }

const pa = (k: string) => `/photo-attributes/${encodeURIComponent(k)}`;
export const photoAttrApi = {
  list: () => call<PhotoAttributeList>("GET", "/photo-attributes"),
  createAttribute: (b: PhotoAttributeInput) => call<PhotoAttributeList & { attribute: PhotoAttribute }>("POST", "/photo-attributes", b),
  patchAttribute: (k: string, b: PhotoAttributePatch) => call<PhotoAttributeList & { attribute: PhotoAttribute }>("PATCH", pa(k), b),
  removeAttribute: (k: string, reevaluate = false) => call<PhotoAttributeList>("DELETE", pa(k) + qs({ reevaluate })),
  createValue: (k: string, b: PhotoValueInput) => call<PhotoAttributeList & { value: PhotoValue }>("POST", pa(k) + "/values", b),
  patchValue: (k: string, v: string, b: PhotoValuePatch) => call<PhotoAttributeList & { value: PhotoValue }>("PATCH", `${pa(k)}/values/${encodeURIComponent(v)}`, b),
  mergeValue: (k: string, v: string, into: string, reevaluate = false) => call<PhotoAttributeList & { value: PhotoValue }>("POST", `${pa(k)}/values/${encodeURIComponent(v)}/merge`, { into, reevaluate }),
  removeValue: (k: string, v: string, reevaluate = false) => call<PhotoAttributeList>("DELETE", `${pa(k)}/values/${encodeURIComponent(v)}` + qs({ reevaluate })),
};

// ---------------------------------------------------------------- learning diagnostics
export interface LearningDiagnostics {
  evaluation: { digest: string | null; current_digest: string | null; stale: boolean; evaluated_at: string | null; counts: { specific: number; broad: number; ambiguous: number } } | null;
  profile: { selected: string[]; legacy_fashion: boolean; reference_learning: boolean };
  config: Record<string, unknown> & { mappings?: unknown[] };
  references: { human_verified: number; eligible: number; contributing: number; contributing_ids: number[];
    excluded: { content_id: number | null; reason: string }[]; ai_assisted: number; holdout_pending: number; holdout_confirmed: number;
    learning_pending: number; learning_skipped: number };
  field_states: Record<string, Record<string, number>>;
  broad_stage: { enabled: boolean; adjusted: number; by_domain: Record<string, number>;
    items: { content_id: number; domain: string; similarity: number; margin: number; examples: number[]; destination: string | null }[] };
  manual_overrides: { content_id: number; decision: { node: string; scope: string }; provenance: string | null; automatic: string | null; effective: string | null; reason: string | null }[];
  learning_set: { items: number; broad: number; domain: number; exact: number };
  history: { evaluated_at: string; digest: string | null; images: number; counts: Record<string, number>; reference_examples: number;
    reference_contributing: number; broad_adjusted: number; learning_set: { items: number; broad: number; domain: number; exact: number } | null; learning_config: unknown }[];
  frozen: { frozen_at: string; config: unknown; digest: string | null; labels_digest: string | null; references: unknown; learning_set: unknown } | null;
  frozen_matches: boolean;
  independent_evaluation: { holdout: number; labelled: number; url: string };
  note: string;
}
export type SuggestionKind = "person_mask" | "review" | "different_destination";
export interface CorrectionSuggestion {
  content_id: number; kind: SuggestionKind; similarity: number; current: string | null; current_reason: string | null;
  suggested: string; suggested_broad: string | null; reference: number; reference_note: string | null; thumb_url: string; reference_thumb_url: string;
}
export interface CorrectionSuggestions { items: CorrectionSuggestion[]; total: number; counts: Record<string, number>; min_sim: number; experimental: boolean; note: string }

export const diagnosticsApi = {
  get: () => call<LearningDiagnostics>("GET", "/calibration/learning-diagnostics"),
  freeze: () => call<unknown>("POST", "/calibration/learning-freeze"),
  suggestions: (min_sim: number, limit = 100) => call<CorrectionSuggestions>("GET", "/calibration/correction-suggestions" + qs({ min_sim, limit })),
  act: (id: number, b: { action: "approve"; node: string } | { action: "dismiss" }) =>
    call<unknown>("POST", `/calibration/correction-suggestions/${id}`, b),
};
