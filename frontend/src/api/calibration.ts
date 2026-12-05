import { ApiError } from "./client";
import type { HardReason, Job } from "./types";

export type AttrDist = Record<string, number>;
export interface HierarchyPrediction {
  root: string | null; sub: string | null; status: "specific" | "broad" | "ambiguous"; confidence: number;
  root_candidate: string; root_scores: Record<string, number>; child_scores: Record<string, number>;
  attributes: Record<string, AttrDist>; reason: string; person_note: string; exclusions: Record<string, string[]>;
  detected: { people_count: number | null; person_score: number | null; uncertain_person_boxes: number; faces: number; caption: string | null };
}
export interface CalibrationLabel { person?: string; garment?: string; garment_type?: string; dye?: string; composition?: string; graphic_type?: string; node?: string; note?: string }
export interface CalibrationItem {
  content_id: number; sample: string; split: "calibration" | "holdout"; position: number; status: "pending" | "confirmed" | "skipped";
  label: CalibrationLabel | null; prediction: HierarchyPrediction | null; decided: Record<string, string | null> | null;
  categories: { category_id: number; name: string; decision: string; score: number | null; hard_reasons: HardReason[] }[];
  destination: { rel_dir: string | null; reason: string | null; primary: string | null; sub: string | null };
  thumb_url: string; preview_url: string;
}
export interface TaxonomyNode { key: string; name: string; parent: string | null; folder: string; category_id: number | null }
export interface Taxonomy { nodes: TaxonomyNode[]; labels: Record<string, { value: string; label: string }[]>; basis: string; thresholds: Record<string, number> }
export interface PR { class: string; name: string; correct: number; predicted: number; actual: number; precision: number | null; recall: number | null }
export interface SampleMetrics { confirmed: number; labelled_nodes: number; automatic: number; abstained: number; root: PR[]; node: PR[]; attributes: Record<string, { labelled: number; correct: number; uncertain: number; accuracy: number | null }> }
export interface Metrics {
  state: { evaluated_at?: string; images?: number; counts?: Record<string, number>; reference_examples?: number } | null;
  coverage: { images: number; specific: number; broad: number; ambiguous: number; organized_share: number | null; specific_share: number | null };
  samples: Record<string, SampleMetrics>; note: string;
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
  items: (p: { sample?: string; split?: string; status?: string; archive_id?: number | null; limit?: number }) =>
    call<{ items: CalibrationItem[]; total: number; progress: Record<string, number> }>("GET", "/calibration/items" + qs({ ...p, limit: p.limit ?? 1000 })),
  seed: (random_size = 60) => call<{ added: number; total: number }>("POST", "/calibration/seed", { random_size }),
  label: (cid: number, label: CalibrationLabel, status: "confirmed" | "skipped" | "pending" = "confirmed") =>
    call<unknown>("PUT", `/calibration/items/${cid}`, { label, status }),
  bulk: (b: { content_ids: number[]; label: CalibrationLabel; status?: "confirmed" | "skipped" | "pending"; merge?: boolean }) =>
    call<{ updated: number }>("POST", "/calibration/bulk", b),
  metrics: () => call<Metrics>("GET", "/calibration/metrics"),
  evaluate: () => call<Job>("POST", "/hierarchy/evaluate"),
  preview: (archive_id?: number | null) => call<{ hierarchy: OrgPreview; categories: OrgPreview }>("GET", "/hierarchy/preview" + qs({ archive_id, limit: 200 })),
};
