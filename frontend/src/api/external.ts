import { ApiError } from "./client";

/** Hosted-AI organization proposal (read-only). */
export interface ExtSummary {
  analysis: Record<string, number>;
  usage: { dispatches?: number; tokens?: number; agent_seconds?: number; images?: number; tokens_per_image?: number; images_per_agent_minute?: number };
  taxonomy: { version: string; folders: { path: string; description?: string }[] } | null;
  statuses: { assigned?: number; unresolved?: number; not_analysed?: number; human?: number };
  tree: { path: string; count: number; depth: number }[];
  exceptions: { group: string; count: number }[];
  plan: { id: number; state: string; dest_root: string; files_planned: number; bytes_planned: number; conflicts: number; created_at: string } | null;
}
export interface ExtItem {
  content_id: number; thumb_url: string; status: string; folder: string | null; reason: string | null; group: string | null;
  file_name: string | null; original_name: string | null;
  duplicates: { group_id: number; role: string; kind: string; status: string }[];
  description?: string; primary_subject?: string; image_type?: string; category?: string; subcategory?: string;
  tags?: string[]; objects?: string[]; context?: string;
  alternatives?: { category: string; subcategory: string; reason: string }[];
  uncertainty?: string; uncertainty_note?: string; sensitivity?: string; provider?: string; model?: string; prompt_version?: string;
}
export interface ExtQuery { folder?: string; group?: string; status?: string; q?: string; offset?: number; limit?: number }

async function get<R>(path: string): Promise<R> {
  let res: Response;
  try { res = await fetch("/api" + path); } catch { throw new ApiError(0, "Backend unreachable (is it running?)"); }
  if (!res.ok) {
    let msg = res.statusText || `HTTP ${res.status}`;
    try { const j = await res.json(); if (typeof j?.detail === "string") msg = j.detail; } catch { /* ignore */ }
    throw new ApiError(res.status, msg);
  }
  return (await res.json()) as R;
}

export const externalApi = {
  summary: () => get<ExtSummary>("/external/summary"),
  items: (o: ExtQuery) => {
    const p = new URLSearchParams();
    for (const [k, v] of Object.entries(o)) if (v !== undefined && v !== "") p.set(k, String(v));
    return get<{ total: number; items: ExtItem[] }>("/external/items?" + p.toString());
  },
};
