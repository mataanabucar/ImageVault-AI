import { ApiError } from "./client";

/** Hosted-AI organization proposal (read-only). */
export interface ExtSummary {
  analysis: Record<string, number>;
  usage: { dispatches?: number; tokens?: number; agent_seconds?: number; images?: number; tokens_per_image?: number; images_per_agent_minute?: number };
  taxonomy: { version: string; folders: { path: string; description?: string }[] } | null;
  statuses: { assigned?: number; unresolved?: number; not_analysed?: number; human?: number };
  tree: { path: string; count: number; depth: number }[];
  exceptions: { group: string; count: number }[];
  owner_edits?: { moved: number; renamed_files: number; folder_renames: { from_path: string; to_path: string }[] };
  plan: { id: number; state: string; dest_root: string; files_planned: number; bytes_planned: number; conflicts: number; created_at: string } | null;
}
export interface ExtItem {
  content_id: number; thumb_url: string; status: string; folder: string | null; reason: string | null; group: string | null;
  file_name: string | null; file_stem?: string | null; edited?: { folder?: string; file_stem?: string } | null; original_name: string | null;
  duplicates: { group_id: number; role: string; kind: string; status: string }[];
  description?: string; primary_subject?: string; image_type?: string; category?: string; subcategory?: string;
  tags?: string[]; objects?: string[]; context?: string;
  alternatives?: { category: string; subcategory: string; reason: string }[];
  uncertainty?: string; uncertainty_note?: string; sensitivity?: string; provider?: string; model?: string; prompt_version?: string;
}
export interface RegenResult {
  assignment: { version: number | string; assigned: number; unresolved: number; not_analysed: number };
  plan: { id: number; state: string; dry_run: boolean; dest_root: string; files_planned: number; bytes_planned: number; conflicts: number } | null;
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

async function post<R>(path: string, body: unknown): Promise<R> {
  let res: Response;
  try { res = await fetch("/api" + path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); } catch { throw new ApiError(0, "Backend unreachable (is it running?)"); }
  if (!res.ok) {
    let msg = res.statusText || `HTTP ${res.status}`;
    try {
      const j = await res.json();
      if (typeof j?.detail === "string") msg = j.detail;
      else if (j?.detail) msg = JSON.stringify(j.detail);
    } catch { /* ignore */ }
    throw new ApiError(res.status, msg);
  }
  return (await res.json()) as R;
}

export const externalApi = {
  setDestination: (content_ids: number[], folder: string | null) => post<unknown>("/external/destination", { content_ids, folder }),
  setName: (content_id: number, file_stem: string | null) => post<unknown>("/external/name", { content_id, file_stem }),
  renameFolder: (from_path: string, to_path: string) => post<unknown>("/external/rename-folder", { from_path, to_path }),
  regenerate: (dest_root?: string | null) => post<RegenResult>("/external/regenerate", { dest_root: dest_root || null }),
  summary: () => get<ExtSummary>("/external/summary"),
  items: (o: ExtQuery) => {
    const p = new URLSearchParams();
    for (const [k, v] of Object.entries(o)) if (v !== undefined && v !== "") p.set(k, String(v));
    return get<{ total: number; items: ExtItem[] }>("/external/items?" + p.toString());
  },
};
