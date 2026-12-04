import { useMemo, useState } from "react";
import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import type { ImageItem, ImageQuery } from "../api/types";
import { errMsg, useToast } from "./common";
import { BulkOrg } from "./OrgPanels";

const PAGE = 200;

export function useImageBrowser(query: ImageQuery, enabled = true) {
  const q = useInfiniteQuery({
    queryKey: ["images", query],
    enabled,
    retry: false,
    initialPageParam: 0,
    queryFn: ({ pageParam }) => api.queryImages({ ...query, offset: pageParam, limit: PAGE }),
    getNextPageParam: (last) => (last.offset + last.items.length < last.total ? last.offset + last.items.length : undefined),
  });
  const items = useMemo<ImageItem[]>(() => {
    const seen = new Set<number>();
    const out: ImageItem[] = [];
    for (const p of q.data?.pages ?? []) for (const it of p.items) if (!seen.has(it.content_id)) { seen.add(it.content_id); out.push(it); }
    return out;
  }, [q.data]);
  const total = q.data?.pages[0]?.total ?? 0;
  return { q, items, total };
}

export function BulkBar({ items, selected, clear, showCategories = true, labels }: {
  items: ImageItem[]; selected: Set<number>; clear?: () => void; showCategories?: boolean;
  labels?: { include?: string; exclude?: string };
}) {
  const qc = useQueryClient();
  const toast = useToast();
  const cats = useQuery({ queryKey: ["categories"], queryFn: api.categories, retry: false, enabled: showCategories });
  const [cat, setCat] = useState<number | "">("");
  const ids = [...selected];
  const fileIds = items.filter((i) => selected.has(i.content_id)).map((i) => i.file_id);
  const refresh = () => { qc.invalidateQueries({ queryKey: ["images"] }); qc.invalidateQueries({ queryKey: ["stats"] }); qc.invalidateQueries({ queryKey: ["categories"] }); qc.invalidateQueries({ queryKey: ["content"] }); };
  const bulk = useMutation({
    mutationFn: (action: "add" | "remove") => api.bulkCategory({ content_ids: ids, category_id: Number(cat), action }),
    onSuccess: (r) => { toast("ok", `${r.updated} updated`); refresh(); }, onError: (e) => toast("err", errMsg(e)),
  });
  const ov = useMutation({
    mutationFn: (action: "include" | "exclude" | null) => api.override({ file_ids: fileIds, action }),
    onSuccess: (r) => { toast("ok", `${r.updated} file override(s) set`); refresh(); }, onError: (e) => toast("err", errMsg(e)),
  });
  const none = selected.size === 0;
  return (
    <div className="toolbar" style={{ padding: "4px 8px", borderBottom: "1px solid var(--line)", background: "var(--bg2)" }}>
      <b>{selected.size} selected</b>
      {showCategories && (
        <>
          <select value={cat} onChange={(e) => setCat(e.target.value === "" ? "" : Number(e.target.value))}>
            <option value="">Category...</option>
            {(cats.data ?? []).map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
          </select>
          <button className="btn sm" disabled={none || cat === "" || bulk.isPending} onClick={() => bulk.mutate("add")}>Assign</button>
          <button className="btn sm" disabled={none || cat === "" || bulk.isPending} onClick={() => bulk.mutate("remove")}>Remove</button>
          <span className="faint">|</span>
          <BulkOrg ids={ids} />
        </>
      )}
      <button className="btn sm" disabled={none || ov.isPending} onClick={() => ov.mutate("include")}>{labels?.include ?? "Include"}</button>
      <button className="btn sm" disabled={none || ov.isPending} onClick={() => ov.mutate("exclude")}>{labels?.exclude ?? "Exclude"}</button>
      <button className="btn sm" disabled={none || ov.isPending} onClick={() => ov.mutate(null)} title="Clear manual override">Clear override</button>
      {clear && <button className="btn sm ghost" disabled={none} onClick={clear}>Clear selection</button>}
    </div>
  );
}
