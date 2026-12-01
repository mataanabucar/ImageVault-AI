import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { Bookmark, Pin, Save, X } from "lucide-react";
import { ApiError, api } from "../api/client";
import type { SavedSearch } from "../api/types";
import { errMsg, useToast } from "./common";

/** Saved searches / filters. `kind` "gallery" stores an ImageQuery (Library); "search" stores {q, modes, filters} (Search).
 *  Hidden entirely if the backend has no /saved-searches (404). */
export default function SavedSearches({ kind, current, onApply, canSave = true }: {
  kind: "gallery" | "search"; current: () => Record<string, unknown>; onApply: (s: SavedSearch) => void; canSave?: boolean;
}) {
  const qc = useQueryClient();
  const toast = useToast();
  const q = useQuery({ queryKey: ["savedsearches"], queryFn: api.savedSearches, retry: false });
  const [name, setName] = useState("");
  const [adding, setAdding] = useState(false);
  const inv = () => qc.invalidateQueries({ queryKey: ["savedsearches"] });
  const add = useMutation({
    mutationFn: () => api.addSavedSearch({ name: name.trim(), kind, query: current() }),
    onSuccess: () => { setName(""); setAdding(false); inv(); toast("ok", "Saved"); }, onError: (e) => toast("err", errMsg(e)),
  });
  const pin = useMutation({ mutationFn: (s: SavedSearch) => api.patchSavedSearch(s.id, { pinned: !s.pinned }), onSuccess: inv, onError: (e) => toast("err", errMsg(e)) });
  const del = useMutation({ mutationFn: (id: number) => api.deleteSavedSearch(id), onSuccess: inv, onError: (e) => toast("err", errMsg(e)) });
  if (q.isError && q.error instanceof ApiError && q.error.missing) return <span className="faint" title="Saved searches need a newer backend">Saved searches unavailable</span>;
  const list = [...(q.data ?? [])].sort((a, b) => Number(b.pinned) - Number(a.pinned) || a.name.localeCompare(b.name));
  return (
    <div className="row" style={{ flexWrap: "wrap", gap: 4 }} data-testid="saved-searches">
      <Bookmark size={12} />
      {list.length === 0 && <span className="faint">No saved {kind === "gallery" ? "filters" : "searches"}</span>}
      {list.map((s) => (
        <span key={s.id} className="chip on" style={{ display: "inline-flex", alignItems: "center", gap: 3 }} data-saved={s.name}>
          {s.kind === kind || kind === "search"
            ? <span onClick={() => onApply(s)} title={s.kind}>{s.name}</span>
            : <Link to={`/search?saved=${s.id}`} style={{ color: "inherit" }}>{s.name}</Link>}
          <Pin size={10} style={{ opacity: s.pinned ? 1 : 0.35, cursor: "pointer" }} onClick={() => pin.mutate(s)} aria-label="Pin" />
          <X size={10} style={{ cursor: "pointer" }} onClick={() => del.mutate(s.id)} aria-label={`Delete ${s.name}`} />
        </span>))}
      {canSave && (adding
        ? <span className="row" style={{ gap: 3 }}>
            <input autoFocus placeholder="Name" value={name} onChange={(e) => setName(e.target.value)} style={{ width: 130 }}
              onKeyDown={(e) => { if (e.key === "Enter" && name.trim()) add.mutate(); if (e.key === "Escape") setAdding(false); }} />
            <button className="btn sm primary" disabled={!name.trim() || add.isPending} onClick={() => add.mutate()}>Save</button>
            <button className="btn sm ghost" onClick={() => setAdding(false)}>Cancel</button></span>
        : <button className="btn sm" onClick={() => setAdding(true)}><Save size={11} /> Save current</button>)}
    </div>
  );
}
