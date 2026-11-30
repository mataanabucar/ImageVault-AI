import { useEffect, useRef, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import { Search as SearchIcon, Upload } from "lucide-react";
import { ApiError, api } from "../api/client";
import type { ImageItem, ImageQuery } from "../api/types";
import Gallery from "../components/Gallery";
import FilterPanel from "../components/FilterPanel";
import DetailsPanel from "../components/DetailsPanel";
import { BulkBar } from "../components/bulk";
import { errMsg, fmtNum } from "../components/common";

type Res = { items: ImageItem[] };

export default function SearchPage() {
  const [sp] = useSearchParams();
  const [text, setText] = useState("");
  const [filter, setFilter] = useState<ImageQuery>({ sort: "relevance" });
  const [file, setFile] = useState<File | null>(null);
  const [simId, setSimId] = useState<number | null>(sp.get("similar") ? Number(sp.get("similar")) : null);
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [cursor, setCursor] = useState<number | null>(null);
  const [mode, setMode] = useState<"text" | "image" | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  const run = useMutation<Res, Error, "text" | "image">({
    mutationFn: async (m) => {
      const f = { ...filter, sort: undefined, offset: undefined, limit: undefined };
      if (m === "text") return api.searchSemantic(text.trim(), f);
      if (file) return api.searchImageFile(file);
      return api.searchImageById(simId!, f);
    },
    onSuccess: (_r, m) => { setMode(m); setSelected(new Set()); },
  });
  useEffect(() => { if (simId != null && !run.isPending && !run.data) run.mutate("image"); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const items = run.data?.items ?? [];
  const missing = run.error instanceof ApiError && run.error.missing && run.error.status !== 0;
  return (
    <div className="lib">
      <FilterPanel q={filter} onChange={setFilter} hideSort hideText />
      <div className="gallery-wrap">
        <div className="col" style={{ padding: 8, borderBottom: "1px solid var(--line)" }}>
          <div className="row">
            <input className="grow" placeholder="Describe what you are looking for, e.g. 'sunset over a beach with people'" value={text}
              onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === "Enter" && text.trim() && run.mutate("text")} />
            <button className="btn primary" disabled={!text.trim() || run.isPending} onClick={() => run.mutate("text")}><SearchIcon size={12} /> Search</button>
          </div>
          <div className="row">
            <input ref={fileRef} type="file" accept="image/*" hidden onChange={(e) => { setFile(e.target.files?.[0] ?? null); setSimId(null); }} />
            <button className="btn" onClick={() => fileRef.current?.click()}><Upload size={12} /> Reference image...</button>
            {file && <span className="muted">{file.name} <button className="btn ghost sm" onClick={() => setFile(null)}>x</button></span>}
            {simId != null && <span className="muted">Similar to image #{simId} <button className="btn ghost sm" onClick={() => setSimId(null)}>x</button></span>}
            <button className="btn" disabled={(!file && simId == null) || run.isPending} onClick={() => run.mutate("image")}>Find similar</button>
            <div className="grow" />
            <span className="muted">{run.isPending ? "Searching..." : run.data ? `${fmtNum(items.length)} results` : ""}</span>
          </div>
          <div className="faint">Scores are raw cosine <b>similarity (not probability)</b>. Filters on the left (categories AND/OR/NOT, date, quality, people, duplicates, origin) apply to text and similar-image searches.</div>
        </div>
        {run.isError && (missing
          ? <div className="notice warn" style={{ margin: 8 }}>Semantic search is not available on the backend yet ({run.error.message}). Run AI analysis once the AI endpoints are enabled.</div>
          : <div className="notice err" style={{ margin: 8 }}>{errMsg(run.error)}</div>)}
        {selected.size > 0 && <BulkBar items={items} selected={selected} clear={() => setSelected(new Set())} />}
        {run.data && <Gallery items={items} total={items.length} selected={selected} onSelectedChange={setSelected} cursor={cursor} onCursorChange={setCursor} showScore={mode != null} size={160} />}
        {!run.data && !run.isError && <div className="empty">Enter a description or pick a reference image to search.</div>}
      </div>
      <DetailsPanel contentId={cursor} />
    </div>
  );
}
