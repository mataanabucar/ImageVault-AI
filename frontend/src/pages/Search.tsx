import { useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import { Search as SearchIcon, Upload } from "lucide-react";
import { ApiError, api, thumbUrl } from "../api/client";
import type { ImageItem, ImageQuery, SavedSearch, SearchHit, SearchMode } from "../api/types";
import Gallery from "../components/Gallery";
import FilterPanel from "../components/FilterPanel";
import DetailsPanel from "../components/DetailsPanel";
import SavedSearches from "../components/SavedSearches";
import { BulkBar } from "../components/bulk";
import { errMsg, fmtNum } from "../components/common";

const MODES: { id: SearchMode; label: string; help: string }[] = [
  { id: "visual", label: "Visual", help: "What the image looks like (AI similarity to your words)" },
  { id: "text", label: "Text in image", help: "OCR text and captions" },
  { id: "metadata", label: "Metadata", help: "File names, folders, camera, categories" },
  { id: "people", label: "People", help: "Named people" },
];
const ALL_MODES = MODES.map((m) => m.id);
const PAGE = 100;

/** Highlights search words inside a snippet. */
function Snippet({ text, q }: { text: string; q: string }) {
  const words = q.split(/\s+/).filter((w) => w.length > 1).map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  if (!words.length) return <>{text}</>;
  const parts = text.split(new RegExp(`(${words.join("|")})`, "ig"));
  return <>{parts.map((p, i) => (i % 2 ? <mark key={i}>{p}</mark> : p))}</>;
}

function HitGrid({ hits, q, cursor, onCursor, total, onMore, loading }: { hits: SearchHit[]; q: string; cursor: number | null; onCursor: (id: number) => void; total: number; onMore: () => void; loading: boolean }) {
  return (
    <div style={{ overflow: "auto", flex: 1, padding: 8 }} data-testid="search-hits">
      <div className="tiles" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(190px, 1fr))" }}>
        {hits.map((h) => (
          <div key={h.content_id} className="tile" tabIndex={0} data-hit={h.content_id}
            style={{ padding: 4, cursor: "pointer", borderColor: cursor === h.content_id ? "var(--accent)" : undefined }}
            onClick={() => onCursor(h.content_id)} onKeyDown={(e) => e.key === "Enter" && onCursor(h.content_id)}>
            <img src={thumbUrl(h.content_id)} alt="" loading="lazy" style={{ width: "100%", aspectRatio: "4/3", objectFit: "cover", background: "var(--bg3)" }} />
            <div className="row" style={{ gap: 3, flexWrap: "wrap", marginTop: 3 }}>
              {h.matched.map((m) => <span key={m} className="chip on" style={{ cursor: "default" }}>{m}</span>)}
              <span className="faint" title="Relevance score, not a probability">{h.score.toFixed(2)}</span>
            </div>
            {h.snippet && <div className="muted" style={{ fontSize: 11, maxHeight: 48, overflow: "hidden" }}><Snippet text={h.snippet} q={q} /></div>}
          </div>))}
      </div>
      {hits.length < total && <div style={{ padding: 8 }}><button className="btn" disabled={loading} onClick={onMore}>Load more ({fmtNum(hits.length)} of {fmtNum(total)})</button></div>}
    </div>
  );
}

export default function SearchPage() {
  const [sp] = useSearchParams();
  const [text, setText] = useState("");
  const [modes, setModes] = useState<SearchMode[]>(ALL_MODES);
  const [filter, setFilter] = useState<ImageQuery>({ sort: "relevance" });
  const [file, setFile] = useState<File | null>(null);
  const [simId, setSimId] = useState<number | null>(sp.get("similar") ? Number(sp.get("similar")) : null);
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [cursor, setCursor] = useState<number | null>(null);
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [total, setTotal] = useState(0);
  const [items, setItems] = useState<ImageItem[] | null>(null);   // image-similarity / legacy results (gallery view)
  const [ran, setRan] = useState<string | null>(null);            // query that produced `hits`
  const fileRef = useRef<HTMLInputElement>(null);

  const filters = useMemo(() => ({ ...filter, sort: undefined, offset: undefined, limit: undefined }), [filter]);
  const unified = useMutation<{ items: SearchHit[]; total: number; offset: number }, Error, { q: string; offset: number; modes: SearchMode[]; filters: ImageQuery }>({
    mutationFn: async (a) => ({ ...(await api.search({ q: a.q, modes: a.modes, filters: a.filters, limit: PAGE, offset: a.offset })), offset: a.offset }),
    onSuccess: (r, a) => { setItems(null); setRan(a.q); setTotal(r.total); setHits((h) => (r.offset === 0 ? r.items : [...h, ...r.items])); setCursor(null); },
  });
  const legacy = useMutation<{ items: ImageItem[] }, Error, "text" | "image">({
    mutationFn: async (m) => {
      if (m === "text") return api.searchSemantic(text.trim(), filters);
      if (file) return api.searchImageFile(file);
      return api.searchImageById(simId!, filters);
    },
    onSuccess: (r) => { setHits([]); setRan(null); setItems(r.items); setSelected(new Set()); },
  });
  const missing = unified.error instanceof ApiError && unified.error.missing && unified.error.status !== 0;
  const runText = (offset = 0) => {
    const q = text.trim();
    if (!q) return;
    if (missing) legacy.mutate("text");
    else unified.mutate({ q, offset, modes, filters }, { onError: (e) => { if (e instanceof ApiError && e.missing && e.status !== 0) legacy.mutate("text"); } });
  };
  useEffect(() => { if (simId != null && !legacy.data) legacy.mutate("image"); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  const savedId = sp.get("saved");
  const sv = useQuery({ queryKey: ["savedsearches"], queryFn: api.savedSearches, retry: false, enabled: savedId != null });
  const applied = useRef(false);
  const apply = (s: SavedSearch) => {
    const qy = s.query as { q?: string; modes?: SearchMode[]; filters?: ImageQuery };
    if (s.kind === "gallery") { setFilter({ sort: "relevance", ...(s.query as ImageQuery) }); setText(""); return; }
    const t = qy.q ?? "", m = qy.modes?.length ? qy.modes : ALL_MODES, f = { sort: "relevance" as const, ...(qy.filters ?? {}) };
    setText(t); setModes(m); setFilter(f);
    if (t.trim()) unified.mutate({ q: t.trim(), offset: 0, modes: m, filters: { ...f, sort: undefined } });
  };
  useEffect(() => {
    const s = sv.data?.find((x) => x.id === Number(savedId));
    if (s && !applied.current) { applied.current = true; apply(s); }
  }, [sv.data]); // eslint-disable-line react-hooks/exhaustive-deps

  const toggleMode = (m: SearchMode) => setModes((cur) => (cur.includes(m) ? (cur.length > 1 ? cur.filter((x) => x !== m) : cur) : [...cur, m]));
  const busy = unified.isPending || legacy.isPending;
  const err = unified.isError && !missing ? unified.error : legacy.isError ? legacy.error : null;
  const nResults = items ? items.length : total;
  return (
    <div className="lib">
      <FilterPanel q={filter} onChange={setFilter} hideSort hideText />
      <div className="gallery-wrap">
        <div className="col" style={{ padding: 8, borderBottom: "1px solid var(--line)" }}>
          <div className="row">
            <input className="grow" placeholder="Describe what you are looking for, e.g. 'sunset over a beach with people'" value={text}
              onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === "Enter" && runText()} />
            <button className="btn primary" disabled={!text.trim() || busy} onClick={() => runText()}><SearchIcon size={12} /> Search</button>
          </div>
          <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
            <span className="muted">Search in</span>
            <div className="chips" data-testid="mode-chips">
              {MODES.map((m) => <span key={m.id} className={`chip ${modes.includes(m.id) ? "on" : ""}`} title={m.help} data-mode={m.id} onClick={() => toggleMode(m.id)}>{m.label}</span>)}
            </div>
            <div className="grow" />
            <SavedSearches kind="search" current={() => ({ q: text.trim(), modes, filters })} onApply={apply} canSave={!!text.trim() || Object.keys(filters).length > 0} />
          </div>
          <div className="row">
            <input ref={fileRef} type="file" accept="image/*" hidden onChange={(e) => { setFile(e.target.files?.[0] ?? null); setSimId(null); }} />
            <button className="btn" onClick={() => fileRef.current?.click()}><Upload size={12} /> Reference image...</button>
            {file && <span className="muted">{file.name} <button className="btn ghost sm" onClick={() => setFile(null)}>x</button></span>}
            {simId != null && <span className="muted">Similar to image #{simId} <button className="btn ghost sm" onClick={() => setSimId(null)}>x</button></span>}
            <button className="btn" disabled={(!file && simId == null) || busy} onClick={() => legacy.mutate("image")}>Find similar</button>
            <div className="grow" />
            <span className="muted">{busy ? "Searching..." : ran != null || items ? `${fmtNum(nResults)} results` : ""}</span>
          </div>
          <div className="faint">Scores are relevance values, <b>not probabilities</b>. Filters on the left apply to every mode.</div>
        </div>
        {missing && <div className="notice warn" style={{ margin: 8 }}>Unified search is not available on this backend yet; using visual search only.</div>}
        {err && <div className="notice err" style={{ margin: 8 }}>{errMsg(err)}</div>}
        {items && selected.size > 0 && <BulkBar items={items} selected={selected} clear={() => setSelected(new Set())} />}
        {items && <Gallery items={items} total={items.length} selected={selected} onSelectedChange={setSelected} cursor={cursor} onCursorChange={setCursor} showScore size={160} />}
        {!items && ran != null && (hits.length === 0 && !busy
          ? <div className="empty">No matches. Try more modes or fewer filters.</div>
          : <HitGrid hits={hits} q={ran} cursor={cursor} onCursor={setCursor} total={total} loading={busy} onMore={() => runText(hits.length)} />)}
        {!items && ran == null && !err && <div className="empty">Enter a description or pick a reference image to search.</div>}
      </div>
      <DetailsPanel contentId={cursor} />
    </div>
  );
}
