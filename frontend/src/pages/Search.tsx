import { useEffect, useMemo, useRef, useState } from "react";
import { keepPreviousData, useInfiniteQuery, useMutation, useQuery } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";
import { Search as SearchIcon, Upload } from "lucide-react";
import { ApiError, api, thumbUrl } from "../api/client";
import type { ImageItem, ImageQuery, Relevance, SavedSearch, SearchHit, SearchMode, SearchRequest, SearchResult, SearchTier, UnknownPeople } from "../api/types";
import Gallery from "../components/Gallery";
import FilterPanel from "../components/FilterPanel";
import DetailsPanel from "../components/DetailsPanel";
import SavedSearches from "../components/SavedSearches";
import { BulkBar } from "../components/bulk";
import { Badge, errMsg, fmtNum } from "../components/common";

const MODES: { id: SearchMode; label: string; help: string }[] = [
  { id: "visual", label: "Visual", help: "What the image looks like (AI similarity to your words)" },
  { id: "text", label: "Text in image", help: "OCR text and captions" },
  { id: "metadata", label: "Metadata", help: "File names, folders, camera, categories" },
  { id: "people", label: "People", help: "Named people" },
];
const ALL_MODES = MODES.map((m) => m.id);
const PAGE = 100;
const RELEVANCE: { id: Relevance; label: string; help: string }[] = [
  { id: "strict", label: "Strict", help: "Only close matches" }, { id: "balanced", label: "Balanced", help: "Default" }, { id: "broad", label: "Broad", help: "Include loose matches" },
];
const TIER_KIND: Record<SearchTier, "ok" | "info" | "warn"> = { strong: "ok", possible: "info", weak: "warn" };
type PeopleMode = "any" | "none" | "atleast" | "atmost";
interface Submitted { q: string; modes: SearchMode[]; filters: ImageQuery; relevance: Relevance; category_ids: number[]; exclude_category_ids: number[]; people: SearchRequest["people"] }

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
              {h.tier && <Badge kind={TIER_KIND[h.tier]} title="How closely this matches your search">{h.tier}</Badge>}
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
  const [relevance, setRelevance] = useState<Relevance>("balanced");
  const [inCats, setInCats] = useState<number[]>([]);
  const [outCats, setOutCats] = useState<number[]>([]);
  const [peopleMode, setPeopleMode] = useState<PeopleMode>("any");
  const [peopleN, setPeopleN] = useState(1);
  const [unknown, setUnknown] = useState<UnknownPeople>("include");
  const [file, setFile] = useState<File | null>(null);
  const [simId, setSimId] = useState<number | null>(sp.get("similar") ? Number(sp.get("similar")) : null);
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [cursor, setCursor] = useState<number | null>(null);
  const [items, setItems] = useState<ImageItem[] | null>(null);   // image-similarity / legacy results (gallery view)
  const [submitted, setSubmitted] = useState<Submitted | null>(null); // exactly what produced the displayed results
  const fileRef = useRef<HTMLInputElement>(null);
  const cats = useQuery({ queryKey: ["categories"], queryFn: api.categories, retry: false });

  const filters = useMemo(() => ({ ...filter, sort: undefined, offset: undefined, limit: undefined }), [filter]);
  const people = useMemo<SearchRequest["people"]>(() => {
    if (peopleMode === "any" && unknown === "include") return null;
    return { min: peopleMode === "atleast" ? peopleN : null, max: peopleMode === "none" ? 0 : peopleMode === "atmost" ? peopleN : null, unknown };
  }, [peopleMode, peopleN, unknown]);
  const draft: Submitted = useMemo(() => ({ q: text.trim(), modes, filters, relevance, category_ids: inCats, exclude_category_ids: outCats, people }),
    [text, modes, filters, relevance, inCats, outCats, people]);
  const draftKey = JSON.stringify(draft);

  // All parameters are part of the query key, so a late response for old parameters can never replace newer results;
  // the abort signal also cancels the in-flight request.
  const uq = useInfiniteQuery<SearchResult & { offset: number }, Error>({
    queryKey: ["search", submitted],
    enabled: submitted != null && submitted.q !== "",
    retry: false,
    placeholderData: keepPreviousData,
    initialPageParam: 0,
    queryFn: async ({ pageParam, signal }) => {
      const s = submitted!;
      const b: SearchRequest = {
        q: s.q, modes: s.modes, filters: s.filters, limit: PAGE, offset: pageParam as number, relevance: s.relevance,
        category_ids: s.category_ids.length ? s.category_ids : undefined, exclude_category_ids: s.exclude_category_ids.length ? s.exclude_category_ids : undefined, people: s.people ?? undefined,
      };
      return { ...(await api.search(b, signal)), offset: pageParam as number };
    },
    getNextPageParam: (last) => { const n = last.offset + last.items.length; return last.items.length > 0 && n < last.total ? n : undefined; },
  });
  const hits = useMemo<SearchHit[]>(() => {
    const seen = new Set<number>(); const out: SearchHit[] = [];
    for (const pg of uq.data?.pages ?? []) for (const h of pg.items) if (!seen.has(h.content_id)) { seen.add(h.content_id); out.push(h); }
    return out;
  }, [uq.data]);
  const total = uq.data?.pages[0]?.total ?? 0;
  const tierCounts = uq.data?.pages[0]?.tier_counts;
  const ran = uq.isSuccess && submitted ? submitted.q : null;

  const legacy = useMutation<{ items: ImageItem[] }, Error, "text" | "image">({
    mutationFn: async (m) => {
      if (m === "text") return api.searchSemantic(text.trim(), filters);
      if (file) return api.searchImageFile(file);
      return api.searchImageById(simId!, filters);
    },
    onSuccess: (r) => { setItems(r.items); setSelected(new Set()); },
  });
  const missing = uq.error instanceof ApiError && uq.error.missing && uq.error.status !== 0;
  useEffect(() => { if (missing && text.trim() && !legacy.isPending) legacy.mutate("text"); }, [missing]); // eslint-disable-line react-hooks/exhaustive-deps
  const runText = () => {
    if (!draft.q) return;
    setItems(null);
    setSubmitted(draft);
  };
  useEffect(() => { if (simId != null && !legacy.data) legacy.mutate("image"); }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Changing filters re-runs the search automatically (debounced) once a search has been made.
  useEffect(() => {
    if (!submitted || !draft.q || items) return;
    if (JSON.stringify(submitted) === draftKey) return;
    // typing in the query box alone waits for Enter/Search; every other control re-runs
    if (draft.q !== submitted.q) return;
    const t = setTimeout(() => setSubmitted(draft), 400);
    return () => clearTimeout(t);
  }, [draftKey]); // eslint-disable-line react-hooks/exhaustive-deps

  const savedId = sp.get("saved");
  const sv = useQuery({ queryKey: ["savedsearches"], queryFn: api.savedSearches, retry: false, enabled: savedId != null });
  const applied = useRef(false);
  const apply = (s: SavedSearch) => {
    const qy = s.query as { q?: string; modes?: SearchMode[]; filters?: ImageQuery } & Partial<Submitted>;
    if (s.kind === "gallery") { setFilter({ sort: "relevance", ...(s.query as ImageQuery) }); setText(""); return; }
    const t = qy.q ?? "", m = qy.modes?.length ? qy.modes : ALL_MODES, f = { sort: "relevance" as const, ...(qy.filters ?? {}) };
    setText(t); setModes(m); setFilter(f);
    setRelevance(qy.relevance ?? "balanced"); setInCats(qy.category_ids ?? []); setOutCats(qy.exclude_category_ids ?? []);
    const pe = qy.people;
    if (pe) { setUnknown(pe.unknown ?? "include"); setPeopleMode(pe.max === 0 ? "none" : pe.min != null ? "atleast" : pe.max != null ? "atmost" : "any"); setPeopleN(pe.min ?? pe.max ?? 1); }
    else { setUnknown("include"); setPeopleMode("any"); }
    if (t.trim()) setSubmitted({ q: t.trim(), modes: m, filters: { ...f, sort: undefined }, relevance: qy.relevance ?? "balanced", category_ids: qy.category_ids ?? [], exclude_category_ids: qy.exclude_category_ids ?? [], people: pe ?? null });
  };
  useEffect(() => {
    const s = sv.data?.find((x) => x.id === Number(savedId));
    if (s && !applied.current) { applied.current = true; apply(s); }
  }, [sv.data]); // eslint-disable-line react-hooks/exhaustive-deps

  const toggleMode = (m: SearchMode) => setModes((cur) => (cur.includes(m) ? (cur.length > 1 ? cur.filter((x) => x !== m) : cur) : [...cur, m]));
  const pick = (id: number, mine: number[], setMine: (a: number[]) => void, other: number[], setOther: (a: number[]) => void) => {
    setMine(mine.includes(id) ? mine.filter((x) => x !== id) : [...mine, id]);
    if (other.includes(id)) setOther(other.filter((x) => x !== id));
  };
  const busy = uq.isFetching || legacy.isPending;
  const err = uq.isError && !missing ? uq.error : legacy.isError ? legacy.error : null;
  const nResults = items ? items.length : total;
  return (
    <div className="lib">
      <FilterPanel q={filter} onChange={setFilter} hideSort hideText />
      <div className="gallery-wrap">
        <div className="col" style={{ padding: 8, borderBottom: "1px solid var(--line)" }}>
          <div className="row">
            <input className="grow" placeholder="Describe what you are looking for, e.g. 'sunset over a beach with people'" value={text}
              onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === "Enter" && runText()} />
            <button className="btn primary" disabled={!text.trim() || busy} onClick={runText}><SearchIcon size={12} /> Search</button>
          </div>
          <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
            <span className="muted">Search in</span>
            <div className="chips" data-testid="mode-chips">
              {MODES.map((m) => <span key={m.id} className={`chip ${modes.includes(m.id) ? "on" : ""}`} title={m.help} data-mode={m.id} onClick={() => toggleMode(m.id)}>{m.label}</span>)}
            </div>
            <span className="muted" style={{ marginLeft: 8 }}>Relevance</span>
            <div className="chips" data-testid="relevance-chips">
              {RELEVANCE.map((r) => <span key={r.id} className={`chip ${relevance === r.id ? "on" : ""}`} title={r.help} data-relevance={r.id} onClick={() => setRelevance(r.id)}>{r.label}</span>)}
            </div>
            <div className="grow" />
            <SavedSearches kind="search" current={() => ({ q: text.trim(), modes, filters, relevance, category_ids: inCats, exclude_category_ids: outCats, people })} onApply={apply} canSave={!!text.trim() || Object.keys(filters).length > 0} />
          </div>
          <div className="row" style={{ flexWrap: "wrap", gap: 6 }} data-testid="category-filters">
            <span className="muted">In category</span>
            <div className="chips">{(cats.data ?? []).map((c) => <span key={c.id} className={`chip ${inCats.includes(c.id) ? "on" : ""}`} onClick={() => pick(c.id, inCats, setInCats, outCats, setOutCats)}>{c.name}</span>)}</div>
          </div>
          <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
            <span className="muted">Not in category</span>
            <div className="chips">{(cats.data ?? []).map((c) => <span key={c.id} className={`chip ${outCats.includes(c.id) ? "not" : ""}`} onClick={() => pick(c.id, outCats, setOutCats, inCats, setInCats)}>{c.name}</span>)}</div>
          </div>
          <div className="row" style={{ flexWrap: "wrap", gap: 8 }} data-testid="people-filter">
            <span className="muted">People in image</span>
            <select value={peopleMode} onChange={(e) => setPeopleMode(e.target.value as PeopleMode)}>
              <option value="any">any number</option><option value="none">none</option><option value="atleast">at least</option><option value="atmost">at most</option></select>
            {(peopleMode === "atleast" || peopleMode === "atmost") && <input type="number" min={0} max={50} style={{ width: 60 }} value={peopleN} onChange={(e) => setPeopleN(Math.max(0, Number(e.target.value)))} />}
            <span className="muted">Images not yet checked for people</span>
            <select value={unknown} onChange={(e) => setUnknown(e.target.value as UnknownPeople)} title="Unknown is never treated as zero people">
              <option value="include">include</option><option value="exclude">exclude</option><option value="only">show only these</option></select>
          </div>
          <div className="row">
            <input ref={fileRef} type="file" accept="image/*" hidden onChange={(e) => { setFile(e.target.files?.[0] ?? null); setSimId(null); }} />
            <button className="btn" onClick={() => fileRef.current?.click()}><Upload size={12} /> Reference image...</button>
            {file && <span className="muted">{file.name} <button className="btn ghost sm" onClick={() => setFile(null)}>x</button></span>}
            {simId != null && <span className="muted">Similar to image #{simId} <button className="btn ghost sm" onClick={() => setSimId(null)}>x</button></span>}
            <button className="btn" disabled={(!file && simId == null) || busy} onClick={() => legacy.mutate("image")}>Find similar</button>
            <div className="grow" />
            {!items && tierCounts && <span className="row" style={{ gap: 4 }} data-testid="tier-counts">
              {(["strong", "possible", "weak"] as SearchTier[]).map((t) => tierCounts[t] != null && <Badge key={t} kind={TIER_KIND[t]}>{t} {fmtNum(tierCounts[t])}</Badge>)}</span>}
            <span className="muted">{busy ? "Searching..." : ran != null || items ? `${fmtNum(nResults)} results` : ""}</span>
          </div>
          <div className="faint">Scores are relevance values, <b>not probabilities</b>. Filters apply to every mode and re-run the search automatically.</div>
        </div>
        {missing && <div className="notice warn" style={{ margin: 8 }}>Unified search is not available on this backend yet; using visual search only.</div>}
        {err && <div className="notice err" style={{ margin: 8 }}>{errMsg(err)}</div>}
        {items && selected.size > 0 && <BulkBar items={items} selected={selected} clear={() => setSelected(new Set())} />}
        {items && <Gallery items={items} total={items.length} selected={selected} onSelectedChange={setSelected} cursor={cursor} onCursorChange={setCursor} showScore size={160} />}
        {!items && submitted && uq.isSuccess && (hits.length === 0 && !busy
          ? <div className="empty">No matches. Try Broad relevance, more modes, or fewer filters.</div>
          : <HitGrid hits={hits} q={submitted.q} cursor={cursor} onCursor={setCursor} total={total} loading={uq.isFetchingNextPage} onMore={() => uq.fetchNextPage()} />)}
        {!items && !submitted && !err && <div className="empty">Enter a description or pick a reference image to search.</div>}
      </div>
      <DetailsPanel contentId={cursor} />
    </div>
  );
}
