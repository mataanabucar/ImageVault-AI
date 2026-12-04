import { useCallback, useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import type { ImageItem, ImageQuery, Origin } from "../api/types";
import Gallery from "../components/Gallery";
import FilterPanel from "../components/FilterPanel";
import DetailsPanel from "../components/DetailsPanel";
import { BulkBar, useImageBrowser } from "../components/bulk";
import SavedSearches from "../components/SavedSearches";
import { NotReady, fmtNum } from "../components/common";
import { scopeFilter, setGalleryFilter, setGallerySelection } from "../components/selection";

export function queryFromParams(sp: URLSearchParams): ImageQuery {
  const q: ImageQuery = { sort: "capture_desc" };
  const cat = sp.get("category");
  if (cat) q.categories_any = [Number(cat)];
  const origin = sp.get("origin");
  if (origin) q.origin = origin.split(",") as Origin[];
  const cluster = sp.get("cluster");
  if (cluster) q.face_cluster_ids = [Number(cluster)];
  if (sp.get("text")) q.text = sp.get("text");
  if (sp.get("dup")) q.dup_status = sp.get("dup") as ImageQuery["dup_status"];
  return q;
}

export default function Library() {
  const [sp] = useSearchParams();
  const [query, setQuery] = useState<ImageQuery>(() => queryFromParams(sp));
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [cursor, setCursor] = useState<number | null>(() => (sp.get("content") ? Number(sp.get("content")) : null));
  const [detail, setDetail] = useState(true);
  const [size, setSize] = useState(150);
  const { q, items, total } = useImageBrowser(query);
  const more = useCallback(() => { if (q.hasNextPage && !q.isFetchingNextPage) q.fetchNextPage(); }, [q]);
  const open = (_: ImageItem) => setDetail(true);
  useEffect(() => { setGallerySelection(selected); }, [selected]);
  useEffect(() => { setGalleryFilter(scopeFilter(query)); }, [query]);

  return (
    <div className={`lib ${detail ? "" : "nodetail"}`}>
      <FilterPanel q={query} onChange={(n) => { setQuery(n); setSelected(new Set()); }} />
      <div className="gallery-wrap">
        <div className="toolbar" style={{ padding: "4px 8px", borderBottom: "1px solid var(--line)" }}>
          <b>Library</b>
          <span className="muted">{q.isSuccess ? `${fmtNum(items.length)} of ${fmtNum(total)} images` : ""}</span>
          <div className="grow" />
          <label className="row muted">Size <input type="range" min={90} max={320} value={size} onChange={(e) => setSize(Number(e.target.value))} /></label>
          <button className={`btn sm ${detail ? "active" : ""}`} onClick={() => setDetail(!detail)}>Details</button>
          <span className="faint">Arrows move, Space select, Shift/Ctrl-click multi, Enter details, Esc clear</span>
        </div>
        <div style={{ padding: "3px 8px", borderBottom: "1px solid var(--line)" }}>
          <SavedSearches kind="gallery" current={() => ({ ...query })}
            onApply={(sv) => { setQuery({ sort: "capture_desc", ...(sv.query as ImageQuery) }); setSelected(new Set()); }} />
        </div>
        {selected.size > 0 && <BulkBar items={items} selected={selected} clear={() => setSelected(new Set())} />}
        {q.isError ? <div style={{ padding: 10 }}><NotReady error={q.error} /></div> : (
          <Gallery items={items} total={total} loading={q.isLoading} onNeedMore={more} selected={selected} onSelectedChange={setSelected}
            cursor={cursor} onCursorChange={setCursor} onOpen={open} onEscape={() => setDetail(false)} size={size} />
        )}
      </div>
      {detail && <DetailsPanel contentId={cursor} />}
    </div>
  );
}

