import { useQuery } from "@tanstack/react-query";
import { useGarmentTypes } from "./GarmentTypes";
import { usePhotoAttributes } from "./PhotoAttributes";
import { api } from "../api/client";
import type { DupStatus, ImageQuery, Origin, SortKey } from "../api/types";

export const FORMATS = ["JPEG", "PNG", "WEBP", "HEIC", "TIFF", "BMP", "GIF", "RAW", "AVIF"];
export const ORIGINS: Origin[] = ["user", "uncertain", "unknown", "system"];
export const SORTS: [SortKey, string][] = [
  ["capture_desc", "Capture date (newest)"], ["capture_asc", "Capture date (oldest)"], ["added_desc", "Recently added"],
  ["name_asc", "Name"], ["size_desc", "Size (largest)"], ["size_asc", "Size (smallest)"],
  ["quality_desc", "Quality"], ["resolution_desc", "Resolution"],
];
export const DUP_OPTS: [DupStatus, string][] = [
  ["any", "Any"], ["unique", "Unique only"], ["duplicate", "Any duplicate"], ["in_group", "In a group"], ["exact_dup", "Exact duplicates"], ["visual_dup", "Visual duplicates"],
];

const toggle = <T,>(arr: T[] | null | undefined, v: T): T[] | null => {
  const a = arr ?? [];
  const n = a.includes(v) ? a.filter((x) => x !== v) : [...a, v];
  return n.length ? n : null;
};
const num = (s: string) => (s === "" ? null : Number(s));

/** Category tri-state picker: click cycles off -> ANY(OR) -> ALL(AND) -> NOT. */
export function CategoryLogic({ q, onChange }: { q: ImageQuery; onChange: (q: ImageQuery) => void }) {
  const cats = useQuery({ queryKey: ["categories"], queryFn: api.categories, retry: false });
  const mode = (id: number) => (q.categories_all?.includes(id) ? "all" : q.categories_any?.includes(id) ? "any" : q.categories_none?.includes(id) ? "none" : "off");
  const set = (id: number, m: string) => {
    const strip = (a?: number[] | null) => { const r = (a ?? []).filter((x) => x !== id); return r.length ? r : null; };
    const add = (a: number[] | null | undefined) => [...(a ?? []), id];
    const n = { ...q, categories_all: strip(q.categories_all), categories_any: strip(q.categories_any), categories_none: strip(q.categories_none) };
    if (m === "any") n.categories_any = add(n.categories_any);
    if (m === "all") n.categories_all = add(n.categories_all);
    if (m === "none") n.categories_none = add(n.categories_none);
    onChange(n);
  };
  const next = (m: string) => ({ off: "any", any: "all", all: "none", none: "off" }[m] as string);
  if (cats.isError) return <div className="faint">Categories unavailable.</div>;
  return (
    <div className="col">
      <div className="chips">
        {(cats.data ?? []).map((c) => {
          const m = mode(c.id);
          return (
            <span key={c.id} className={`chip ${m === "none" ? "not" : m !== "off" ? "on" : ""}`}
              title="Click to cycle: off, ANY (OR), ALL (AND), NOT" onClick={() => set(c.id, next(m))}>
              {m === "any" && "OR "}{m === "all" && "AND "}{m === "none" && "NOT "}{c.name}
            </span>
          );
        })}
        {cats.data?.length === 0 && <span className="faint">No categories yet.</span>}
      </div>
      <div className="faint">Click cycles: OR, AND, NOT, off.</div>
    </div>
  );
}

export default function FilterPanel({ q, onChange, hideSort, hideText }: { q: ImageQuery; onChange: (q: ImageQuery) => void; hideSort?: boolean; hideText?: boolean }) {
  const sources = useQuery({ queryKey: ["sources"], queryFn: api.sources, retry: false });
  const garments = useGarmentTypes();
  const photoAttributes = usePhotoAttributes();
  const photoRows = (photoAttributes.data?.attributes ?? []).filter((attribute) => attribute.enabled).map((attribute) => ({
    attribute,
    values: attribute.values.map((value) => {
      const key = attribute.key + ":" + value.key;
      const count = (value.images?.auto ?? 0) + (value.images?.user ?? 0);
      return { key, name: value.name, count, selected: q.photo_attributes?.includes(key) ?? false, merged: !!value.merged_into };
    }).filter(({ count, selected, merged }) => selected || (!merged && count > 0)),
  })).filter(({ values }) => values.length > 0);
  const set = (patch: Partial<ImageQuery>) => onChange({ ...q, ...patch });
  return (
    <div className="filters">
      {!hideText && (
        <label className="field">Filename / path contains
          <input type="search" value={q.text ?? ""} onChange={(e) => set({ text: e.target.value || null })} />
        </label>
      )}
      {!hideSort && (
        <label className="field">Sort
          <select value={q.sort ?? "capture_desc"} onChange={(e) => set({ sort: e.target.value as SortKey })}>
            {SORTS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
          </select>
        </label>
      )}
      <h3>Format</h3>
      <div className="chips">
        {FORMATS.map((f) => (
          <span key={f} className={`chip ${q.formats?.includes(f) ? "on" : ""}`} onClick={() => set({ formats: toggle(q.formats, f) })}>{f}</span>
        ))}
      </div>
      <h3>Date (capture, else file date)</h3>
      <div className="row"><input type="date" style={{ width: "50%" }} value={q.date_from ?? ""} onChange={(e) => set({ date_from: e.target.value || null })} />
        <input type="date" style={{ width: "50%" }} value={q.date_to ?? ""} onChange={(e) => set({ date_to: e.target.value || null })} /></div>
      <h3>Min dimensions</h3>
      <div className="row">
        <input type="number" min={0} placeholder="width" style={{ width: "50%" }} value={q.min_width ?? ""} onChange={(e) => set({ min_width: num(e.target.value) })} />
        <input type="number" min={0} placeholder="height" style={{ width: "50%" }} value={q.min_height ?? ""} onChange={(e) => set({ min_height: num(e.target.value) })} />
      </div>
      <label className="field">Min quality (0-100 heuristic): {q.min_quality ?? 0}
        <input type="range" min={0} max={100} value={q.min_quality ?? 0} onChange={(e) => set({ min_quality: Number(e.target.value) || null })} />
      </label>
      <h3>People in image</h3>
      <div className="row">
        <input type="number" min={0} placeholder="min" style={{ width: "50%" }} value={q.people_min ?? ""} onChange={(e) => set({ people_min: num(e.target.value) })} />
        <input type="number" min={0} placeholder="max" style={{ width: "50%" }} value={q.people_max ?? ""} onChange={(e) => set({ people_max: num(e.target.value) })} />
      </div>
      <h3>Origin</h3>
      <div className="chips">
        {ORIGINS.map((o) => (
          <span key={o} className={`chip ${q.origin?.includes(o) ? "on" : ""}`} onClick={() => set({ origin: toggle(q.origin, o) })}>{o}</span>
        ))}
      </div>
      <label className="field">Min origin confidence (heuristic): {(q.min_origin_score ?? 0).toFixed(2)}
        <input type="range" min={0} max={1} step={0.05} value={q.min_origin_score ?? 0} onChange={(e) => set({ min_origin_score: Number(e.target.value) || null })} />
      </label>
      <label className="field">Duplicate status
        <select value={q.dup_status ?? "any"} onChange={(e) => set({ dup_status: e.target.value as DupStatus })}>
          {DUP_OPTS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}
        </select>
      </label>
      <h3>Source</h3>
      <div className="chips">
        {(sources.data ?? []).map((s) => (
          <span key={s.id} className={`chip ${q.source_ids?.includes(s.id) ? "on" : ""}`} onClick={() => set({ source_ids: toggle(q.source_ids, s.id) })} title={s.path}>{s.label ?? s.path.split(/[\\/]/).filter(Boolean).pop() ?? s.path}</span>
        ))}
        {sources.isError && <span className="faint">Sources unavailable</span>}
      </div>
      <h3>Categories</h3>
      <CategoryLogic q={q} onChange={onChange} />
      <h3>Garment type</h3>
      <div className="chips" data-testid="garment-filter">
        {(garments.data?.types ?? []).filter((t) => t.enabled && (t.images.auto + t.images.user > 0 || q.garment_types?.includes(t.key))).map((t) => (
          <span key={t.key} className={`chip ${q.garment_types?.includes(t.key) ? "on" : ""}`} style={t.has_children ? { fontWeight: 600 } : undefined}
            title={t.has_children ? "Includes its subtypes" : t.synonyms.join(", ")} onClick={() => set({ garment_types: toggle(q.garment_types, t.key) })}>
            {t.name} <span className="faint">{t.images.auto + t.images.user}</span></span>))}
        {garments.isSuccess && !garments.data.types.some((t) => t.images.auto + t.images.user > 0) && <span className="faint">No garment types assigned yet (run Re-evaluate on the Calibration page)</span>}
      </div>
      <h3>Photo attributes</h3>
      <div className="col" data-testid="photo-attributes-filter">
        {photoRows.map(({ attribute, values }) => (
          <div key={attribute.key} className="col" style={{ gap: 2 }}>
            <span className="faint">{attribute.name}</span>
            <div className="chips" role="group" aria-label={attribute.name}>
              {values.map(({ key, name, count, selected }) => (
                <button key={key} type="button" className={'chip' + (selected ? ' on' : '')} aria-pressed={selected}
                  onClick={() => set({ photo_attributes: toggle(q.photo_attributes, key) })}>
                  {name} <span className="faint">({count})</span>
                </button>
              ))}
            </div>
          </div>
        ))}
        {photoAttributes.isSuccess && !photoRows.some(({ values }) => values.some(({ count }) => count > 0)) &&
          <span className="faint">No photo attributes assigned yet (run Re-evaluate on the Calibration page)</span>}
        {photoAttributes.isError && <span className="faint">Photo attributes unavailable.</span>}
      </div>
      <label className="chk"><input type="checkbox" checked={!!q.include_excluded} onChange={(e) => set({ include_excluded: e.target.checked })} /> Include excluded files</label>
      <button className="btn sm" onClick={() => onChange({ sort: q.sort })}>Reset filters</button>
    </div>
  );
}
