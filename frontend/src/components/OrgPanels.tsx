import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import type { Category, OrgInfo, OrgMapping } from "../api/types";
import { Badge, errMsg, fmtNum, useToast } from "./common";

export const TOKENS = ["{primary}", "{sub}", "{year}", "{month}", "{person}", "{source_folder}", "{garment_type}"] as const;
const SAMPLE: Record<string, string> = { "{primary}": "Ice Dyed", "{sub}": "Shirts", "{year}": "2024", "{month}": "07", "{person}": "Alex", "{source_folder}": "Camera Roll", "{garment_type}": "Kimono" };
export const exampleFor = (tpl: string, primary?: string) =>
  (tpl || "{primary}/{sub}").replace(/\{[a-z_]+\}/g, (t) => (t === "{primary}" && primary ? primary : SAMPLE[t] ?? t));

export const isOrganizational = (c: Category) => c.organizational !== false;
const tagName = (t: string | { tag: string }) => (typeof t === "string" ? t : t.tag);

/** Changing organization makes managed archives out of sync, so refresh everything that depends on it. */
export function useInvalidateOrg() {
  const qc = useQueryClient();
  return () => { for (const k of ["archives", "organization", "content", "images", "categories", "tags"]) qc.invalidateQueries({ queryKey: [k] }); };
}

/** Read a default (library-wide) template map; "not available yet" friendly. */
export function useMappings(archiveId?: number | null) {
  return useQuery({ queryKey: ["organization", "mappings", archiveId ?? null], queryFn: () => api.orgMappings(archiveId), retry: false });
}

export async function saveDefaultTemplate(categoryId: number, template: string) {
  const cur = await api.orgMappings(null);
  const rest = (cur ?? []).filter((m) => m.category_id !== categoryId && !m.inherited).map((m) => ({ category_id: m.category_id, template: m.template }));
  if (template.trim()) rest.push({ category_id: categoryId, template: template.trim() });
  await api.orgMappingsPut(rest, null);
}

/** Template input with token chips and a live example. */
export function TemplateField({ value, onChange, primary }: { value: string; onChange: (s: string) => void; primary?: string }) {
  return (
    <div className="col" style={{ gap: 3 }}>
      <input value={value} onChange={(e) => onChange(e.target.value)} placeholder="{primary}/{sub}" style={{ minWidth: 220 }} />
      <div className="chips">{TOKENS.map((t) => <span key={t} className="chip" onClick={() => onChange(value + t)}>{t}</span>)}</div>
      <div className="faint">Example: <span className="mono">{exampleFor(value, primary)}</span></div>
    </div>
  );
}

export function TagChips({ tags, onAdd, onRemove, busy }: { tags: string[]; onAdd: (t: string) => void; onRemove: (t: string) => void; busy?: boolean }) {
  const [v, setV] = useState("");
  return (
    <div className="col" style={{ gap: 4 }}>
      <div className="chips">
        {tags.length === 0 && <span className="faint">No tags</span>}
        {tags.map((t) => <span key={t} className="chip on" title="Click to remove" onClick={() => !busy && onRemove(t)}>{t} x</span>)}
      </div>
      <input value={v} placeholder="Add a tag, press Enter" onChange={(e) => setV(e.target.value)}
        onKeyDown={(e) => { if (e.key === "Enter" && v.trim()) { onAdd(v.trim()); setV(""); } }} />
    </div>
  );
}

function ArchiveFilename({ archiveId, contentId, saved }: {
  archiveId: number; contentId: number; saved: string | null;
}) {
  const [name, setName] = useState(saved ?? "");
  const invalidate = useInvalidateOrg();
  const toast = useToast();
  const save = useMutation({
    mutationFn: () => api.setArchiveFilename(archiveId, contentId, name.trim() || null),
    onSuccess: () => { invalidate(); toast("ok", "Filename saved for the next sync preview."); },
    onError: (error) => toast("err", errMsg(error)),
  });
  return (
    <form className="row" onSubmit={(event) => { event.preventDefault(); save.mutate(); }}>
      <label className="field">Archive filename (without extension)
        <input value={name} placeholder="Use archive naming settings" maxLength={120}
          onChange={(event) => setName(event.target.value)} />
      </label>
      <button className="btn sm" type="submit" disabled={save.isPending || name.trim() === (saved ?? "")}>
        Save filename
      </button>
    </form>
  );
}

/** Image details: organization section. */
export function DetailsOrganization({ contentId }: { contentId: number }) {
  const toast = useToast();
  const inv = useInvalidateOrg();
  const cats = useQuery({ queryKey: ["categories"], queryFn: api.categories, retry: false });
  const q = useQuery({ queryKey: ["organization", contentId], queryFn: () => api.orgGet(contentId), retry: false });
  const done = { onSuccess: () => inv(), onError: (e: unknown) => toast("err", errMsg(e)) };
  const set = useMutation({ mutationFn: (b: { primary_category_id: number | null; subcategory_id: number | null }) => api.orgPut(contentId, b), ...done });
  const add = useMutation({ mutationFn: (t: string) => api.tagAdd(contentId, t), ...done });
  const rm = useMutation({ mutationFn: (t: string) => api.tagRemove(contentId, t), ...done });
  const all = cats.data ?? [];
  const byId = new Map(all.map((c) => [c.id, c]));
  if (q.isError) return <div className="sec"><h3>Organization</h3><span className="faint">{(q.error as { missing?: boolean })?.missing ? "Not available yet." : errMsg(q.error)}</span></div>;
  if (!q.data) return <div className="sec"><h3>Organization</h3><span className="faint">Loading...</span></div>;
  const o: OrgInfo = q.data;
  const resolvedP = o.primary_id ?? null;
  const resolvedS = o.sub_id ?? null;
  const manualP = o.override ? (o.override.primary_category_id ?? null) : null;
  const manualS = o.override ? (o.override.subcategory_id ?? null) : null;
  const primaryId = manualP ?? null;
  const shownPrimary = primaryId ?? resolvedP;
  const folders = all.filter(isOrganizational);
  const subs = all.filter((c) => c.parent_id != null && c.parent_id === shownPrimary);
  const tags = (o.tags ?? []).map(tagName);
  return (
    <div className="sec" data-testid="details-organization"><h3>Organization</h3>
      <div className="col" style={{ gap: 6 }}>
        <label className="field">Main category (decides the folder)
          <select value={primaryId ?? ""} disabled={set.isPending}
            onChange={(e) => set.mutate({ primary_category_id: e.target.value === "" ? null : Number(e.target.value), subcategory_id: null })}>
            <option value="">Automatic{resolvedP != null ? ` (${byId.get(resolvedP)?.name ?? `#${resolvedP}`})` : " (none matched)"}</option>
            {folders.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
          </select></label>
        {primaryId == null && o.reason && <div className="faint">Why: {o.reason}</div>}
        <label className="field">Subcategory
          <select value={manualS ?? ""} disabled={set.isPending || subs.length === 0}
            onChange={(e) => set.mutate({ primary_category_id: primaryId, subcategory_id: e.target.value === "" ? null : Number(e.target.value) })}>
            <option value="">Automatic{resolvedS != null ? ` (${byId.get(resolvedS)?.name ?? `#${resolvedS}`})` : subs.length ? " (none)" : ""}</option>
            {subs.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
          </select></label>
        <div><div className="muted">Tags</div>
          <TagChips tags={tags} busy={add.isPending || rm.isPending} onAdd={(t) => add.mutate(t)} onRemove={(t) => rm.mutate(t)} /></div>
        {o.conflict && <div className="faint">Main category decided by tie-break (consider setting priorities).</div>}
        {(o.archives ?? []).length > 0 && (
          <div data-testid="details-archives"><div className="muted">Archives</div>
            {(o.archives ?? []).map((a) => {
              const curDir = a.current_rel_path == null ? null : a.current_rel_path.split("\\").join("/").split("/").slice(0, -1).join("/");
              const move = curDir != null && (a.planned_dir ?? "") !== curDir;
              return (
                <div key={a.archive_id} className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                  <Badge>{a.name ?? `Archive #${a.archive_id}`}</Badge>
                  <span className="mono">{a.planned_dir || "(archive root)"}</span>
                  {a.current_rel_path != null && <span className="faint">now: <span className="mono">{a.current_rel_path}</span></span>}
                  {move && <Badge kind="warn">will move</Badge>}
                  {a.current_rel_path != null && <ArchiveFilename archiveId={a.archive_id}
                    contentId={contentId} saved={a.filename_override ?? null} />}
                </div>);
            })}
          </div>)}
        {((o.destinations ?? []).length > 0 || o.rel_dir) && (
          <div><div className="muted">Archive destination</div>
            {(o.destinations ?? []).map((d) => <div key={d.archive_id} className="row" style={{ gap: 6 }}><Badge>{d.name ?? `Archive #${d.archive_id}`}</Badge><span className="mono">{d.rel_dir || "(archive root)"}</span></div>)}
            {(o.destinations ?? []).length === 0 && o.rel_dir && <span className="mono">{o.rel_dir}</span>}
          </div>)}
      </div>
    </div>
  );
}

/** Bulk bar extras: set main category, add/remove tags for the selected images. */
export function BulkOrg({ ids }: { ids: number[] }) {
  const toast = useToast();
  const inv = useInvalidateOrg();
  const cats = useQuery({ queryKey: ["categories"], queryFn: api.categories, retry: false });
  const [open, setOpen] = useState<null | "primary" | "tags">(null);
  const [cat, setCat] = useState<number | "">("");
  const [tag, setTag] = useState("");
  const done = (r: { updated?: number; added?: number; removed?: number } | undefined) => { toast("ok", `${r?.updated ?? ((r?.added ?? 0) + (r?.removed ?? 0) || ids.length)} updated`); inv(); setOpen(null); };
  const fail = (e: unknown) => toast("err", (e as { missing?: boolean }).missing ? "Not available yet." : errMsg(e));
  const setP = useMutation({ mutationFn: () => api.orgBulk({ content_ids: ids, primary_category_id: cat === "" ? null : cat, subcategory_id: null }), onSuccess: done, onError: fail });
  const tags = useMutation({ mutationFn: (m: "add" | "remove") => api.tagsBulk({ content_ids: ids, [m]: tag.split(",").map((t) => t.trim()).filter(Boolean) }), onSuccess: done, onError: fail });
  const none = ids.length === 0;
  return (
    <>
      <button className="btn sm" disabled={none} onClick={() => setOpen(open === "primary" ? null : "primary")}>Set primary category...</button>
      <button className="btn sm" disabled={none} onClick={() => setOpen(open === "tags" ? null : "tags")}>Add/remove tags...</button>
      {open === "primary" && <>
        <select value={cat} onChange={(e) => setCat(e.target.value === "" ? "" : Number(e.target.value))}>
          <option value="">Automatic (clear manual choice)</option>
          {(cats.data ?? []).filter(isOrganizational).map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
        </select>
        <button className="btn sm primary" disabled={setP.isPending} onClick={() => setP.mutate()}>Apply</button></>}
      {open === "tags" && <>
        <input value={tag} placeholder="tags, comma separated" onChange={(e) => setTag(e.target.value)} />
        <button className="btn sm primary" disabled={!tag.trim() || tags.isPending} onClick={() => tags.mutate("add")}>Add</button>
        <button className="btn sm" disabled={!tag.trim() || tags.isPending} onClick={() => tags.mutate("remove")}>Remove</button></>}
      <span className="faint">|</span>
    </>
  );
}

/** Archive settings: folder templates per category + fallback + destination preview. */
export function MappingsEditor({ archiveId, fallback, onFallback }: { archiveId: number; fallback: string; onFallback: (s: string) => void }) {
  const toast = useToast();
  const inv = useInvalidateOrg();
  const cats = useQuery({ queryKey: ["categories"], queryFn: api.categories, retry: false });
  const mine = useMappings(archiveId);
  const dflt = useMappings(null);
  const prev = useQuery({ queryKey: ["organization", "preview", archiveId], queryFn: () => api.orgPreview(archiveId), retry: false });
  const [draft, setDraft] = useState<Record<number, string>>({});
  useEffect(() => { if (mine.data) setDraft(Object.fromEntries(mine.data.filter((m) => !m.inherited).map((m) => [m.category_id, m.template]))); }, [mine.data]);
  const defaults = useMemo(() => new Map((dflt.data ?? []).map((m: OrgMapping) => m).map((m) => [m.category_id, m.template])), [dflt.data]);
  const inheritedOf = useMemo(() => new Set((mine.data ?? []).filter((m) => m.inherited).map((m) => m.category_id)), [mine.data]);
  const save = useMutation({
    mutationFn: () => api.orgMappingsPut(Object.entries(draft).filter(([, t]) => t.trim()).map(([id, template]) => ({ category_id: Number(id), template: template.trim() })), archiveId),
    onSuccess: () => { toast("ok", "Folder rules saved. The archive is now out of sync until you review a sync."); inv(); },
    onError: (e) => toast("err", errMsg(e)),
  });
  if (mine.isError) return <div className="faint">Folder rules are not available yet.</div>;
  const rows = (cats.data ?? []).filter(isOrganizational);
  return (
    <div className="col" style={{ gap: 6 }} data-testid="mappings-editor">
      <div className="muted"><b>Folder for each category</b> - leave blank to use the library default (or {"{primary}/{sub}"}).</div>
      <table className="t"><thead><tr><th>Category</th><th>Folder template</th><th>Applies</th></tr></thead>
        <tbody>{rows.map((c) => {
          const own = draft[c.id] ?? ""; const def = defaults.get(c.id);
          return (
            <tr key={c.id}><td>{c.name}</td>
              <td><input value={own} placeholder={def ?? "{primary}/{sub}"} style={{ width: "100%" }} onChange={(e) => setDraft((d) => ({ ...d, [c.id]: e.target.value }))} /></td>
              <td>{own.trim() ? <Badge kind="accent">this archive</Badge> : <Badge>{inheritedOf.has(c.id) ? "inherited" : def ? "library default" : "built-in default"}</Badge>}</td></tr>);
        })}</tbody></table>
      <div className="chips">{TOKENS.map((t) => <span key={t} className="faint mono">{t}</span>)}</div>
      <div className="row"><label className="field">Fallback folder (no category matched)<input value={fallback} placeholder="Unsorted" onChange={(e) => onFallback(e.target.value)} /></label>
        <button className="btn sm" disabled={save.isPending} onClick={() => save.mutate()}>Save folder rules</button></div>
      <div className="muted"><b>Where images would go</b></div>
      {prev.isError ? <span className="faint">Preview not available yet.</span> : !prev.data ? <span className="faint">Loading...</span> : (
        <div className="col" style={{ gap: 2, maxHeight: 180, overflow: "auto" }}>
          {prev.data.destinations.map((d) => <div key={d.rel_dir} className="row" style={{ gap: 8 }}><span className="mono grow">{d.rel_dir || "(archive root)"}</span><b>{fmtNum(d.count)}</b></div>)}
          {(prev.data.conflicts ?? 0) > 0 && <div className="row" style={{ gap: 8 }}><span className="grow faint">Decided by tie-break (consider setting priorities)</span><b>{fmtNum(prev.data.conflicts)}</b></div>}
          {(prev.data.unsorted ?? 0) > 0 && <div className="row" style={{ gap: 8 }}><span className="grow warn">Unsorted (fallback)</span><b>{fmtNum(prev.data.unsorted)}</b></div>}
          {prev.data.destinations.length === 0 && !prev.data.unsorted && <span className="faint">Nothing to place.</span>}
        </div>)}
      <div className="faint">Folder rules are saved separately from other settings; saved changes apply immediately.</div>
    </div>
  );
}
