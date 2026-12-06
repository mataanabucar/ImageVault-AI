import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { garmentApi, garmentMatches, type GarmentType } from "../api/calibration";
import { Badge, ConfirmDialog, Dialog, errMsg, fmtNum, useToast } from "./common";

export const GARMENT_KEY = ["garment-types"];

/** Shared query: garment types of the active library (imports shared types). Polls while results are stale. */
export function useGarmentTypes() {
  return useQuery({ queryKey: GARMENT_KEY, queryFn: garmentApi.list, retry: false,
    refetchInterval: (q) => (q.state.data?.stale ? 5000 : false) });
}

const pathOf = (t: GarmentType, all: GarmentType[]) => {
  const out: string[] = [];
  let p = t.parent_key; const seen = new Set<string>();
  while (p && !seen.has(p)) { seen.add(p); const x = all.find((y) => y.key === p); if (!x) break; out.unshift(x.name); p = x.parent_key; }
  return out;
};

/** Searchable garment type dropdown. Typing filters by name, key or synonym; Enter picks; when nothing matches
 * exactly, "Add" creates the type (optionally under a parent category) and selects it. */
export function GarmentTypePicker({ value, onChange, openSignal, label = "Choose garment type" }: {
  value?: string | null; onChange: (key: string | undefined) => void; openSignal?: number; label?: string;
}) {
  const toast = useToast();
  const qc = useQueryClient();
  const types = useGarmentTypes();
  const all = useMemo(() => (types.data?.types ?? []).filter((t) => t.enabled), [types.data]);
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const [hi, setHi] = useState(0);
  const [parent, setParent] = useState("");
  const [busy, setBusy] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLInputElement>(null);
  const current = (types.data?.types ?? []).find((t) => t.key === value);
  const shown = all.filter((t) => garmentMatches(t, q));
  const exact = all.some((t) => t.name.toLowerCase() === q.trim().toLowerCase() || t.synonyms.some((s) => s.toLowerCase() === q.trim().toLowerCase()));
  const canAdd = q.trim().length > 0 && !exact;
  const options = shown.length + (canAdd ? 1 : 0);

  useEffect(() => { if (openSignal) setOpen(true); }, [openSignal]);
  useEffect(() => { if (open) { setQ(""); setHi(0); setTimeout(() => input.current?.focus(), 0); } }, [open]);
  useEffect(() => {
    if (!open) return;
    const h = (e: MouseEvent) => { if (box.current && !box.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", h);
    return () => document.removeEventListener("mousedown", h);
  }, [open]);

  const pick = (k: string | undefined) => { onChange(k); setOpen(false); };
  const add = async () => {
    setBusy(true);
    try {
      const r = await garmentApi.create({ name: q.trim(), parent_key: parent || null, reevaluate: true });
      qc.setQueryData(GARMENT_KEY, r); void qc.invalidateQueries({ queryKey: ["taxonomy"] });
      toast("ok", `Added "${r.type.name}". It joins AI scoring after the re-evaluation that was started (cached evidence, no rescan).`);
      pick(r.type.key);
    } catch (e) { toast("err", errMsg(e)); }
    setBusy(false);
  };
  const onKey = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") { e.preventDefault(); setHi((h) => Math.min(options - 1, h + 1)); }
    else if (e.key === "ArrowUp") { e.preventDefault(); setHi((h) => Math.max(0, h - 1)); }
    else if (e.key === "Enter") { e.preventDefault(); if (hi < shown.length) pick(shown[hi].key); else if (canAdd) void add(); }
    else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); setOpen(false); }
    e.stopPropagation();
  };

  return (
    <div ref={box} style={{ position: "relative", display: "inline-block" }} data-testid="garment-picker">
      <div className="row" style={{ gap: 3 }}>
        <button type="button" className={`btn sm${value ? " primary" : ""}`} onClick={() => setOpen((o) => !o)} aria-haspopup="listbox" aria-expanded={open}>
          {current ? [...pathOf(current, types.data?.types ?? []), current.name].join(" › ") : label} ▾</button>
        {value && <button type="button" className="btn sm ghost" title="Clear (unsure)" onClick={() => onChange(undefined)}>×</button>}
      </div>
      {open && (
        <div role="listbox" style={{ position: "absolute", zIndex: 40, top: "100%", left: 0, marginTop: 2, width: 300, background: "var(--bg2)",
          border: "1px solid var(--line)", borderRadius: "var(--radius)", boxShadow: "0 6px 18px rgba(0,0,0,.35)", padding: 4 }}>
          <input ref={input} autoFocus value={q} placeholder="Search or add a garment type..." onKeyDown={onKey} aria-label="Search garment types"
            onChange={(e) => { setQ(e.target.value); setHi(0); }} style={{ width: "100%" }} />
          <div style={{ maxHeight: 260, overflowY: "auto", marginTop: 4 }}>
            {shown.map((t, i) => (
              <div key={t.key} role="option" aria-selected={t.key === value} onMouseEnter={() => setHi(i)} onMouseDown={(e) => { e.preventDefault(); pick(t.key); }}
                style={{ padding: "3px 6px", paddingLeft: 6 + (q ? 0 : t.depth * 14), cursor: "pointer", borderRadius: 4,
                  background: i === hi ? "var(--sel)" : undefined, fontWeight: t.has_children ? 600 : undefined }}>
                {q && pathOf(t, all).length > 0 && <span className="faint">{pathOf(t, all).join(" › ")} › </span>}{t.name}
                {t.key === value && " ✓"}
                {q && t.synonyms.some((s) => s.toLowerCase().includes(q.toLowerCase())) && !t.name.toLowerCase().includes(q.toLowerCase()) &&
                  <span className="faint"> (also: {t.synonyms.filter((s) => s.toLowerCase().includes(q.toLowerCase())).join(", ")})</span>}
              </div>))}
            {!shown.length && !canAdd && <div className="faint" style={{ padding: 6 }}>{types.isLoading ? "Loading..." : "No garment types."}</div>}
          </div>
          {canAdd && (
            <div className="col" style={{ gap: 3, borderTop: "1px solid var(--line)", marginTop: 4, paddingTop: 4 }}>
              <div role="option" aria-selected={hi === shown.length} onMouseEnter={() => setHi(shown.length)} onMouseDown={(e) => { e.preventDefault(); if (!busy) void add(); }}
                style={{ padding: "3px 6px", cursor: "pointer", borderRadius: 4, background: hi === shown.length ? "var(--sel)" : undefined }}>
                + Add <b>"{q.trim()}"</b> as a new garment type</div>
              <label className="row faint" style={{ gap: 4 }}>under
                <select value={parent} onChange={(e) => setParent(e.target.value)} onKeyDown={(e) => e.stopPropagation()}>
                  <option value="">(no parent category)</option>
                  {all.map((t) => <option key={t.key} value={t.key}>{" ".repeat(t.depth * 2)}{t.name}</option>)}
                </select></label>
            </div>)}
        </div>)}
    </div>
  );
}

/** Settings panel: add, rename, re-parent, synonyms / prompts, enable, share across libraries, merge, delete. */
export function GarmentTypesPanel() {
  const toast = useToast();
  const qc = useQueryClient();
  const types = useGarmentTypes();
  const list = types.data?.types ?? [];
  const [filter, setFilter] = useState("");
  const [edit, setEdit] = useState<GarmentType | "new" | null>(null);
  const [merge, setMerge] = useState<GarmentType | null>(null);
  const [del, setDel] = useState<GarmentType | null>(null);
  const apply = (r: { types: GarmentType[]; stale: boolean }) => { qc.setQueryData(GARMENT_KEY, (old: object | undefined) => ({ ...(old ?? {}), ...r })); void qc.invalidateQueries({ queryKey: ["taxonomy"] }); };
  const run = async (fn: () => Promise<{ types: GarmentType[]; stale: boolean }>, msg: string) => {
    try { apply(await fn()); toast("ok", msg); } catch (e) { toast("err", errMsg(e)); }
  };
  const shown = list.filter((t) => garmentMatches(t, filter));
  return (
    <div className="panel" data-testid="garment-types-panel">
      <div className="ph"><h3>Garment types</h3>
        <span className="faint">{fmtNum(list.length)} types for this library</span>
        <span style={{ flex: 1 }} />
        <input type="search" placeholder="Search names and synonyms" value={filter} onChange={(e) => setFilter(e.target.value)} />
        <button className="btn sm primary" onClick={() => setEdit("new")}>Add garment type</button></div>
      <div className="pb col" style={{ gap: 6 }}>
        <div className="faint">Used by classification calibration, AI garment-type scoring, the Library filter, archive folders (<code>{"{garment_type}"}</code>) and AI filenames.
          Confirmed calibration labels become positive reference examples (held-out evaluation labels never do). Changes are applied by re-evaluating from cached embeddings - no rescan.</div>
        {types.data?.stale && <div className="notice">Garment types or labels changed since the last evaluation. A re-evaluation has been queued or can be started on the Calibration page.</div>}
        {types.isError && <div className="notice err">{errMsg(types.error)}</div>}
        <table className="tbl">
          <thead><tr><th>Type</th><th>Also known as</th><th>Images (AI / confirmed)</th><th>Status</th><th /></tr></thead>
          <tbody>{shown.map((t) => (
            <tr key={t.key} style={{ opacity: t.enabled ? 1 : 0.55 }}>
              <td style={{ paddingLeft: 6 + (filter ? 0 : t.depth * 16) }}>{t.has_children ? <b>{t.name}</b> : t.name} <span className="faint mono">{t.key}</span></td>
              <td className="faint">{t.synonyms.join(", ")}</td>
              <td>{fmtNum(t.images.auto)} / {fmtNum(t.images.user)}</td>
              <td>{t.builtin ? <Badge>default</Badge> : <Badge kind="accent">custom</Badge>} {t.shared && <Badge kind="info" title="Shared with all libraries">shared</Badge>} {!t.enabled && <Badge kind="warn">disabled</Badge>}</td>
              <td className="row" style={{ gap: 3, justifyContent: "flex-end" }}>
                <button className="btn sm" onClick={() => setEdit(t)}>Edit</button>
                <button className="btn sm" onClick={() => void run(() => garmentApi.patch(t.key, { enabled: !t.enabled, reevaluate: true }), t.enabled ? "Disabled" : "Enabled")}>{t.enabled ? "Disable" : "Enable"}</button>
                <button className="btn sm" onClick={() => setMerge(t)}>Merge...</button>
                {!t.builtin && <button className="btn sm danger" onClick={() => setDel(t)}>Delete</button>}
              </td></tr>))}</tbody>
        </table>
      </div>
      {edit && <GarmentEditor t={edit === "new" ? null : edit} all={list} onClose={() => setEdit(null)} onSaved={(r, msg) => { apply(r); toast("ok", msg); setEdit(null); }} />}
      {merge && <MergeDialog t={merge} all={list} onClose={() => setMerge(null)} onDone={(r) => { apply(r); toast("ok", `Merged "${merge.name}"; its labels and assignments moved`); setMerge(null); }} />}
      {del && <ConfirmDialog title={`Delete "${del.name}"?`} confirmLabel="Delete" danger onClose={() => setDel(null)}
        onConfirm={() => { const t = del; setDel(null); void run(() => garmentApi.remove(t.key, true), `Deleted "${t.name}"`); }}>
        Automatic assignments of this type are removed and its subtypes move up one level. Types with confirmed labels cannot be deleted - merge them instead.</ConfirmDialog>}
    </div>
  );
}

const splitList = (s: string) => s.split(/[,;\n]/).map((x) => x.trim()).filter(Boolean);

function GarmentEditor({ t, all, onClose, onSaved }: { t: GarmentType | null; all: GarmentType[]; onClose: () => void; onSaved: (r: { types: GarmentType[]; stale: boolean }, msg: string) => void }) {
  const [name, setName] = useState(t?.name ?? "");
  const [parent, setParent] = useState(t?.parent_key ?? "");
  const [syn, setSyn] = useState((t?.synonyms ?? []).join(", "));
  const [prompts, setPrompts] = useState((t?.prompts ?? []).join("\n"));
  const [shared, setShared] = useState(t?.shared ?? false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const blocked = new Set<string>();
  if (t) { blocked.add(t.key); let grew = true; while (grew) { grew = false; for (const x of all) if (x.parent_key && blocked.has(x.parent_key) && !blocked.has(x.key)) { blocked.add(x.key); grew = true; } } }
  const save = async () => {
    setBusy(true); setErr(null);
    try {
      const body = { name: name.trim(), synonyms: splitList(syn), prompts: prompts.split("\n").map((x) => x.trim()).filter(Boolean), shared, reevaluate: true };
      const r = t ? await garmentApi.patch(t.key, { ...body, ...(parent ? { parent_key: parent } : { clear_parent: true }) })
        : await garmentApi.create({ ...body, parent_key: parent || null });
      onSaved(r, t ? `Saved "${body.name}"` : `Added "${body.name}"`);
    } catch (e) { setErr(errMsg(e)); }
    setBusy(false);
  };
  return (
    <Dialog title={t ? `Edit garment type - ${t.name}` : "Add garment type"} onClose={onClose} footer={<>
      <button className="btn" onClick={onClose}>Cancel</button>
      <button className="btn primary" disabled={busy || !name.trim()} onClick={save}>Save</button></>}>
      <div className="col" style={{ gap: 8 }}>
        <label className="field">Name<input value={name} onChange={(e) => setName(e.target.value)} autoFocus placeholder="e.g. Kimono" /></label>
        {t && <span className="faint">Renaming keeps the stable key <span className="mono">{t.key}</span>, so labels, assignments and archive plans stay linked.</span>}
        <label className="field">Parent garment category
          <select value={parent} onChange={(e) => setParent(e.target.value)}>
            <option value="">(none - top level)</option>
            {all.filter((x) => !blocked.has(x.key)).map((x) => <option key={x.key} value={x.key}>{" ".repeat(x.depth * 2)}{x.name}</option>)}
          </select></label>
        <label className="field">Alternative names / synonyms (comma separated)<input value={syn} onChange={(e) => setSyn(e.target.value)} placeholder="e.g. kimono cardigan, robe" /></label>
        <label className="field">AI prompts (one per line, optional)
          <textarea rows={3} value={prompts} onChange={(e) => setPrompts(e.target.value)} placeholder={t ? t.effective_prompts.join("\n") : "Leave empty to use the name and synonyms"} /></label>
        <span className="faint">Prompts describe what the garment looks like; without them the name and first synonyms are used. Confirmed calibration examples refine the type further.</span>
        <label className="chk"><input type="checkbox" checked={shared} onChange={(e) => setShared(e.target.checked)} /> Share with all libraries (other libraries pick it up the next time they load garment types)</label>
        {err && <div className="notice err">{err}</div>}
      </div>
    </Dialog>);
}

function MergeDialog({ t, all, onClose, onDone }: { t: GarmentType; all: GarmentType[]; onClose: () => void; onDone: (r: { types: GarmentType[]; stale: boolean }) => void }) {
  const [into, setInto] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  return (
    <Dialog title={`Merge "${t.name}" into...`} onClose={onClose} footer={<>
      <button className="btn" onClick={onClose}>Cancel</button>
      <button className="btn primary" disabled={busy || !into} onClick={async () => { setBusy(true); try { onDone(await garmentApi.merge(t.key, into, true)); } catch (e) { setErr(errMsg(e)); } setBusy(false); }}>Merge</button></>}>
      <div className="col" style={{ gap: 8 }}>
        <select value={into} onChange={(e) => setInto(e.target.value)} autoFocus>
          <option value="">Choose the type to keep...</option>
          {all.filter((x) => x.key !== t.key).map((x) => <option key={x.key} value={x.key}>{" ".repeat(x.depth * 2)}{x.name}</option>)}
        </select>
        <div className="faint">{fmtNum(t.images.user)} confirmed and {fmtNum(t.images.auto)} automatic assignments, and all calibration labels, move to the chosen type.
          "{t.name}" and its synonyms become synonyms of it; its subtypes move under it.</div>
        {err && <div className="notice err">{err}</div>}
      </div>
    </Dialog>);
}
