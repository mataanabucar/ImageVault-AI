import { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import type { ArchiveOrganization, ManagedArchive, NamingOptions, Scope } from "../api/types";
import { Dialog, FolderPicker, errMsg, fmtNum, useToast } from "./common";
import { DEFAULT_NAMING, NamingOptionsForm } from "./NamingPanel";
import { useGalleryState } from "./selection";
import { MappingsEditor } from "./OrgPanels";

type ScopeKind = "all" | "selected" | "categories" | "sources" | "filtered";
const SCOPES: { id: ScopeKind; label: string }[] = [
  { id: "all", label: "Entire library" }, { id: "selected", label: "Selected images" }, { id: "categories", label: "Categories" },
  { id: "sources", label: "Sources" }, { id: "filtered", label: "Current filtered results" },
];
const kindOf = (s?: Scope | null): ScopeKind =>
  s?.content_ids ? "selected" : s?.category_ids ? "categories" : s?.source_ids ? "sources" : s?.filter ? "filtered" : "all";

/** Scope selector (same options as One-click consolidation). Reports the scope and whether it is still empty. */
export function ScopePicker({ initial, onChange }: { initial?: Scope | null; onChange: (scope: Scope | null, empty: boolean) => void }) {
  const [kind, setKind] = useState<ScopeKind>(kindOf(initial));
  const [catIds, setCatIds] = useState<number[]>(initial?.category_ids ?? []);
  const [srcIds, setSrcIds] = useState<number[]>(initial?.source_ids ?? []);
  const gal = useGalleryState();
  const cats = useQuery({ queryKey: ["categories"], queryFn: api.categories, retry: false, enabled: kind === "categories" });
  const srcs = useQuery({ queryKey: ["sources"], queryFn: api.sources, retry: false, enabled: kind === "sources" });
  const key = JSON.stringify([kind, catIds, srcIds, gal.ids, gal.filter]);
  useEffect(() => {
    switch (kind) {
      case "selected": onChange({ content_ids: gal.ids }, gal.ids.length === 0); break;
      case "categories": onChange({ category_ids: catIds }, catIds.length === 0); break;
      case "sources": onChange({ source_ids: srcIds }, srcIds.length === 0); break;
      case "filtered": onChange({ filter: gal.filter ?? {} }, false); break;
      default: onChange(null, false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);
  const toggle = (arr: number[], set: (a: number[]) => void, id: number) => set(arr.includes(id) ? arr.filter((x) => x !== id) : [...arr, id]);
  return (
    <div className="col" style={{ gap: 4 }} data-testid="archive-scope">
      <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
        <label className="field">Which images
          <select value={kind} onChange={(e) => setKind(e.target.value as ScopeKind)}>{SCOPES.map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}</select></label>
        {kind === "selected" && <span className="muted">{gal.ids.length ? `${fmtNum(gal.ids.length)} images selected in the Library` : "Nothing selected. Select images in the Library first."}</span>}
        {kind === "filtered" && <span className="muted">{gal.filter ? "Uses the filters currently set in the Library." : "No Library filter set yet; this means everything."}</span>}
      </div>
      {kind === "categories" && <div className="chips">{(cats.data ?? []).map((c) => <span key={c.id} className={`chip ${catIds.includes(c.id) ? "on" : ""}`} onClick={() => toggle(catIds, setCatIds, c.id)}>{c.name}</span>)}</div>}
      {kind === "sources" && <div className="chips">{(srcs.data ?? []).map((x) => <span key={x.id} className={`chip ${srcIds.includes(x.id) ? "on" : ""}`} title={x.path} onClick={() => toggle(srcIds, setSrcIds, x.id)}>{x.label || x.path}</span>)}</div>}
    </div>
  );
}

/** Organization layout + naming controls (reused from Consolidation). */
export function LayoutNaming({ org, onOrg, naming, onNaming, archiveId }: { archiveId?: number; org: ArchiveOrganization; onOrg: (o: ArchiveOrganization) => void; naming: NamingOptions; onNaming: (n: NamingOptions) => void }) {
  return (
    <div className="col">
      <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
        <label className="field">Folder organization
          <select value={org.layout} onChange={(e) => onOrg({ ...org, layout: e.target.value as ArchiveOrganization["layout"] })}>
            <option value="organized">Organized (primary category → folder)</option><option value="category">By category</option><option value="date">By date (year/month)</option><option value="person">By person</option>
            <option value="original">Original structure</option><option value="custom">Custom template</option>
          </select></label>
        {org.layout === "custom" && <label className="field">Template<input value={org.template ?? ""} onChange={(e) => onOrg({ ...org, template: e.target.value })} /></label>}
        {org.layout === "organized" && <label className="field">Folders decided by
          <select value={(org.basis as string | undefined) ?? "categories"} onChange={(e) => onOrg({ ...org, basis: e.target.value })} data-testid="org-basis">
            <option value="categories">Category rules (priority)</option>
            <option value="hierarchy">Hierarchical classification (broad → specific)</option>
          </select></label>}
      </div>
      {org.layout === "organized" && (archiveId != null
        ? <MappingsEditor archiveId={archiveId} fallback={org.fallback ?? ""} onFallback={(f) => onOrg({ ...org, fallback: f })} />
        : <div className="faint">Each image goes to the folder of its main category. Save the archive, then open its settings to edit folder rules.</div>)}
      {org.layout === "custom" && <div className="faint">Placeholders: {"{year} {month:02} {day:02} {category} {person} {name} {ext}"}</div>}
      <NamingOptionsForm value={naming} onChange={onNaming} />
    </div>
  );
}

export const DEFAULT_ORG: ArchiveOrganization = { layout: "category" };

export function CreateArchive({ onClose, onDone }: { onClose: () => void; onDone: () => void }) {
  const toast = useToast();
  const qc = useQueryClient();
  const [name, setName] = useState("");
  const [root, setRoot] = useState("");
  const [org, setOrg] = useState<ArchiveOrganization>(DEFAULT_ORG);
  const [naming, setNaming] = useState<NamingOptions>(DEFAULT_NAMING);
  const [scope, setScope] = useState<Scope | null>(null);
  const [empty, setEmpty] = useState(false);
  const [pick, setPick] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const submit = async () => {
    setBusy(true); setErr(null);
    try {
      await api.createArchive({ name: name.trim(), root: root.trim(), organization: org, naming, scope });
      qc.invalidateQueries({ queryKey: ["archives"] });
      toast("ok", "Archive created. Nothing has been copied yet - check for changes to preview a sync.");
      onDone();
    } catch (e) { setErr(errMsg(e)); } finally { setBusy(false); }
  };
  return (
    <Dialog title="Create managed archive" wide onClose={onClose} footer={<>
      <button className="btn" onClick={onClose}>Cancel</button>
      <button className="btn primary" disabled={busy || !name.trim() || !root.trim() || empty} onClick={submit}>Create archive</button></>}>
      <div className="col">
        <label className="field">Name<input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Family archive" /></label>
        <div className="row">
          <input className="grow" placeholder="Destination folder, e.g. G:\Archive" value={root} onChange={(e) => setRoot(e.target.value)} />
          <button className="btn" onClick={() => setPick(true)}>Browse...</button>
        </div>
        <ScopePicker onChange={(s, e) => { setScope(s); setEmpty(e); }} />
        <LayoutNaming org={org} onOrg={setOrg} naming={naming} onNaming={setNaming} />
        <div className="faint">Creating an archive registers the folder only. Files are copied only after you review and apply a sync preview.</div>
        {err && <div className="notice err">{err}</div>}
      </div>
      {pick && <FolderPicker title="Choose archive folder" onClose={() => setPick(false)} onPick={(x) => { setRoot(x); setPick(false); }} />}
    </Dialog>
  );
}

export function ArchiveSettings({ a, onClose }: { a: ManagedArchive; onClose: () => void }) {
  const toast = useToast();
  const qc = useQueryClient();
  const [name, setName] = useState(a.name);
  const [org, setOrg] = useState<ArchiveOrganization>(a.organization ?? DEFAULT_ORG);
  const [naming, setNaming] = useState<NamingOptions>(a.naming ?? DEFAULT_NAMING);
  const [scope, setScope] = useState<Scope | null>(a.scope ?? null);
  const [empty, setEmpty] = useState(false);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const save = async () => {
    setBusy(true); setErr(null);
    try {
      await api.patchArchive(a.id, { name: name.trim(), organization: org, naming, scope });
      qc.invalidateQueries({ queryKey: ["archives"] }); qc.invalidateQueries({ queryKey: ["organization"] });
      toast("ok", "Settings saved. No files change until you apply a sync preview.");
      onClose();
    } catch (e) { setErr(errMsg(e)); } finally { setBusy(false); }
  };
  return (
    <Dialog title={`Settings - ${a.name}`} wide onClose={onClose} footer={<>
      <button className="btn" onClick={onClose}>Cancel</button>
      <button className="btn primary" disabled={busy || !name.trim() || empty} onClick={save}>Save settings</button></>}>
      <div className="col">
        <label className="field">Name<input value={name} onChange={(e) => setName(e.target.value)} /></label>
        <div className="muted">Folder: <span className="mono">{a.root}</span></div>
        <ScopePicker initial={a.scope} onChange={(s, e) => { setScope(s); setEmpty(e); }} />
        <LayoutNaming archiveId={a.id} org={org} onOrg={setOrg} naming={naming} onNaming={setNaming} />
        <div className="notice">Changing these marks the archive as out of sync. Existing files are only moved or renamed after you review and apply a sync preview.</div>
        {err && <div className="notice err">{err}</div>}
      </div>
    </Dialog>
  );
}
