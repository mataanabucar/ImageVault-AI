import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, Database, Pencil, Plus, Trash2 } from "lucide-react";
import { api } from "../api/client";
import type { Backup, CrossDupItem, Library } from "../api/types";
import { Badge, ConfirmDialog, Dialog, PageHead, Q, errMsg, fmtBytes, fmtDate, fmtNum, isActiveJob, useToast } from "../components/common";
import { JobProgress } from "../components/jobs";

function LibraryRow({ l, active, onRefresh }: { l: Library; active: boolean; onRefresh: () => void }) {
  const toast = useToast();
  const qc = useQueryClient();
  const [edit, setEdit] = useState(false);
  const [name, setName] = useState(l.name);
  const [unreg, setUnreg] = useState(false);
  const rename = useMutation({ mutationFn: () => api.renameLibrary(l.id, name.trim()), onSuccess: () => { setEdit(false); onRefresh(); }, onError: (e) => toast("err", errMsg(e)) });
  const activate = useMutation({ mutationFn: () => api.activateLibrary(l.id), onSuccess: () => { qc.invalidateQueries(); toast("ok", `Switched to ${l.name}`); }, onError: (e) => toast("err", errMsg(e)) });
  const del = useMutation({ mutationFn: () => api.unregisterLibrary(l.id), onSuccess: () => { toast("ok", "Library unregistered (its folder was not touched)"); onRefresh(); }, onError: (e) => toast("err", errMsg(e)) });
  return (
    <tr>
      <td>{edit
        ? <span className="row"><input value={name} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && name.trim() && rename.mutate()} /><button className="btn sm primary" disabled={!name.trim()} onClick={() => rename.mutate()}>Save</button></span>
        : <b>{l.name}</b>} {active && <Badge kind="ok">active</Badge>} {l.legacy && <Badge title="The original library; cannot be unregistered">default</Badge>}</td>
      <td className="pathcell" title={l.path}>{l.path}</td>
      <td className="num">{fmtNum(l.images)}</td>
      <td className="num">{fmtBytes(l.db_bytes)}</td>
      <td>{fmtDate(l.created_at)}</td>
      <td><div className="row">
        <button className="btn sm primary" disabled={active || activate.isPending} onClick={() => activate.mutate()}><Check size={11} /> Activate</button>
        <button className="btn sm" title="Rename" onClick={() => { setName(l.name); setEdit(!edit); }}><Pencil size={11} /></button>
        <button className="btn sm danger" title="Unregister (the folder and its data are kept)" disabled={active || l.legacy} onClick={() => setUnreg(true)}><Trash2 size={11} /></button>
      </div>
      {unreg && <ConfirmDialog title="Unregister library" confirmLabel="Unregister" danger onConfirm={() => del.mutate()} onClose={() => setUnreg(false)}>
        <p>Unregister <b>{l.name}</b>? It only disappears from this list. Its folder <span className="mono">{l.path}</span> and all data in it are <b>not deleted</b>.</p></ConfirmDialog>}
      </td>
    </tr>
  );
}

function Libraries() {
  const toast = useToast();
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["libraries"], queryFn: api.libraries, retry: false });
  const [name, setName] = useState("");
  const refresh = () => qc.invalidateQueries({ queryKey: ["libraries"] });
  const create = useMutation({ mutationFn: () => api.createLibrary(name.trim()), onSuccess: () => { setName(""); refresh(); toast("ok", "Library created"); }, onError: (e) => toast("err", errMsg(e)) });
  return (
    <div className="panel">
      <div className="ph"><h3><Database size={13} /> Libraries</h3><span className="muted">each library has its own database, thumbnails and settings-independent backups; AI models are shared</span></div>
      <div className="pb col">
        <Q q={q}>{(d) => (
          <table className="t"><thead><tr><th>Name</th><th>Folder</th><th className="num">Images</th><th className="num">Database</th><th>Created</th><th /></tr></thead>
            <tbody>{d.libraries.map((l) => <LibraryRow key={l.id} l={l} active={l.id === d.active} onRefresh={refresh} />)}</tbody></table>)}
        </Q>
        <div className="row">
          <input placeholder="New library name" value={name} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && name.trim() && create.mutate()} />
          <button className="btn primary" disabled={!name.trim() || create.isPending} onClick={() => create.mutate()}><Plus size={12} /> Create library</button>
        </div>
      </div>
    </div>
  );
}

const KIND_BADGE: Record<string, "ok" | "info" | "warn" | undefined> = { manual: "ok", auto: undefined, "pre-migration": "info", "pre-restore": "warn" };

function Backups() {
  const toast = useToast();
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["backups"], queryFn: api.backups, retry: false });
  const [label, setLabel] = useState("");
  const [restore, setRestore] = useState<Backup | null>(null);
  const [typed, setTyped] = useState("");
  const create = useMutation({ mutationFn: () => api.createBackup(label.trim() || undefined), onSuccess: () => { setLabel(""); qc.invalidateQueries({ queryKey: ["backups"] }); toast("ok", "Backup created"); }, onError: (e) => toast("err", errMsg(e)) });
  const rest = useMutation({
    mutationFn: (n: string) => api.restoreBackup(n),
    onSuccess: (r) => { setRestore(null); qc.invalidateQueries(); toast("ok", `Restored ${r.restored}. Previous state saved as ${r.pre_restore_backup}`); },
    onError: (e) => toast("err", errMsg(e)),
  });
  return (
    <div className="panel">
      <div className="ph"><h3>Backups of the active library</h3></div>
      <div className="pb col">
        <div className="row">
          <input placeholder="Optional label" value={label} onChange={(e) => setLabel(e.target.value)} />
          <button className="btn primary" disabled={create.isPending} onClick={() => create.mutate()}>Create backup now</button>
          <span className="faint">Backups are made automatically before schema upgrades and restores. Manual backups are never pruned.</span>
        </div>
        <Q q={q} empty={(d) => d.length === 0}>{(list) => (
          <table className="t"><thead><tr><th>Name</th><th>Kind</th><th className="num">Size</th><th>Created</th><th>Schema</th><th /></tr></thead>
            <tbody>{list.map((b) => (
              <tr key={b.name}><td className="mono">{b.name}</td><td><Badge kind={KIND_BADGE[b.kind]}>{b.kind}</Badge></td><td className="num">{fmtBytes(b.size_bytes)}</td>
                <td>{fmtDate(b.created_at)}</td><td>{b.schema_version ?? "-"}</td>
                <td><button className="btn sm" onClick={() => { setTyped(""); setRestore(b); }}>Restore...</button></td></tr>))}</tbody></table>)}
        </Q>
      </div>
      {restore && (
        <Dialog title="Restore backup" onClose={() => setRestore(null)} footer={
          <><button className="btn" onClick={() => setRestore(null)}>Cancel</button>
            <button className="btn danger solid" disabled={typed !== restore.name || rest.isPending} onClick={() => rest.mutate(restore.name)}>Restore</button></>}>
          <div className="col">
            <p>This replaces the active library database with <b className="mono">{restore.name}</b> ({fmtDate(restore.created_at)}). A <b>pre-restore backup</b> of the current state is made first. Refused while a job is running.</p>
            <label className="field">Type the backup name to confirm<input autoFocus placeholder={restore.name} value={typed} onChange={(e) => setTyped(e.target.value)} /></label>
          </div>
        </Dialog>)}
    </div>
  );
}

function CrossDup() {
  const toast = useToast();
  const libs = useQuery({ queryKey: ["libraries"], queryFn: api.libraries, retry: false });
  const [sel, setSel] = useState<Set<string>>(new Set());
  const [mode, setMode] = useState<"exact" | "visual">("exact");
  const [jobId, setJobId] = useState<number | null>(null);
  const job = useQuery({ queryKey: ["job", jobId], queryFn: () => api.job(jobId!), enabled: jobId != null, retry: false,
    refetchInterval: (q) => (q.state.data && !isActiveJob(q.state.data.state) ? false : 1000) });
  const done = job.data?.state === "completed";
  const res = useQuery({ queryKey: ["crossdup", jobId], queryFn: () => api.crossDupResult(jobId!), enabled: done, retry: false });
  const start = useMutation({ mutationFn: () => api.crossDupStart([...sel], mode), onSuccess: (j) => setJobId(j.id), onError: (e) => toast("err", errMsg(e)) });
  const toggle = (id: string) => setSel((s) => { const n = new Set(s); n.has(id) ? n.delete(id) : n.add(id); return n; });
  const items: CrossDupItem[] = res.data?.items ?? [];
  return (
    <div className="panel">
      <div className="ph"><h3>Cross-library duplicate search</h3><span className="muted">read-only: other libraries are never modified</span></div>
      <div className="pb col">
        <div className="row" style={{ flexWrap: "wrap", gap: 12 }}>
          {libs.data?.libraries.map((l) => <label key={l.id} className="chk"><input type="checkbox" checked={sel.has(l.id)} onChange={() => toggle(l.id)} /> {l.name}</label>)}
          <select value={mode} onChange={(e) => setMode(e.target.value as "exact" | "visual")}><option value="exact">Exact (identical bytes)</option><option value="visual">Visual (look alike)</option></select>
          <button className="btn primary" disabled={sel.size < 1 || start.isPending || (job.data != null && isActiveJob(job.data.state))} onClick={() => start.mutate()}>Find duplicates across libraries</button>
        </div>
        <div className="faint">Selected libraries are compared with the active library. Pick at least one.</div>
        {job.data && isActiveJob(job.data.state) && <JobProgress job={job.data} />}
        {job.data && !isActiveJob(job.data.state) && !done && <div className="notice err">Job {job.data.state}: {job.data.message ?? ""}</div>}
        {res.isError && <div className="notice err">{errMsg(res.error)}</div>}
        {done && res.data && (items.length === 0 ? <div className="muted">No duplicates found across the selected libraries.</div> : (
          <div style={{ maxHeight: 360, overflow: "auto" }}>
            <div className="muted">{fmtNum(items.length)} matches</div>
            <table className="t"><thead><tr><th>This library</th><th>Other library</th><th>Other path</th><th>Kind</th><th className="num">Distance</th></tr></thead>
              <tbody>{items.map((i, k) => <tr key={k}><td>#{i.content_id}</td><td>{libs.data?.libraries.find((l) => l.id === i.other_library_id)?.name ?? i.other_library_id} #{i.other_content_id}</td><td className="pathcell">{i.other_path}</td><td>{i.kind}</td><td className="num">{i.distance ?? "-"}</td></tr>)}</tbody></table>
          </div>))}
      </div>
    </div>
  );
}

export default function LibrariesPage() {
  return (
    <div className="page">
      <PageHead title="Libraries" />
      <Libraries />
      <Backups />
      <CrossDup />
    </div>
  );
}
