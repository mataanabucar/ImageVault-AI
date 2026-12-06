import { Fragment, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { FolderPlus, FolderMinus, Undo2, Play, Trash2, ChevronDown, ChevronRight } from "lucide-react";
import { api } from "../api/client";
import type { DriveType, Job, Source, SourceBatchResponse } from "../api/types";
import { Badge, ConfirmDialog, FolderPicker, JOB_STATE_KIND, PageHead, Q, errMsg, fmtBytes, fmtDate, fmtDur, fmtNum, useToast } from "../components/common";
import { JobControls, useJobs } from "../components/jobs";

function JobErrors({ id }: { id: number }) {
  const q = useQuery({ queryKey: ["joberrors", id], queryFn: () => api.jobErrors(id), retry: false });
  return (
    <Q q={q} empty={(d) => d.length === 0}>{(errs) => (
      <table className="t"><thead><tr><th>Time</th><th>Stage</th><th>Path</th><th>Error</th></tr></thead><tbody>
        {errs.map((e) => (<tr key={e.id}><td>{fmtDate(e.created_at)}</td><td>{e.stage}</td><td className="pathcell">{e.path}</td><td className="err">{e.error}</td></tr>))}
      </tbody></table>
    )}</Q>
  );
}

function JobRow({ j }: { j: Job }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <tr>
        <td>{j.error_count > 0 ? <button className="btn ghost sm" title="Show errors" onClick={() => setOpen(!open)}>{open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}</button> : null}</td>
        <td>#{j.id}</td><td>{j.kind}</td><td><Badge kind={JOB_STATE_KIND[j.state]}>{j.state}</Badge></td>
        <td>{j.stage ?? ""}</td>
        <td className="num">{fmtNum(j.progress_done)}{j.progress_total ? ` / ${fmtNum(j.progress_total)}` : ""}</td>
        <td className="num">{j.rate != null ? j.rate.toFixed(1) : "-"}</td>
        <td className="num">{fmtDur(j.eta_seconds)}</td>
        <td className={`num ${j.error_count ? "err" : ""}`}>{j.error_count}</td>
        <td>{fmtDate(j.started_at ?? j.created_at)}</td>
        <td><JobControls job={j} small /></td>
      </tr>
      {open && <tr><td /><td colSpan={10}><JobErrors id={j.id} /></td></tr>}
    </>
  );
}

const isDriveRoot = (p: string) => /^[A-Za-z]:[\\/]?$/.test(p.trim());
const driveOf = (s: Source) => s.drive_letter ?? (/^[A-Za-z]:/.test(s.path) ? s.path.slice(0, 2).toUpperCase() : null);
const baseName = (p: string) => p.replace(/[\\/]+$/, "").split(/[\\/]/).pop() || p;
const norm = (p: string) => p.toLowerCase().replace(/\//g, "\\").replace(/\\+$/, "");

function Excludes({ s, onChanged }: { s: Source; onChanged: () => void }) {
  const toast = useToast();
  const qc = useQueryClient();
  const ov = useQuery({ queryKey: ["overrides"], queryFn: api.overrides, retry: false });
  const [pick, setPick] = useState(false);
  const mine = (ov.data ?? []).filter((o) => o.action === "exclude" && norm(o.path).startsWith(norm(s.path) + "\\"));
  const inv = () => { qc.invalidateQueries({ queryKey: ["overrides"] }); onChanged(); };
  const add = useMutation({ mutationFn: (path: string) => api.addOverride({ path, action: "exclude" }), onSuccess: () => { inv(); toast("ok", "Subfolder excluded"); }, onError: (e) => toast("err", errMsg(e)) });
  const undo = useMutation({ mutationFn: (id: number) => api.deleteOverride(id), onSuccess: inv, onError: (e) => toast("err", errMsg(e)) });
  const choose = async () => {
    try {
      const r = await api.pickFolders({ multiple: false, initial: s.path });
      if (r.cancelled) return;
      for (const p of r.paths) add.mutate(p);
    } catch { setPick(true); }
  };
  return (
    <div className="col" style={{ padding: "2px 0 4px 24px" }}>
      <div className="row">
        <button className="btn sm" onClick={choose}><FolderMinus size={11} /> Exclude subfolder...</button>
        <button className="btn sm ghost" onClick={() => setPick(true)}>Browse in app...</button>
        {mine.length === 0 && <span className="faint">No excluded subfolders</span>}
      </div>
      {mine.map((o) => (
        <div key={o.id} className="row"><Badge kind="err">excluded</Badge><span className="pathcell grow">{o.path}</span>
          <button className="btn sm" onClick={() => undo.mutate(o.id)}><Undo2 size={11} /> Undo</button></div>))}
      {pick && <FolderPicker title="Exclude subfolder" initial={s.path} onClose={() => setPick(false)} onPick={(p) => { setPick(false); add.mutate(p); }} />}
    </div>
  );
}

export default function Sources() {
  const qc = useQueryClient();
  const toast = useToast();
  const sources = useQuery({ queryKey: ["sources"], queryFn: api.sources, retry: false, refetchInterval: 5000 });
  const jobs = useJobs(50);
  const [picker, setPicker] = useState(false);
  const [typed, setTyped] = useState("");
  const [rm, setRm] = useState<Source | null>(null);
  const [driveConfirm, setDriveConfirm] = useState<string[] | null>(null);
  const [summary, setSummary] = useState<SourceBatchResponse | null>(null);
  const [open, setOpen] = useState<Set<number>>(new Set());
  const inv = () => { qc.invalidateQueries({ queryKey: ["sources"] }); qc.invalidateQueries({ queryKey: ["jobs"] }); qc.invalidateQueries({ queryKey: ["stats"] }); };
  const batch = useMutation({
    mutationFn: ({ paths, confirm }: { paths: string[]; confirm?: boolean }) => api.addSourcesBatch({ paths, confirm_drive: confirm || undefined }),
    onSuccess: (r) => {
      inv(); setSummary(r);
      toast(r.rejected.length ? "info" : "ok", `${r.added.length} added, ${r.absorbed.length} merged, ${r.rejected.length} rejected`);
    },
    onError: (e) => toast("err", errMsg(e)),
  });
  const addPaths = (paths: string[]) => {
    if (!paths.length) return;
    if (paths.some(isDriveRoot)) setDriveConfirm(paths); else batch.mutate({ paths });
  };
  const pickNative = useMutation({
    mutationFn: () => api.pickFolders({ multiple: true }),
    onSuccess: (r) => { if (!r.cancelled) addPaths(r.paths); },
    onError: (e) => toast("err", `Native folder dialog unavailable (${errMsg(e)}). Use "Browse in app..." instead.`),
  });
  const patch = useMutation({
    mutationFn: ({ id, ...b }: { id: number; enabled?: boolean; drive_type?: DriveType }) => api.patchSource(id, b),
    onSuccess: inv, onError: (e) => toast("err", errMsg(e)),
  });
  const del = useMutation({ mutationFn: (id: number) => api.deleteSource(id), onSuccess: () => { inv(); toast("ok", "Removed from index. Files on disk were not touched."); }, onError: (e) => toast("err", errMsg(e)) });
  const [allowCloudDownloads, setAllowCloudDownloads] = useState(false);
  const scan = useMutation({
    mutationFn: (b: { source_ids?: number[]; mode: "incremental" | "full" }) => api.scan({ ...b, allow_cloud_downloads: allowCloudDownloads }),
    onSuccess: (j) => { setAllowCloudDownloads(false); inv(); toast("ok", `Scan job #${j.id} started`); }, onError: (e) => toast("err", errMsg(e)),
  });
  const nameOf = (id: number) => sources.data?.find((x) => x.id === id)?.path ?? `#${id}`;

  return (
    <div className="page">
      <PageHead title="Sources">
        <button className="btn" onClick={() => scan.mutate({ mode: "incremental" })}><Play size={12} /> Rescan all (incremental)</button>
        <button className="btn" onClick={() => scan.mutate({ mode: "full" })}>Full rescan all</button>
      </PageHead>
      <label className="row">
        <input type="checkbox" checked={allowCloudDownloads} onChange={(e) => setAllowCloudDownloads(e.target.checked)} />
        Allow downloads of cloud-only files on the next scan
      </label>
      <div className="muted">By default, cloud-only files are skipped and listed in the scan job details.</div>
      <div className="panel">
        <div className="ph"><h3>Add folders</h3></div>
        <div className="pb col">
          <div className="row">
            <button className="btn primary" disabled={pickNative.isPending} onClick={() => pickNative.mutate()}><FolderPlus size={12} /> {pickNative.isPending ? "Waiting for folder dialog..." : "Add folders..."}</button>
            <button className="btn" onClick={() => setPicker(true)}>Browse in app...</button>
            <input className="grow" placeholder="or type a folder path" value={typed} onChange={(e) => setTyped(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && typed.trim()) { addPaths([typed.trim()]); setTyped(""); } }} />
            <button className="btn" disabled={!typed.trim() || batch.isPending} onClick={() => { addPaths([typed.trim()]); setTyped(""); }}>Add path</button>
          </div>
          <div className="muted">Scans include all subfolders of the selected folders. Nothing outside these folders is scanned. Files are only read, never modified.</div>
        </div>
      </div>
      {summary && (
        <div className={`notice ${summary.rejected.length ? "warn" : ""}`}>
          <div className="row"><b>Add result:</b> {summary.added.length} added, {summary.absorbed.length} merged, {summary.rejected.length} rejected<div className="grow" /><button className="btn ghost sm" onClick={() => setSummary(null)}>Dismiss</button></div>
          {summary.added.map((a) => <div key={a.id} className="ok pathcell">Added {a.path}</div>)}
          {summary.absorbed.map((a, i) => <div key={i} className="muted">Source #{a.child_id} was merged into {nameOf(a.into_id)}</div>)}
          {summary.rejected.map((r, i) => <div key={i} className="warn"><span className="pathcell">{r.path}</span>: {r.reason}</div>)}
        </div>)}
      <Q q={sources} empty={(d) => d.length === 0}>{(list) => (
        <div className="panel">
          <table className="t">
            <thead><tr><th>Status</th><th>Folder / Path</th><th>Drive</th><th>Type</th><th className="num">Files</th><th className="num">Size</th><th>Last scan</th><th>Enabled</th><th /></tr></thead>
            <tbody>{list.map((s) => (
              <Fragment key={s.id}>
                <tr>
                  <td><Badge kind={s.online ? (s.status === "scanning" ? "accent" : "ok") : "err"}>{s.online ? s.status : "offline"}</Badge></td>
                  <td><b>{s.label ?? baseName(s.path)}</b><div className="pathcell">{s.path}</div></td>
                  <td>{driveOf(s) ?? "-"}{s.volume_label ? ` (${s.volume_label})` : ""}</td>
                  <td>
                    <Badge>{s.kind}</Badge>{" "}
                    <select value={s.drive_type} onChange={(e) => patch.mutate({ id: s.id, drive_type: e.target.value as DriveType })}>
                      {["ssd", "hdd", "removable", "network", "unknown"].map((d) => <option key={d}>{d}</option>)}
                    </select>
                  </td>
                  <td className="num">{fmtNum(s.file_count)}</td><td className="num">{fmtBytes(s.total_bytes)}</td>
                  <td>{fmtDate(s.last_scan_at)}</td>
                  <td><input type="checkbox" checked={s.enabled} onChange={(e) => patch.mutate({ id: s.id, enabled: e.target.checked })} /></td>
                  <td><div className="row" style={{ justifyContent: "flex-end" }}>
                    <button className="btn sm" disabled={!s.online} onClick={() => scan.mutate({ source_ids: [s.id], mode: "incremental" })}><Play size={11} /> Rescan</button>
                    <button className="btn sm" disabled={!s.online} onClick={() => scan.mutate({ source_ids: [s.id], mode: "full" })}>Full</button>
                    <button className="btn sm" onClick={() => setOpen((o) => { const n = new Set(o); if (n.has(s.id)) n.delete(s.id); else n.add(s.id); return n; })}>Subfolders</button>
                    <button className="btn sm danger" onClick={() => setRm(s)}><Trash2 size={11} /> Remove</button>
                  </div></td>
                </tr>
                {open.has(s.id) && <tr><td /><td colSpan={8}><Excludes s={s} onChanged={inv} /></td></tr>}
              </Fragment>))}
            </tbody>
          </table>
        </div>
      )}</Q>
      <div className="panel">
        <div className="ph"><h3>Job history</h3></div>
        <Q q={jobs} empty={(d) => d.length === 0}>{(list) => (
          <table className="t">
            <thead><tr><th /><th>Job</th><th>Kind</th><th>State</th><th>Stage</th><th className="num">Progress</th><th className="num">Rate/s</th><th className="num">ETA</th><th className="num">Errors</th><th>Started</th><th /></tr></thead>
            <tbody>{list.map((j) => <JobRow key={j.id} j={j} />)}</tbody>
          </table>
        )}</Q>
      </div>
      {picker && <FolderPicker title="Add source folder" onClose={() => setPicker(false)} onPick={(p) => { setPicker(false); addPaths([p]); }} />}
      {driveConfirm && (
        <ConfirmDialog title="Scan an entire drive?" confirmLabel="Yes, scan whole drive" onClose={() => setDriveConfirm(null)}
          onConfirm={() => batch.mutate({ paths: driveConfirm, confirm: true })}>
          <p>You selected a drive root ({driveConfirm.filter(isDriveRoot).join(", ")}). Scanning a whole drive reads every folder on it, which can take a long time and includes system and application folders (filtered by the exclusion rules where recognised).</p>
          <p className="muted">Prefer selecting specific photo folders. Files are only read, never changed.</p>
        </ConfirmDialog>
      )}
      {rm && (
        <ConfirmDialog title="Remove source from index" confirmLabel="Remove from index" danger onClose={() => setRm(null)} onConfirm={() => del.mutate(rm.id)}>
          <p>Remove <b>{rm.label ?? rm.path}</b> from the ImageVault index?</p>
          <p className="ok">Your files are NOT touched. Nothing is deleted, moved or modified on disk. Only the index entries, thumbnails and analysis for this source are forgotten.</p>
        </ConfirmDialog>
      )}
    </div>
  );
}
