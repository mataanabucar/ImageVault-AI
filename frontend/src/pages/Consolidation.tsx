import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import type { Export, ExportLayout, ImageQuery, Job, NamingOptions } from "../api/types";
import FilterPanel from "../components/FilterPanel";
import { Badge, Bar, Dialog, FolderPicker, NotReady, PageHead, Q, errMsg, fmtBytes, fmtDate, fmtNum, isActiveJob, useToast } from "../components/common";
import { JobProgress } from "../components/jobs";
import ArchiveVerify from "../components/ArchiveVerify";
import AutoConsolidate from "../components/AutoConsolidate";
import NamingPanel, { DEFAULT_NAMING, DestinationSample, NamingOptionsForm } from "../components/NamingPanel";

const STATUSES = ["", "planned", "copied", "verified", "skipped", "conflict", "error"];

function Items({ id }: { id: number }) {
  const [status, setStatus] = useState("");
  const [off, setOff] = useState(0);
  const q = useQuery({ queryKey: ["exitems", id, status, off], queryFn: () => api.exportItems(id, status || undefined, off, 200), retry: false, refetchInterval: 4000 });
  return (
    <div className="panel">
      <div className="ph"><h3>Items</h3>
        <select value={status} onChange={(e) => { setStatus(e.target.value); setOff(0); }}>{STATUSES.map((s) => <option key={s} value={s}>{s || "all statuses"}</option>)}</select>
        {q.data && <span className="muted">{fmtNum(q.data.total)} items</span>}
        <div className="grow" />
        <button className="btn sm" disabled={off === 0} onClick={() => setOff(Math.max(0, off - 200))}>Prev</button>
        <button className="btn sm" disabled={!q.data || off + 200 >= q.data.total} onClick={() => setOff(off + 200)}>Next</button>
      </div>
      <Q q={q} empty={(d) => d.items.length === 0}>{(d) => (
        <div style={{ maxHeight: 360, overflow: "auto" }}>
          <table className="t"><thead><tr><th>Status</th><th>Source</th><th>Destination</th><th className="num">Size</th><th>Note</th></tr></thead>
            <tbody>{d.items.map((i) => (
              <tr key={i.id}><td><Badge kind={i.status === "verified" ? "ok" : i.status === "error" || i.status === "conflict" ? "err" : i.status === "copied" ? "info" : undefined}>{i.status}</Badge></td>
                <td className="pathcell">{i.src_path}</td><td className="pathcell">{i.dest_path}</td><td className="num">{fmtBytes(i.size)}</td><td className={i.error ? "err" : "muted"}>{i.error ?? i.note}</td></tr>))}</tbody></table>
        </div>)}
      </Q>
    </div>
  );
}

function Plan({ ex, onExecuted }: { ex: Export; onExecuted: (j: Job) => void }) {
  const toast = useToast();
  const qc = useQueryClient();
  const [dlg, setDlg] = useState(false);
  const [ack, setAck] = useState(false);
  const [typed, setTyped] = useState("");
  const live = useQuery({ queryKey: ["export", ex.id], queryFn: () => api.exportById(ex.id), refetchInterval: 2000, retry: false, initialData: ex });
  const e = live.data ?? ex;
  const job = useQuery({ queryKey: ["job", e.job_id], queryFn: () => api.job(e.job_id!), enabled: e.job_id != null, refetchInterval: (q) => (q.state.data && !isActiveJob(q.state.data.state) ? false : 1000), retry: false });
  const exec = useMutation({
    mutationFn: () => api.executeExport(e.id, e.dry_run),
    onSuccess: (j) => { toast("ok", `Copy job #${j.id} started`); onExecuted(j); qc.invalidateQueries({ queryKey: ["export", e.id] }); qc.invalidateQueries({ queryKey: ["jobs"] }); setDlg(false); },
    onError: (er) => { toast("err", errMsg(er)); setDlg(false); },
  });
  const busy = job.data ? isActiveJob(job.data.state) : false;
  const naming = ["queued", "running"].includes(e.naming_stats?.state ?? "");
  const done = e.state === "completed" || e.state === "verified";
  return (
    <>
      <div className="panel">
        <div className="ph"><h3>Plan #{e.id}</h3><Badge kind={e.dry_run ? "info" : "accent"}>{e.dry_run ? "dry run" : "real copy"}</Badge><Badge>{e.state}</Badge><div className="grow" />
          <button className="btn danger" title={naming ? "Wait for filename generation to finish" : undefined} disabled={busy || naming || done || e.files_planned === 0 || exec.isPending} onClick={() => { setAck(false); setTyped(""); setDlg(true); }}>Execute copy...</button></div>
        <div className="pb col">
          <div className="tiles">
            <div className="tile"><div className="l">Files planned</div><div className="v">{fmtNum(e.files_planned)}</div></div>
            <div className="tile"><div className="l">Total size</div><div className="v">{fmtBytes(e.bytes_planned)}</div><div className="s">free at destination: {fmtBytes(e.dest_free_bytes)}</div></div>
            <div className="tile"><div className="l">Conflicts</div><div className={`v ${e.conflicts ? "warn" : ""}`}>{fmtNum(e.conflicts)}</div><div className="s">renamed, never overwritten</div></div>
            <div className="tile"><div className="l">Copied / verified</div><div className="v">{fmtNum(e.files_copied)} / {fmtNum(e.files_verified)}</div><div className="s">checksum verified</div></div>
            <div className="tile"><div className="l">Errors</div><div className={`v ${e.errors ? "err" : ""}`}>{fmtNum(e.errors)}</div></div>
          </div>
          {e.dest_free_bytes != null && e.bytes_planned > e.dest_free_bytes && <div className="notice err">Not enough free space at the destination for this plan.</div>}
          {e.files_planned > 0 && (e.files_copied > 0 || busy) && <Bar done={e.files_copied} total={e.files_planned} />}
          {job.data && <JobProgress job={job.data} />}
          {e.manifest_path && <div className="muted">Manifest: <span className="mono">{e.manifest_path}</span></div>}
          <h3>Destination tree preview</h3>
          <div className="tree">
            {e.tree_preview.length === 0 && <span className="faint">(empty)</span>}
            {e.tree_preview.map((t) => <div key={t.path}>{t.path || "/"} <span className="faint">{fmtNum(t.count)} files, {fmtBytes(t.bytes)}</span></div>)}
          </div>
          <div className="faint">Copy-only: sources are never modified, moved or deleted. Existing destination files are never overwritten.</div>
        </div>
      </div>
      <NamingPanel ex={e} />
      <Items id={e.id} />
      {dlg && (
        <Dialog title="Confirm copy to destination" onClose={() => setDlg(false)} footer={
          <><button className="btn" onClick={() => setDlg(false)}>Cancel</button>
            <button className="btn danger solid" disabled={!ack || typed !== "COPY" || exec.isPending} onClick={() => exec.mutate()}>Copy {fmtNum(e.files_planned)} files</button></>}>
          <div className="col">
            <p>This will <b>copy {fmtNum(e.files_planned)} files ({fmtBytes(e.bytes_planned)})</b> to <span className="mono">{e.dest_root}</span>.</p>
            <DestinationSample exportId={e.id} />
            {e.dry_run && <div className="notice warn">This plan was created as a dry run; confirming converts it into a real copy.</div>}
            <p className="muted">Originals stay untouched. Every copy is checksum-verified and recorded in a manifest. Files are never overwritten; name conflicts get a unique suffix.</p>
            <label className="chk"><input type="checkbox" checked={ack} onChange={(e) => setAck(e.target.checked)} /> I reviewed the plan and the destination folder</label>
            <label className="field">Type COPY to confirm<input value={typed} onChange={(e) => setTyped(e.target.value)} /></label>
          </div>
        </Dialog>)}
    </>
  );
}

export default function Consolidation() {
  const toast = useToast();
  const qc = useQueryClient();
  const [dest, setDest] = useState("");
  const [layout, setLayout] = useState<ExportLayout>("date");
  const [template, setTemplate] = useState("{year}/{month:02}/{name}");
  const [filter, setFilter] = useState<ImageQuery>({});
  const [showFilter, setShowFilter] = useState(false);
  const [incUnc, setIncUnc] = useState(true);
  const [dry, setDry] = useState(true);
  const [pick, setPick] = useState(false);
  const [planId, setPlanId] = useState<number | null>(null);
  const [naming, setNaming] = useState<NamingOptions>(DEFAULT_NAMING);
  const hist = useQuery({ queryKey: ["exports"], queryFn: api.exports, retry: false });
  const plan = useQuery({ queryKey: ["export", planId], queryFn: () => api.exportById(planId!), enabled: planId != null, retry: false });
  const mk = useMutation({
    mutationFn: () => api.planExport({ dest_root: dest.trim(), layout, template: layout === "custom" ? template : null, filter: { ...filter, sort: undefined }, include_uncertain_duplicates: incUnc, dry_run: dry, naming }),
    onSuccess: (e) => {
      setPlanId(e.id); qc.setQueryData(["export", e.id], e); qc.invalidateQueries({ queryKey: ["exports"] }); toast("ok", `Plan #${e.id} created`);
      if (naming.enabled) api.generateNames(e.id, {}).then(() => qc.invalidateQueries({ queryKey: ["naming", e.id] })).catch((er) => toast("err", errMsg(er)));
    },
    onError: (e) => toast("err", errMsg(e)),
  });
  const qp = useMutation({ mutationFn: api.quarantinePlan, onError: (e) => toast("err", errMsg(e)) });
  return (
    <div className="page">
      <PageHead title="Consolidation" />
      <AutoConsolidate onPlan={(id) => { setPlanId(id); qc.invalidateQueries({ queryKey: ["exports"] }); }} />
      <div className="panel">
        <div className="ph"><h3>Custom export plan (manual)</h3></div>
        <div className="pb col">
          <div className="row">
            <input className="grow" placeholder="Destination folder (new or empty folder recommended)" value={dest} onChange={(e) => setDest(e.target.value)} />
            <button className="btn" onClick={() => setPick(true)}>Browse...</button>
          </div>
          <div className="form-grid">
            <label className="field">Layout
              <select value={layout} onChange={(e) => setLayout(e.target.value as ExportLayout)}>
                <option value="date">By date (year/month)</option><option value="category">By category</option><option value="person">By person</option><option value="original">Original structure</option><option value="organized">Organized (primary category → folder)</option><option value="custom">Custom template</option>
              </select></label>
            {layout === "custom" && <label className="field">Template<input value={template} onChange={(e) => setTemplate(e.target.value)} /></label>}
          </div>
          {layout === "custom" && <div className="faint">Placeholders: {"{year} {month:02} {day:02} {category} {person} {name} {ext}"}</div>}
          <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
            <label className="chk"><input type="checkbox" checked={incUnc} onChange={(e) => setIncUnc(e.target.checked)} /> Keep all members of uncertain duplicate groups</label>
            <label className="chk"><input type="checkbox" checked={dry} onChange={(e) => setDry(e.target.checked)} /> Dry run (plan only)</label>
            <button className="btn sm" onClick={() => setShowFilter(!showFilter)}>{showFilter ? "Hide" : "Show"} filter</button>
          </div>
          {showFilter && <div style={{ maxHeight: 320, overflow: "auto", border: "1px solid var(--line)" }}><FilterPanel q={filter} onChange={setFilter} hideSort /></div>}
          <div style={{ borderTop: "1px solid var(--line)", paddingTop: 8 }}>
            <h3 style={{ margin: "0 0 6px" }}>Intelligent file naming</h3>
            <NamingOptionsForm value={naming} onChange={setNaming} />
          </div>
          <div className="row">
            <button className="btn primary" disabled={!dest.trim() || mk.isPending} onClick={() => mk.mutate()}>{mk.isPending ? "Planning..." : "Create plan"}</button>
            <span className="faint">Creating a plan copies nothing. Byte-identical copies are exported once. Visual duplicates are skipped only in groups you reviewed (Accept/Keep selected) in Duplicates; unreviewed groups export every member.</span>
          </div>
        </div>
      </div>
      {planId != null && (plan.isError ? <NotReady error={plan.error} /> : plan.data && <Plan key={plan.data.id} ex={plan.data} onExecuted={() => undefined} />)}

      <div className="grid2">
        <div className="panel">
          <div className="ph"><h3>Previous plans</h3></div>
          <Q q={hist} empty={(d) => d.length === 0}>{(list) => (
            <table className="t"><thead><tr><th>#</th><th>Destination</th><th>State</th><th className="num">Files</th><th>Created</th><th /></tr></thead>
              <tbody>{list.map((x) => <tr key={x.id}><td>{x.id}</td><td className="pathcell">{x.dest_root}</td><td><Badge kind={x.dry_run ? "info" : undefined}>{x.dry_run ? "dry-run " : ""}{x.state}</Badge></td><td className="num">{fmtNum(x.files_planned)}</td><td>{fmtDate(x.created_at)}</td><td><button className="btn sm" onClick={() => setPlanId(x.id)}>Open</button></td></tr>)}</tbody></table>)}
          </Q>
        </div>
        <div className="panel">
          <div className="ph"><h3>Duplicate quarantine plan</h3></div>
          <div className="pb col">
            <div className="notice">Dry-run only. This writes a manifest describing which redundant duplicates <b>would</b> be quarantined. <b>Nothing is moved, renamed or deleted.</b></div>
            <div><button className="btn" disabled={qp.isPending} onClick={() => qp.mutate()}>Generate quarantine plan (dry run)</button></div>
            {qp.data && <div>
              <div>{fmtNum(qp.data.groups)} groups, {fmtNum(qp.data.files)} files, {fmtBytes(qp.data.bytes)}</div>
              <div className="muted">Manifest: <span className="mono">{qp.data.manifest_path}</span></div>
              <div className="faint">Generated {fmtDate(qp.data.generated_at)}. No files were moved.</div></div>}
          </div>
        </div>
      </div>
      <ArchiveVerify exports={hist.data} />
      {pick && <FolderPicker title="Choose destination folder" onClose={() => setPick(false)} onPick={(p) => { setDest(p); setPick(false); }} />}
    </div>
  );
}
