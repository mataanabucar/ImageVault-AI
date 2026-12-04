import { useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import type { AdoptApplyReport, AdoptEntry, AdoptResult, Job } from "../api/types";
import { Badge, FolderPicker, errMsg, fmtBytes, fmtNum, isActiveJob, useToast } from "./common";
import { JobProgress } from "./jobs";

const entryPath = (e: AdoptEntry) => e.rel_path;
const entrySize = (e: AdoptEntry) => e.size ?? null;
const entryNote = (e: AdoptEntry) => [e.reason, e.detail].filter(Boolean).join(" - ");

type Tab = "verified" | "missing" | "changed" | "untracked" | "matched_untracked" | "conflicts";
const TABS: { id: Tab; label: string; hint: string }[] = [
  { id: "verified", label: "Verified", hint: "Files in the archive that match what ImageVault copied." },
  { id: "missing", label: "Missing", hint: "Expected files that are not in the folder any more." },
  { id: "changed", label: "Changed", hint: "Files whose content differs from what was copied. They will be left alone." },
  { id: "untracked", label: "Untracked", hint: "Other files in the folder. They are never touched." },
  { id: "matched_untracked", label: "Possibly ours", hint: "Untracked files whose content matches an image in your library. Tick the ones to claim." },
  { id: "conflicts", label: "Conflicts", hint: "Paths that cannot be adopted safely." },
];

export default function AdoptWizard({ onClose, onDone }: { onClose: () => void; onDone: () => void }) {
  const toast = useToast();
  const qc = useQueryClient();
  const [root, setRoot] = useState("");
  const [exportId, setExportId] = useState("");
  const [name, setName] = useState("");
  const [pick, setPick] = useState(false);
  const [jobId, setJobId] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [tab, setTab] = useState<Tab>("verified");
  const [claim, setClaim] = useState<Set<string>>(new Set());
  const [claimAll, setClaimAll] = useState(false);
  const [report, setReport] = useState<AdoptApplyReport | null>(null);
  const exps = useQuery({ queryKey: ["exports"], queryFn: api.exports, retry: false });
  const job = useQuery({
    queryKey: ["archive-adopt-job", jobId], queryFn: () => api.job(jobId!), enabled: jobId != null, retry: false,
    refetchInterval: (q) => (q.state.data && !isActiveJob(q.state.data.state) ? false : 1000),
  });
  const done = job.data?.state === "completed";
  const res = useQuery({ queryKey: ["archive-adopt-result", jobId], queryFn: () => api.archiveAdoptResult(jobId!), enabled: done, retry: false });

  const start = async () => {
    setBusy(true); setErr(null);
    try {
      const j: Job = await api.archiveAdoptPreview({ root: root.trim(), ...(name.trim() ? { name: name.trim() } : {}), ...(exportId ? { export_ids: [Number(exportId)] } : {}) });
      setJobId(j.id); setClaim(new Set()); setClaimAll(false); setReport(null); setTab("verified");
    } catch (e) { setErr(errMsg(e)); } finally { setBusy(false); }
  };
  const apply = async () => {
    if (jobId == null) return;
    setBusy(true); setErr(null);
    try {
      const r = await api.archiveAdoptApply(jobId, { ...(name.trim() ? { name: name.trim() } : {}), claim_rel_paths: [...claim], claim_all_verified: claimAll, confirm: true });
      qc.invalidateQueries({ queryKey: ["archives"] });
      const ad = r.adoption;
      setReport(ad);
      toast("ok", `Archive adopted (${fmtNum(ad.entries)} files tracked, ${fmtNum(ad.missing)} missing, ${fmtNum(ad.claimed)} claimed${ad.skipped_claims?.length ? `, ${fmtNum(ad.skipped_claims.length)} claims skipped` : ""}). No files were changed.`);
      if (!ad.skipped_claims?.length) onDone();
    } catch (e) { setErr(errMsg(e)); } finally { setBusy(false); }
  };

  const d: Partial<AdoptResult> = res.data ?? {};
  const count = (t: Tab) => d.totals?.[t] ?? (d[t] as AdoptEntry[] | undefined)?.length ?? 0;
  const nSel = claim.size + (claimAll ? count("verified") : 0);
  const rows = useMemo(() => ((d[tab] as AdoptEntry[] | undefined) ?? []).slice(0, 1000), [d, tab]);

  return (
    <div className="panel" data-testid="adopt-wizard">
      <div className="ph"><h3>Adopt existing archive</h3><div className="grow" /><button className="btn sm" onClick={onClose}>Close</button></div>
      <div className="pb col">
        {jobId == null && <>
          <div className="muted">Point ImageVault at a folder that is already an archive (for example one created by an earlier export). This is a read-only scan: it hashes files but never changes them.</div>
          <div className="row">
            <input className="grow" placeholder="Existing archive folder, e.g. G:\Archive" value={root} onChange={(e) => setRoot(e.target.value)} />
            <button className="btn" onClick={() => setPick(true)}>Browse...</button>
          </div>
          <label className="field">Created by export (optional)
            <select value={exportId} onChange={(e) => setExportId(e.target.value)}>
              <option value="">None - match files by content</option>
              {(exps.data ?? []).map((x) => <option key={x.id} value={x.id}>#{x.id} {x.dest_root}</option>)}
            </select></label>
          <label className="field">Archive name<input value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Family archive" /></label>
          {err && <div className="notice err">{err}</div>}
          <div className="row"><button className="btn primary" disabled={busy || !root.trim() || !name.trim()} onClick={start}>Scan folder (read-only)</button></div>
        </>}
        {jobId != null && job.data && !done && <>
          <JobProgress job={job.data} />
          {(job.data.state === "failed" || job.data.state === "cancelled") && <div className="notice err">The scan did not finish{job.data.message ? `: ${job.data.message}` : ""}.</div>}
        </>}
        {done && res.isError && <div className="notice warn">{errMsg(res.error)}</div>}
        {done && res.data && <>
          <div className="tiles">
            {TABS.map((t) => (
              <div key={t.id} className="tile" style={{ cursor: "pointer", borderColor: tab === t.id ? "var(--accent)" : undefined }} onClick={() => setTab(t.id)}>
                <div className="l">{t.label}</div>
                <div className={`v ${(t.id === "conflicts" || t.id === "changed" || t.id === "missing") && count(t.id) ? "warn" : ""}`}>{fmtNum(count(t.id))}</div></div>))}
          </div>
          <div className="faint">{TABS.find((t) => t.id === tab)?.hint}</div>
          <div style={{ maxHeight: 340, overflow: "auto" }}>
            <table className="t"><thead><tr>{(tab === "matched_untracked" || (tab === "verified" && !claimAll)) && <th></th>}<th>Path</th><th className="num">Size</th><th>Note</th></tr></thead>
              <tbody>
                {rows.length === 0 && <tr><td colSpan={4} className="faint">Nothing here.</td></tr>}
                {rows.map((e, i) => {
                  const p = entryPath(e);
                  return (
                    <tr key={p + i}>
                      {(tab === "matched_untracked" || (tab === "verified" && !claimAll)) && <td><input type="checkbox" checked={claim.has(p)} aria-label={`Claim ${p}`}
                        onChange={() => setClaim((s) => { const n = new Set(s); if (n.has(p)) n.delete(p); else n.add(p); return n; })} /></td>}
                      <td className="pathcell">{p}</td><td className="num">{fmtBytes(entrySize(e))}</td><td className="muted">{entryNote(e)}</td></tr>);
                })}
              </tbody></table>
          </div>
          {count(tab) > rows.length && <div className="faint">Showing the first {fmtNum(rows.length)} of {fmtNum(count(tab))} entries.</div>}
          {tab === "verified" && count("verified") > 0 && (
            <label className="row"><input type="checkbox" checked={claimAll} onChange={(e) => setClaimAll(e.target.checked)} />
              <span>Claim all verified files ({fmtNum(count("verified"))})</span></label>)}
          {(tab === "matched_untracked" || tab === "verified") && (d[tab] ?? []).length > 0 && !(tab === "verified" && claimAll) && (
            <div className="row">
              <span className="muted">{claim.size} selected</span>
              <button className="btn sm" onClick={() => setClaim((s) => new Set([...s, ...(d[tab] ?? []).map(entryPath)]))}>Select all listed</button>
              <button className="btn sm" onClick={() => setClaim(new Set())}>Select none</button>
            </div>)}
          {count("conflicts") > 0 && <div className="notice warn"><Badge kind="warn">Conflicts</Badge> {fmtNum(count("conflicts"))} paths will be left alone and reported in the first sync preview.</div>}
          <label className="field">Archive name<input value={name} onChange={(e) => setName(e.target.value)} /></label>
          {err && <div className="notice err">{err}</div>}
          {report && (
            <div className="notice warn" data-testid="adopt-report">
              Adopted: {fmtNum(report.entries)} entries, {fmtNum(report.claimed)} claimed, {fmtNum(report.unclaimed_verified ?? 0)} verified files left unclaimed.
              {report.skipped_claims?.length > 0 && <>
                <div>{fmtNum(report.skipped_claims.length)} claims skipped (files changed since the scan or not claimable):</div>
                <ul>{report.skipped_claims.slice(0, 50).map((s) => <li key={s.rel_path}><span className="mono">{s.rel_path}</span> - {s.reason}</li>)}</ul>
                <button className="btn sm" onClick={onDone}>Done</button></>}
            </div>)}
          <div className="row">
            <button className="btn primary" disabled={busy || nSel === 0 || !name.trim()} onClick={apply}>Adopt selected files (no files will be changed)</button>
            <button className="btn" onClick={() => { setJobId(null); setErr(null); }}>Scan again</button>
          </div>
        </>}
      </div>
      {pick && <FolderPicker title="Choose existing archive folder" onClose={() => setPick(false)} onPick={(x) => { setRoot(x); setPick(false); }} />}
    </div>
  );
}
