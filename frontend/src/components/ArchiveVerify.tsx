import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ShieldCheck } from "lucide-react";
import { ApiError, api, verifyCsvUrl } from "../api/client";
import type { Export, Verification } from "../api/types";
import { Badge, errMsg, fmtDate, fmtNum, isActiveJob, useToast } from "./common";
import { JobProgress } from "./jobs";

const OKISH = new Set(["ok", "verified", "match", "matched"]);
const statusKind = (s: string) => (OKISH.has(s) ? "ok" : /miss|mismatch|corrupt|error|fail|changed/i.test(s) ? "err" : "warn");

function Results({ v }: { v: Verification }) {
  const [status, setStatus] = useState("");
  const [off, setOff] = useState(0);
  const detail = useQuery({ queryKey: ["verification", v.id], queryFn: () => api.verification(v.id), retry: false, initialData: v, refetchInterval: (q) => (q.state.data?.state && ["queued", "running"].includes(String(q.state.data.state)) ? 2000 : false) });
  const items = useQuery({ queryKey: ["verifitems", v.id, status, off], queryFn: () => api.verificationItems(v.id, status || undefined, off, 200), retry: false });
  const totals = detail.data?.totals ?? {};
  const statuses = Object.keys(totals).filter((k) => typeof totals[k] === "number" && !["total", "files", "items"].includes(k));
  return (
    <div className="col" data-testid="verify-results">
      <div className="tiles">
        {Object.entries(totals).map(([k, n]) => (
          <div key={k} className="tile" style={{ cursor: statuses.includes(k) ? "pointer" : undefined, borderColor: status === k ? "var(--accent)" : undefined }}
            onClick={() => statuses.includes(k) && (setStatus(status === k ? "" : k), setOff(0))}>
            <div className="l">{k.replace(/_/g, " ")}</div><div className={`v ${statuses.includes(k) && !OKISH.has(k) && n ? "err" : ""}`}>{fmtNum(Number(n))}</div></div>))}
      </div>
      <div className="row">
        <select value={status} onChange={(e) => { setStatus(e.target.value); setOff(0); }} aria-label="Status filter">
          <option value="">All statuses</option>
          {[...new Set([...statuses, "ok", "missing", "mismatch", "error"])].map((s) => <option key={s} value={s}>{s}</option>)}
        </select>
        {items.data && <span className="muted">{fmtNum(items.data.total)} items</span>}
        <div className="grow" />
        <a className="btn sm" href={verifyCsvUrl(v.id)} download>Download CSV report</a>
        <button className="btn sm" disabled={off === 0} onClick={() => setOff(Math.max(0, off - 200))}>Prev</button>
        <button className="btn sm" disabled={!items.data || off + 200 >= items.data.total} onClick={() => setOff(off + 200)}>Next</button>
      </div>
      {items.isError ? <div className="notice err">{errMsg(items.error)}</div> : items.data && (
        <div style={{ maxHeight: 340, overflow: "auto" }}>
          <table className="t"><thead><tr><th>Status</th><th>Path</th><th>Detail</th></tr></thead>
            <tbody>{items.data.items.map((i, k) => (
              <tr key={k}><td><Badge kind={statusKind(i.status)}>{i.status}</Badge></td><td className="pathcell">{i.path}</td>
                <td className="muted">{i.error ?? i.note ?? (i.expected && i.actual ? `expected ${String(i.expected).slice(0, 12)}, got ${String(i.actual).slice(0, 12)}` : "")}</td></tr>))}</tbody></table>
          {items.data.items.length === 0 && <div className="empty">Nothing matches this filter.</div>}
        </div>)}
    </div>
  );
}

/** Verify a finished archive/export against its manifest (read-only: re-reads and re-hashes, never modifies). */
export default function ArchiveVerify({ exports }: { exports?: Export[] }) {
  const toast = useToast();
  const qc = useQueryClient();
  const list = useQuery({ queryKey: ["verifications"], queryFn: api.verifications, retry: false, refetchInterval: 8000 });
  const missing = list.error instanceof ApiError && list.error.missing;
  const finished = (exports ?? []).filter((e) => !e.dry_run && e.files_copied > 0);
  const [exportId, setExportId] = useState<string>("");
  const [dest, setDest] = useState("");
  const [jobId, setJobId] = useState<number | null>(null);
  const [openId, setOpenId] = useState<number | null>(null);
  const job = useQuery({ queryKey: ["job", jobId], queryFn: () => api.job(jobId!), enabled: jobId != null, retry: false,
    refetchInterval: (q) => (q.state.data && !isActiveJob(q.state.data.state) ? false : 1000) });
  const start = useMutation({
    mutationFn: () => api.verifyArchive(exportId ? { export_id: Number(exportId) } : { dest_root: dest.trim() }),
    onSuccess: (j) => { setJobId(j.id); toast("ok", `Verification job #${j.id} started`); qc.invalidateQueries({ queryKey: ["jobs"] }); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const running = job.data != null && isActiveJob(job.data.state);
  if (missing) return <div className="panel"><div className="ph"><h3><ShieldCheck size={13} /> Verify archive</h3></div><div className="pb"><div className="notice warn">Archive verification is not available on this backend yet.</div></div></div>;
  
  const target = list.data?.find((v) => v.id === openId) ?? list.data?.[0];
  return (
    <div className="panel" data-testid="verify-archive">
      <div className="ph"><h3><ShieldCheck size={13} /> Verify archive</h3><span className="muted">re-reads the copied files and compares them with the manifest; read-only</span></div>
      <div className="pb col">
        <div className="row" style={{ flexWrap: "wrap" }}>
          <select value={exportId} onChange={(e) => setExportId(e.target.value)} aria-label="Export to verify">
            <option value="">Folder instead (type path)...</option>
            {finished.map((e) => <option key={e.id} value={e.id}>Plan #{e.id}: {e.dest_root}</option>)}
          </select>
          {!exportId && <input className="grow" placeholder="Archive folder, e.g. D:\Archive" value={dest} onChange={(e) => setDest(e.target.value)} />}
          <button className="btn primary" disabled={start.isPending || running || (!exportId && !dest.trim())} onClick={() => start.mutate()}>Verify archive</button>
        </div>
        {job.data && (running || job.data.state !== "completed") && <JobProgress job={job.data} />}
        {list.data && list.data.length > 0 && (
          <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
            <span className="muted">Previous verifications:</span>
            {list.data.slice(0, 8).map((v) => <button key={v.id} className={`btn sm ${target?.id === v.id ? "active" : ""}`} onClick={() => setOpenId(v.id)}>#{v.id}{v.created_at ? ` ${fmtDate(v.created_at).slice(0, 16)}` : ""}</button>)}
          </div>)}
        {target ? <Results key={target.id} v={target} /> : <div className="faint">Pick or run a verification to see results. Statuses can be filtered; the CSV report lists every file.</div>}
      </div>
    </div>
  );
}
