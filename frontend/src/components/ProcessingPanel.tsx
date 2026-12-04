import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { ClipboardCheck } from "lucide-react";
import { ApiError, api } from "../api/client";
import type { Job, SystemMetrics } from "../api/types";
import { Badge, JOB_STATE_KIND, NotReady, Bar, fmtBytes, fmtDate, fmtNum, isActiveJob } from "./common";
import { JobControls, JobProgress, activeJobOf, useJobs } from "./jobs";

function Util({ label, pct, detail }: { label: string; pct: number | null; detail: string }) {
  return (
    <div style={{ minWidth: 150, flex: 1 }}>
      <div className="row"><span className="muted">{label}</span><span className="grow" /><span className="mono">{pct != null ? `${pct.toFixed(0)}%` : "-"}</span></div>
      <Bar done={pct ?? 0} total={100} />
      <div className="faint">{detail}</div>
    </div>
  );
}

export function ResourceBars({ m }: { m: SystemMetrics }) {
  const ram = m.ram_total_mb ? (m.ram_used_mb / m.ram_total_mb) * 100 : null;
  const vram = m.gpu.vram_total_mb ? ((m.gpu.vram_used_mb ?? 0) / m.gpu.vram_total_mb) * 100 : null;
  return (
    <div className="row" style={{ gap: 14, flexWrap: "wrap" }} data-testid="resource-bars">
      <Util label="CPU" pct={m.cpu_pct} detail={`${m.cpu_count} threads`} />
      <Util label="RAM" pct={ram} detail={`${fmtBytes(m.ram_used_mb * 1048576)} / ${fmtBytes(m.ram_total_mb * 1048576)} (app ${fmtBytes(m.process_rss_mb * 1048576)})`} />
      <Util label="GPU" pct={m.gpu.utilization_pct} detail={m.gpu.name ?? "no GPU"} />
      <Util label="VRAM" pct={vram} detail={`${m.gpu.vram_used_mb ?? "-"} / ${m.gpu.vram_total_mb ?? "-"} MB`} />
    </div>
  );
}

function JobErrors({ job }: { job: Job }) {
  const q = useQuery({ queryKey: ["joberrors", job.id], queryFn: () => api.jobErrors(job.id), retry: false, refetchInterval: isActiveJob(job.state) ? 4000 : false });
  if (q.isError) return <div className="faint">Error list unavailable.</div>;
  if (!q.data?.length) return <div className="faint">No errors recorded.</div>;
  return (
    <div style={{ maxHeight: 180, overflow: "auto" }}>
      <table className="t"><thead><tr><th>Stage</th><th>Path</th><th>Error</th></tr></thead>
        <tbody>{q.data.slice(0, 200).map((e) => <tr key={e.id}><td>{e.stage}</td><td className="pathcell">{e.path}</td><td className="err">{e.error}</td></tr>)}</tbody></table>
      {q.data.length > 200 && <div className="faint">Showing first 200 of {fmtNum(q.data.length)}.</div>}
    </div>
  );
}

/** Dashboard processing panel: current job with stage/rate/ETA/errors, queue, and live resource use. */
export default function ProcessingPanel() {
  const jobs = useJobs();
  const sys = useQuery({ queryKey: ["system"], queryFn: api.system, refetchInterval: 2000, retry: false });
  const job = activeJobOf(jobs.data);
  const queued = jobs.data?.filter((j) => isActiveJob(j.state) && j.id !== job?.id) ?? [];
  const recent = jobs.data?.filter((j) => !isActiveJob(j.state)).slice(0, 3) ?? [];
  const [showErr, setShowErr] = useState(false);
  return (
    <div className="panel" data-testid="processing-panel">
      <div className="ph"><h3>Processing</h3>{job && <Badge kind={JOB_STATE_KIND[job.state]}>{job.state}</Badge>}<div className="grow" />{job && <JobControls job={job} />}</div>
      <div className="pb col">
        {sys.data ? <ResourceBars m={sys.data} /> : sys.isError ? <NotReady error={sys.error} /> : <div className="muted">Loading...</div>}
        {jobs.isError ? <NotReady error={jobs.error} /> : job ? (
          <>
            <JobProgress job={job} />
            {job.error_count > 0 && <div><button className="btn sm" onClick={() => setShowErr(!showErr)}>{showErr ? "Hide" : "Show"} {fmtNum(job.error_count)} errors</button>
              <span className="faint"> Errors are recorded per file; the job continues past them.</span></div>}
            {showErr && <JobErrors job={job} />}
          </>
        ) : <div className="muted">Idle. Start a scan from Sources, or run the workflow from Settings.</div>}
        {queued.length > 0 && <div className="muted">Queued: {queued.map((j) => `#${j.id} ${j.kind}`).join(", ")}</div>}
        {!job && recent.length > 0 && (
          <table className="t"><tbody>{recent.map((j) => (
            <tr key={j.id}><td>#{j.id} {j.kind}</td><td><Badge kind={JOB_STATE_KIND[j.state]}>{j.state}</Badge></td><td className="muted">{fmtDate(j.finished_at)}</td>
              <td className={j.error_count ? "err" : "muted"}>{j.error_count} errors</td></tr>))}</tbody></table>)}
      </div>
    </div>
  );
}

/** Backend links that are not UI routes. */
const LINKS: Record<string, string> = { "/archive": "/consolidation" };
const LABELS: Record<string, string> = {
  uncertain_duplicates: "Uncertain duplicate groups to review", low_confidence_categories: "Low-confidence category assignments",
  unnamed_people: "People without a name", failed_files: "Files that failed to read", unverified_exports: "Archive copies not yet verified",
  ambiguous_categories: "Images with uncertain category matches", category_conflicts: "Manual category choices that break a rule",
};

/** Review queue: counts of things that need a human decision, each linking to the right page. */
export function ReviewQueuePanel() {
  const q = useQuery({ queryKey: ["reviewqueue"], queryFn: api.reviewQueue, retry: false, refetchInterval: 15000 });
  if (q.isError && q.error instanceof ApiError && q.error.missing) return null;
  return (
    <div className="panel" data-testid="review-queue">
      <div className="ph"><h3><ClipboardCheck size={13} /> Review queue</h3><span className="muted">nothing here is changed automatically</span></div>
      <div className="pb">
        {q.isError ? <NotReady error={q.error} /> : !q.data ? <div className="muted">Loading...</div> : (() => {
          const items = q.data.items.filter((i) => i.count > 0);
          return items.length === 0 ? <div className="muted">Nothing needs review.</div> : (
            <div className="tiles">
              {items.map((i) => (
                <div key={i.kind} className="tile" data-kind={i.kind}>
                  <Link to={LINKS[i.link] ?? i.link} style={{ textDecoration: "none", color: "inherit", display: "block" }}>
                    <div className="l">{LABELS[i.kind] ?? i.kind.replace(/_/g, " ")}</div><div className="v">{fmtNum(i.count)}</div><div className="s">Open</div>
                  </Link>
                  {(i.categories ?? []).length > 0 && (
                    <div className="col" style={{ gap: 2, marginTop: 4 }}>
                      {(i.categories ?? []).slice(0, 6).map((c) => (
                        <Link key={c.category_id} to={c.link} className="faint" data-testid="review-category-link">{c.name} ({fmtNum(c.count)})</Link>))}
                      {(i.categories ?? []).length > 6 && <span className="faint">and {(i.categories ?? []).length - 6} more</span>}
                    </div>)}
                </div>))}
            </div>);
        })()}
      </div>
    </div>
  );
}
