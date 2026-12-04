import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { ApiError, api } from "../api/client";
import { isProjectActive, projectsApi, STEP_LABELS } from "../api/projects";
import { Badge, JOB_STATE_KIND, NotReady, PageHead, Q, fmtBytes, fmtDate, fmtNum, isActiveJob } from "../components/common";
import { JobControls, JobProgress, useJobs } from "../components/jobs";
import { reviewLink, reviewTotal, useReviewSummary } from "../components/useReviewSummary";
import { archiveBadge } from "./Archives";

function Empty({ title, text, to, cta }: { title: string; text: string; to: string; cta: string }) {
  return (
    <div className="empty-cta"><b>{title}</b><span className="muted">{text}</span><Link className="btn primary" to={to}>{cta}</Link></div>
  );
}

function Projects() {
  const q = useQuery({ queryKey: ["projects"], queryFn: projectsApi.list, retry: false, refetchInterval: 10000 });
  if (q.isError && q.error instanceof ApiError && q.error.missing) return null;
  const active = (q.data ?? []).filter(isProjectActive);
  return (
    <div className="panel">
      <div className="ph"><h3>Organization projects</h3><div className="grow" /><Link className="btn sm" to="/projects">All projects</Link></div>
      <div className="pb col">
        {q.isError ? <NotReady error={q.error} /> : active.length === 0
          ? <Empty title="Organize a photo collection step by step" text="A project guides you from choosing sources to a verified archive. Nothing is changed until you approve a preview." to="/projects?new=1" cta="Start a project" />
          : active.map((p) => (
            <div className="row" key={p.id}>
              <b>{p.name}</b><Badge kind="info">{STEP_LABELS.find((s) => s[0] === p.step)?.[1] ?? p.step}</Badge>
              <span className="faint">updated {fmtDate(p.updated_at)}</span><div className="grow" />
              <Link className="btn primary sm" to={`/projects/${p.id}`}>Continue project</Link>
            </div>))}
      </div>
    </div>
  );
}

function Jobs() {
  const jobs = useJobs();
  const active = (jobs.data ?? []).filter((j) => isActiveJob(j.state));
  return (
    <div className="panel" data-testid="overview-jobs">
      <div className="ph"><h3>Active jobs</h3><div className="grow" /><Link className="btn sm" to="/dashboard">Processing activity</Link></div>
      <div className="pb col">
        {jobs.isError ? <NotReady error={jobs.error} /> : active.length === 0 ? <div className="muted">Idle. Nothing is running.</div>
          : active.slice(0, 4).map((j) => (
            <div key={j.id} className="col" style={{ gap: 3 }}>
              <div className="row"><b>#{j.id} {j.kind}</b><Badge kind={JOB_STATE_KIND[j.state]}>{j.state}</Badge><div className="grow" /><JobControls job={j} small /></div>
              <JobProgress job={j} />
            </div>))}
      </div>
    </div>
  );
}

function Review() {
  const q = useReviewSummary();
  const kinds = (q.data ?? []).filter((k) => k.count > 0);
  return (
    <div className="panel" data-testid="overview-review">
      <div className="ph"><h3>Needs your review</h3>{q.data && <Badge kind={reviewTotal(q.data) ? "accent" : "ok"}>{fmtNum(reviewTotal(q.data))}</Badge>}<div className="grow" /><Link className="btn sm" to="/review">Open review center</Link></div>
      <div className="pb">
        {q.isError ? <NotReady error={q.error} /> : !q.data ? <div className="muted">Loading...</div> : kinds.length === 0 ? <div className="muted">Nothing needs review. Nothing is changed automatically.</div> : (
          <div className="tiles">
            {kinds.map((k) => (
              <Link key={k.kind} className="tile card-link" to={reviewLink(k.kind)}><div className="l">{k.label}</div><div className="v">{fmtNum(k.count)}</div><div className="s">Review</div></Link>))}
          </div>)}
      </div>
    </div>
  );
}

function Archives() {
  const q = useQuery({ queryKey: ["archives"], queryFn: api.archives, retry: false, refetchInterval: 8000 });
  if (q.isError && q.error instanceof ApiError && q.error.missing) return null;
  const list = q.data ?? [];
  const count = (label: string) => list.filter((a) => archiveBadge(a).label === label).length;
  return (
    <div className="panel" data-testid="overview-archives">
      <div className="ph"><h3>Managed archives</h3><div className="grow" /><Link className="btn sm" to="/archives">Manage</Link></div>
      <div className="pb">
        {q.isError ? <NotReady error={q.error} /> : !q.data ? <div className="muted">Loading...</div> : list.length === 0
          ? <Empty title="No managed archive yet" text="Create a destination folder that ImageVault keeps in sync, after you approve each preview." to="/consolidation" cta="Create archive" />
          : (
            <>
              <div className="tiles">
                <div className="tile ok"><div className="l">Up to date</div><div className="v">{count("Up to date")}</div></div>
                <div className="tile warn"><div className="l">Out of sync</div><div className="v">{count("Out of sync") + count("Awaiting review")}</div></div>
                <div className="tile err"><div className="l">Conflicts</div><div className="v">{count("Conflicts")}</div></div>
                <div className="tile err"><div className="l">Offline</div><div className="v">{count("Offline")}</div></div>
              </div>
              <table className="t" style={{ marginTop: 6 }}><tbody>
                {list.map((a) => { const b = archiveBadge(a); return (
                  <tr key={a.id}><td><Link to="/archives">{a.name}</Link></td><td><Badge kind={b.kind}>{b.label}</Badge></td><td className="muted">synced {fmtDate(a.last_sync_at)}</td></tr>); })}
              </tbody></table>
            </>)}
      </div>
    </div>
  );
}

export default function Overview() {
  const stats = useQuery({ queryKey: ["stats"], queryFn: api.stats, refetchInterval: 5000, retry: false });
  const sources = useQuery({ queryKey: ["sources"], queryFn: api.sources, retry: false });
  const noSources = sources.data?.length === 0;
  return (
    <div className="page">
      <PageHead title="Overview" />
      {noSources ? (
        <Empty title="Add a photo folder to begin" text="ImageVault reads your folders without ever changing them. Add one, or start a guided project that does it for you." to="/projects?new=1" cta="Start a guided project" />
      ) : (
        <Q q={stats}>{(s) => (
          <div className="tiles">
            <div className="tile"><div className="l">Images</div><div className="v">{fmtNum(s.unique_contents)}</div><div className="s">{fmtNum(s.files_included)} files, {fmtBytes(s.total_bytes)}</div></div>
            <div className="tile"><div className="l">Sources</div><div className="v">{fmtNum(s.sources)}</div><div className="s">last scan {fmtDate(s.last_scan_at)}</div></div>
            <div className="tile"><div className="l">Duplicates</div><div className="v">{fmtNum(s.exact_duplicate_files + s.visual_groups_confirmed)}</div><div className="s">{fmtBytes(s.recoverable_bytes_exact + s.recoverable_bytes_visual)} recoverable</div></div>
            <div className="tile"><div className="l">AI analysis</div><div className="v">{fmtNum(s.ai_done)}</div><div className="s">{fmtNum(s.ai_pending)} pending</div></div>
            <div className="tile"><div className="l">Errors</div><div className={`v ${s.errors ? "warn" : ""}`}>{fmtNum(s.corrupt_files + s.errors)}</div><div className="s">{fmtNum(s.excluded_files)} excluded</div></div>
          </div>)}</Q>
      )}
      <Projects />
      <div className="grid2"><Jobs /><Review /></div>
      <Archives />
    </div>
  );
}
