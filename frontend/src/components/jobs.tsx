import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Pause, Play, Square } from "lucide-react";
import { api } from "../api/client";
import type { Job } from "../api/types";
import { Badge, Bar, JOB_STATE_KIND, fmtBytes, fmtDur, fmtNum, isActiveJob, useToast, errMsg } from "./common";

/** Last seen state per job id (shared by every useJobs observer) so a job finishing is detected exactly once. */
const seenJobs = new Map<number, string>();
const DATA_KEYS = ["categories", "images", "content", "explain", "reviewqueue", "search", "stats", "aistatus", "ai-actions", "category-conflicts", "category-preview", "dupsummary", "dupgroups", "archives", "archive-plan", "archive-plan-all", "archive-history"];

export function useJobs(limit = 30) {
  const qc = useQueryClient();
  return useQuery({
    queryKey: ["jobs", limit],
    queryFn: async () => {
      const jobs = await api.jobs(limit);
      const first = seenJobs.size === 0;
      let finished = false;
      for (const j of jobs) {
        const prev = seenJobs.get(j.id);
        if (!first && prev !== j.state && !isActiveJob(j.state)) finished = true;
        seenJobs.set(j.id, j.state);
      }
      if (finished) for (const k of DATA_KEYS) qc.invalidateQueries({ queryKey: [k] });
      return jobs;
    },
    refetchInterval: (q) => ((q.state.data as Job[] | undefined)?.some((j) => isActiveJob(j.state)) ? 1000 : 4000),
    retry: false,
  });
}
export const activeJobOf = (jobs?: Job[]) =>
  jobs?.find((j) => j.state === "running") ?? jobs?.find((j) => isActiveJob(j.state));

export function useJobActions() {
  const qc = useQueryClient();
  const toast = useToast();
  return useMutation({
    mutationFn: ({ id, a }: { id: number; a: "pause" | "resume" | "cancel" }) => api.jobAction(id, a),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs"] }),
    onError: (e) => toast("err", errMsg(e)),
  });
}

export function JobControls({ job, small }: { job: Job; small?: boolean }) {
  const m = useJobActions();
  if (!isActiveJob(job.state)) return null;
  const cls = `btn ${small ? "sm" : ""}`;
  return (
    <span className="row" style={{ gap: 3 }}>
      {job.state === "paused"
        ? <button className={cls} title="Resume" onClick={() => m.mutate({ id: job.id, a: "resume" })}><Play size={12} />{!small && "Resume"}</button>
        : <button className={cls} title="Pause" disabled={job.state !== "running"} onClick={() => m.mutate({ id: job.id, a: "pause" })}><Pause size={12} />{!small && "Pause"}</button>}
      <button className={`${cls} danger`} title="Cancel" disabled={job.state === "cancelling"} onClick={() => m.mutate({ id: job.id, a: "cancel" })}><Square size={12} />{!small && "Cancel"}</button>
    </span>
  );
}

export function JobProgress({ job }: { job: Job }) {
  const pct = job.progress_total ? Math.round((job.progress_done / job.progress_total) * 100) : null;
  return (
    <div className="col">
      <div className="row">
        <b>#{job.id} {job.kind}</b>
        <Badge kind={JOB_STATE_KIND[job.state]}>{job.state}</Badge>
        {job.stage && <span className="muted">{job.stage}</span>}
        <span className="grow" />
        <JobControls job={job} />
      </div>
      <Bar done={job.progress_done} total={job.progress_total} indet={job.state === "running" && !job.progress_total} />
      <div className="row muted" style={{ flexWrap: "wrap", gap: 14 }}>
        <span>{fmtNum(job.progress_done)}{job.progress_total ? ` / ${fmtNum(job.progress_total)}` : ""}{pct != null ? ` (${pct}%)` : ""}</span>
        <span>{job.rate != null ? `${job.rate.toFixed(1)}/s` : "- /s"}</span>
        <span>ETA {fmtDur(job.eta_seconds)}</span>
        <span>{fmtBytes(job.bytes_done)} read</span>
        <span className={job.error_count ? "err" : ""}>{job.error_count} errors</span>
      </div>
      {job.message && <div className="muted">{job.message}</div>}
    </div>
  );
}


