import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ApiError, api } from "../api/client";
import type { ArchiveOp, ArchiveOpKind, ArchivePlan, ManagedArchive } from "../api/types";
import { Badge, ConfirmDialog, Q, errMsg, fmtBytes, fmtNum, isActiveJob, useToast } from "./common";
import { JobProgress } from "./jobs";

const KINDS: ArchiveOpKind[] = ["copy", "move", "rename", "replace", "quarantine", "restore", "conflict"];
const KIND_BADGE: Record<string, "ok" | "warn" | "err" | "info" | "accent" | undefined> = {
  copy: "ok", move: "info", rename: "info", replace: "accent", quarantine: "warn", restore: "ok", conflict: "err",
};
const PAGE = 200;

/** Every op of a plan (paged under the hood) - used for accurate selected counts and bulk actions. */
async function fetchAllOps(id: number, planId: number): Promise<ArchiveOp[]> {
  const out: ArchiveOp[] = [];
  for (let off = 0; off < 100000; off += 500) {
    const r = await api.archivePlanGet(id, planId, undefined, off, 500);
    out.push(...r.ops);
    if (r.ops.length < 500) break;
  }
  return out;
}

export default function PlanView({ archive, planId, onClose }: { archive: ManagedArchive; planId: number; onClose: () => void }) {
  const toast = useToast();
  const qc = useQueryClient();
  const [op, setOp] = useState("");
  const [off, setOff] = useState(0);
  const [confirm, setConfirm] = useState(false);
  const [execJob, setExecJob] = useState<number | null>(null);
  const [latestToken, setLatestToken] = useState<string | null>(null);
  const inval = () => { qc.invalidateQueries({ queryKey: ["archive-plan", archive.id, planId] }); qc.invalidateQueries({ queryKey: ["archive-plan-all", archive.id, planId] }); };

  const page = useQuery({ queryKey: ["archive-plan", archive.id, planId, op, off], queryFn: () => api.archivePlanGet(archive.id, planId, op || undefined, off, PAGE), retry: false, placeholderData: (p) => p });
  const all = useQuery({ queryKey: ["archive-plan-all", archive.id, planId], queryFn: () => fetchAllOps(archive.id, planId), retry: false });
  const job = useQuery({
    queryKey: ["archive-exec-job", execJob], queryFn: () => api.job(execJob!), enabled: execJob != null, retry: false,
    refetchInterval: (q) => (q.state.data && !isActiveJob(q.state.data.state) ? false : 1000),
  });
  const finished = job.data != null && !isActiveJob(job.data.state);

  const set = useMutation({
    mutationFn: (b: { op_ids: number[]; selected?: boolean; postponed?: boolean }) => b.op_ids.length ? api.archivePlanOps(archive.id, planId, b) : Promise.resolve(null),
    onSuccess: (r) => { if (r?.token) setLatestToken(r.token); inval(); },
    onError: (e) => {
      if (e instanceof ApiError && e.code === "plan_frozen") toast("err", "This plan is being applied; changes are locked");
      else toast("err", errMsg(e));
    },
  });
  const exec = useMutation({
    mutationFn: () => api.archiveExecute(archive.id, planId, latestToken ?? page.data?.token ?? ""),
    onSuccess: (j) => { setConfirm(false); setExecJob(j.id); toast("info", "Applying selected changes..."); },
    onError: (e) => {
      setConfirm(false);
      const msg: Record<string, string> = {
        plan_token: "Plan changed - reload", plan_superseded: "A newer plan exists",
        plan_stale: "Library changed since this preview - check again",
      };
      const code = e instanceof ApiError ? e.code : undefined;
      if (code && msg[code]) { toast("err", msg[code]); setLatestToken(null); inval(); }
      else toast("err", errMsg(e));
    },
  });

  const ops = all.data ?? [];
  const sel = ops.filter((o) => o.selected && o.op !== "conflict" && o.status !== "postponed");
  const selBy = (k: string) => sel.filter((o) => o.op === k).length;
  const sum = page.data?.summary;
  const selectable = (o: ArchiveOp) => o.op !== "conflict" && !["done", "failed", "skipped", "rolled_back"].includes(o.status);
  const bulk = (k: string, selected: boolean) => set.mutate({ op_ids: ops.filter((o) => o.op === k && selectable(o)).map((o) => o.id), selected });
  const hasToken = !!(latestToken ?? page.data?.token);

  if (page.isError && page.error instanceof ApiError && page.error.missing) {
    return <div className="panel"><div className="pb col"><div className="notice warn">Sync preview is not available yet on this backend.</div><div><button className="btn" onClick={onClose}>Back</button></div></div></div>;
  }

  return (
    <div className="panel" data-testid="sync-preview">
      <div className="ph"><h3>Sync preview - {archive.name}</h3><span className="muted">plan #{planId}</span><div className="grow" /><button className="btn sm" onClick={onClose}>Back to archives</button></div>
      <div className="pb col">
        {execJob != null && job.data && <JobProgress job={job.data} />}
        {finished && <ExecResults archiveId={archive.id} planId={planId} ok={job.data!.state === "completed"} />}
        {execJob == null && <Q q={page}>{() => (<>
          {page.data?.stale && <div className="notice warn" data-testid="plan-stale">Library changed since this preview - check again</div>}
          {page.data && page.data.state !== "previewed" && <div className="notice warn">This plan is {page.data.state}; it can no longer be applied. Check for changes to get a new preview.</div>}
          {page.data && page.data.state === "previewed" && !page.data.latest && <div className="notice warn">A newer preview exists. Check for changes again.</div>}
          <div className="notice">Sources are never modified. Nothing changes in the archive until you apply selected changes below.</div>
          <div className="tiles">
            {KINDS.map((k) => (
              <div key={k} className="tile" style={{ cursor: "pointer", borderColor: op === k ? "var(--accent)" : undefined }} onClick={() => { setOp(op === k ? "" : k); setOff(0); }}>
                <div className="l">{k}</div><div className={`v ${k === "conflict" && sum?.[k] ? "err" : ""}`}>{fmtNum(sum?.[k] ?? 0)}</div>
                <div className="s">{k === "conflict" ? "never applied" : `${selBy(k)} selected`}</div></div>))}
            <div className="tile"><div className="l">unchanged</div><div className="v">{fmtNum(sum?.unchanged ?? 0)}</div></div>
            <div className="tile"><div className="l">Missing</div><div className={`v ${sum?.missing ? "warn" : ""}`}>{fmtNum(sum?.missing ?? 0)}</div></div>
            <div className="tile"><div className="l">To copy</div><div className="v">{fmtBytes(sum?.bytes_to_copy ?? 0)}</div></div>
            <div className="tile"><div className="l">To quarantine</div><div className="v">{fmtBytes(sum?.bytes_to_quarantine ?? 0)}</div><div className="s">recoverable, not deleted</div></div>
          </div>
          <div className="row" style={{ flexWrap: "wrap" }}>
            <select value={op} onChange={(e) => { setOp(e.target.value); setOff(0); }} aria-label="Operation filter">
              <option value="">All operations</option>{KINDS.map((k) => <option key={k} value={k}>{k}</option>)}</select>
            {op && op !== "conflict" && <>
              <button className="btn sm" disabled={set.isPending} onClick={() => bulk(op, true)}>Select all {op}</button>
              <button className="btn sm" disabled={set.isPending} onClick={() => bulk(op, false)}>Deselect all {op}</button></>}
            {!op && <>
              <button className="btn sm" disabled={set.isPending} onClick={() => set.mutate({ op_ids: ops.filter(selectable).map((o) => o.id), selected: true })}>Select all</button>
              <button className="btn sm" disabled={set.isPending} onClick={() => set.mutate({ op_ids: ops.filter(selectable).map((o) => o.id), selected: false })}>Deselect all</button></>}
            <div className="grow" />
            <button className="btn sm" disabled={off === 0} onClick={() => setOff(Math.max(0, off - PAGE))}>Prev</button>
            <button className="btn sm" disabled={(page.data?.ops.length ?? 0) < PAGE} onClick={() => setOff(off + PAGE)}>Next</button>
          </div>
          <div style={{ maxHeight: 420, overflow: "auto" }}>
            <table className="t"><thead><tr><th></th><th>Op</th><th>Current path to proposed path</th><th>Reason</th><th className="num">Size</th><th></th></tr></thead>
              <tbody>
                {(page.data?.ops ?? []).length === 0 && <tr><td colSpan={6} className="faint">No changes in this view.</td></tr>}
                {(page.data?.ops ?? []).map((o) => (
                  <tr key={o.id} style={o.status === "postponed" ? { opacity: 0.55 } : undefined}>
                    <td><input type="checkbox" aria-label={`Select ${o.to_rel ?? o.from_rel}`} disabled={!selectable(o) || set.isPending}
                      checked={o.selected && o.op !== "conflict" && o.status !== "postponed"} onChange={(e) => set.mutate({ op_ids: [o.id], selected: e.target.checked })} /></td>
                    <td><Badge kind={KIND_BADGE[o.op]}>{o.op}</Badge>{o.status === "postponed" && <Badge>postponed</Badge>}</td>
                    <td className="pathcell">{o.from_rel ?? "-"}{o.to_rel && o.to_rel !== o.from_rel ? <> {"→"} {o.to_rel}</> : null}</td>
                    <td className="muted">{o.reason ?? ""}</td><td className="num">{fmtBytes(o.size)}</td>
                    <td>{o.op !== "conflict" && o.status !== "postponed" && selectable(o) && <button className="btn sm" onClick={() => set.mutate({ op_ids: [o.id], postponed: true })}>Postpone</button>}</td>
                  </tr>))}
              </tbody></table>
          </div>
          <div className="row">
            <button className="btn danger" disabled={sel.length === 0 || exec.isPending || !hasToken || !!page.data?.stale || !page.data?.latest || all.isFetching} onClick={() => setConfirm(true)}>Apply {fmtNum(sel.length)} selected changes...</button>
            {!hasToken && <span className="faint">This plan can no longer be applied.</span>}
          </div></>)}</Q>}
      </div>
      {confirm && (
        <ConfirmDialog title="Apply selected changes" confirmLabel={`Apply ${sel.length} changes`} danger onConfirm={() => exec.mutate()} onClose={() => setConfirm(false)}>
          <p>These changes will be made inside <b className="mono">{archive.root}</b>:</p>
          <ul>{KINDS.filter((k) => selBy(k) > 0).map((k) => <li key={k}><b>{fmtNum(selBy(k))}</b> {k}</li>)}</ul>
          <p>Your source files are never modified. Anything removed from the archive is moved to a recoverable quarantine folder (.imagevault-quarantine), never deleted, and can be restored from History. Every change is re-checked immediately before it happens; conflicts are never applied.</p>
        </ConfirmDialog>)}
    </div>
  );
}

function ExecResults({ archiveId, planId, ok }: { archiveId: number; planId: number; ok: boolean }) {
  const q = useQuery({ queryKey: ["archive-plan-all", archiveId, planId, "result"], queryFn: () => fetchAllOps(archiveId, planId), retry: false });
  const ops = q.data ?? [];
  const by = (s: string) => ops.filter((o) => o.status === s);
  const failed = by("failed");
  return (
    <div className="col" data-testid="sync-results">
      <div className={`notice ${ok && failed.length === 0 ? "" : "err"}`}>{ok ? (failed.length ? "Finished with some failed changes." : "Sync finished.") : "The sync job did not finish cleanly. Re-check the archive before trying again."}</div>
      <div className="tiles">
        {["done", "failed", "skipped", "postponed", "rolled_back"].map((s) => <div key={s} className="tile"><div className="l">{s.replace("_", " ")}</div><div className={`v ${s === "failed" && by(s).length ? "err" : ""}`}>{fmtNum(by(s).length)}</div></div>)}
      </div>
      {failed.length > 0 && (
        <table className="t"><thead><tr><th>Op</th><th>Path</th><th>Error</th></tr></thead>
          <tbody>{failed.map((o) => <tr key={o.id}><td><Badge kind="err">{o.op}</Badge></td><td className="pathcell">{o.to_rel ?? o.from_rel}</td><td className="err">{o.error ?? "failed"}</td></tr>)}</tbody></table>)}
    </div>
  );
}

export type { ArchivePlan };
