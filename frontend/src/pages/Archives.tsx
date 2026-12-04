import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ApiError, api } from "../api/client";
import type { ManagedArchive } from "../api/types";
import { Badge, ConfirmDialog, NotReady, PageHead, errMsg, fmtDate, fmtNum, isActiveJob, useToast } from "../components/common";
import { JobProgress } from "../components/jobs";
import { ArchiveSettings, CreateArchive } from "../components/ArchiveForms";
import AdoptWizard from "../components/ArchiveAdopt";
import PlanView from "../components/ArchivePlan";
import ArchiveHistoryView from "../components/ArchiveHistory";

type BadgeKind = "ok" | "warn" | "err" | "info" | "accent" | undefined;
export function archiveBadge(a: ManagedArchive): { label: string; kind: BadgeKind } {
  if (a.online === false || a.status === "offline") return { label: "Offline", kind: "err" };
  if (a.status === "processing") return { label: "Processing", kind: "info" };
  if (a.status === "conflicts" || (a.counts?.conflicts ?? 0) > 0) return { label: "Conflicts", kind: "err" };
  if (a.status === "awaiting_review") return { label: "Awaiting review", kind: "accent" };
  if (a.status === "out_of_sync" || a.dirty) return { label: "Out of sync", kind: "warn" };
  return { label: "Up to date", kind: "ok" };
}

type View = { k: "list" } | { k: "adopt" } | { k: "plan"; id: number; planId: number } | { k: "history"; id: number };

function Card({ a, onPlan, onHistory }: { a: ManagedArchive; onPlan: (planId: number) => void; onHistory: () => void }) {
  const toast = useToast();
  const qc = useQueryClient();
  const [jobId, setJobId] = useState<number | null>(null);
  const [kind, setKind] = useState<"plan" | "verify">("plan");
  const [settings, setSettings] = useState(false);
  const [unreg, setUnreg] = useState(false);
  const job = useQuery({
    queryKey: ["archive-job", jobId], queryFn: () => api.job(jobId!), enabled: jobId != null, retry: false,
    refetchInterval: (q) => (q.state.data && !isActiveJob(q.state.data.state) ? false : 1000),
  });
  const [handled, setHandled] = useState<number | null>(null);
  const j = job.data;
  if (j && !isActiveJob(j.state) && handled !== j.id) {
    setHandled(j.id);
    qc.invalidateQueries({ queryKey: ["archives"] });
    if (j.state !== "completed") toast("err", `Job ${j.state}${j.message ? `: ${j.message}` : ""}`);
    else {
      if (kind === "verify") toast("ok", "Verification finished.");
      api.archive(a.id).then((fresh) => {
        if (fresh.latest_plan_id != null) onPlan(fresh.latest_plan_id);
        else toast("info", "Nothing to change - the archive is up to date.");
      }).catch((e) => toast("err", errMsg(e)));
    }
  }
  const start = useMutation({
    mutationFn: (k: "plan" | "verify") => (k === "plan" ? api.archivePlan(a.id) : api.archiveVerifyEntries(a.id)),
    onSuccess: (jb, k) => { setKind(k); setJobId(jb.id); },
    onError: (e) => {
      if (e instanceof ApiError && e.status === 409) toast("err", `${errMsg(e)} An interrupted operation needs attention before planning. Nothing was changed.`);
      else toast("err", e instanceof ApiError && e.missing ? "Not available yet on this backend." : errMsg(e));
    },
  });
  const unregister = useMutation({
    mutationFn: () => api.deleteArchive(a.id),
    onSuccess: () => { setUnreg(false); qc.invalidateQueries({ queryKey: ["archives"] }); toast("ok", "Archive unregistered. Its files were not deleted."); },
    onError: (e) => { setUnreg(false); toast("err", errMsg(e)); },
  });
  const b = archiveBadge(a);
  const c = a.counts ?? {};
  const busy = start.isPending || (j != null && isActiveJob(j.state));
  return (
    <div className="panel" data-testid="archive-card">
      <div className="ph"><h3>{a.name}</h3><Badge kind={b.kind}>{b.label}</Badge><div className="grow" /><span className="muted">last sync {fmtDate(a.last_sync_at)} - last verified {fmtDate(a.last_verified_at)}</span></div>
      <div className="pb col">
        <div className="mono muted" style={{ wordBreak: "break-all" }}>{a.root}</div>
        <div className="tiles">
          <div className="tile"><div className="l">Entries</div><div className="v">{fmtNum(c.entries ?? 0)}</div></div>
          <div className="tile"><div className="l">Missing</div><div className={`v ${c.missing ? "warn" : ""}`}>{fmtNum(c.missing ?? 0)}</div></div>
          <div className="tile"><div className="l">Quarantined</div><div className="v">{fmtNum(c.quarantined ?? 0)}</div></div>
          <div className="tile"><div className="l">Conflicts</div><div className={`v ${c.conflicts ? "err" : ""}`}>{fmtNum(c.conflicts ?? 0)}</div></div>
          <div className="tile"><div className="l">Untracked</div><div className="v">{fmtNum(c.untracked ?? 0)}</div><div className="s">never touched</div></div>
        </div>
        {j && isActiveJob(j.state) && <JobProgress job={j} />}
        <div className="row" style={{ flexWrap: "wrap" }}>
          <button className="btn primary" disabled={busy || a.online === false} onClick={() => start.mutate("plan")}>Check for changes</button>
          <button className="btn" title="Re-hash every file in the archive and show the resulting preview" disabled={busy || a.online === false} onClick={() => start.mutate("verify")}>Verify</button>
          <button className="btn" onClick={onHistory}>History</button>
          <button className="btn" onClick={() => setSettings(true)}>Settings</button>
          <div className="grow" />
          <button className="btn danger" onClick={() => setUnreg(true)}>Unregister</button>
        </div>
      </div>
      {settings && <ArchiveSettings a={a} onClose={() => setSettings(false)} />}
      {unreg && (
        <ConfirmDialog title={`Unregister ${a.name}`} confirmLabel="Unregister" danger onConfirm={() => unregister.mutate()} onClose={() => setUnreg(false)}>
          <p>ImageVault will stop managing this archive. <b>No files are deleted, moved or changed</b> in <span className="mono">{a.root}</span>, including the quarantine folder.</p>
        </ConfirmDialog>)}
    </div>
  );
}

export default function Archives() {
  const [params, setParams] = useSearchParams();
  const [view, setView] = useState<View>({ k: "list" });
  const [create, setCreate] = useState(false);
  const q = useQuery({ queryKey: ["archives"], queryFn: api.archives, retry: false, refetchInterval: 8000 });
  const missing = q.error instanceof ApiError && q.error.missing;
  const list = q.data ?? [];
  const byId = (id: number) => list.find((x) => x.id === id);
  const requested = byId(Number(params.get("planFor")));
  const closePlan = () => {
    if (params.has("planFor")) setParams({}, { replace: true });
    setView({ k: "list" });
  };
  if (requested?.latest_plan_id != null) {
    return <><PageHead title="Archives" /><PlanView key={requested.latest_plan_id} archive={requested} planId={requested.latest_plan_id} onClose={closePlan} /></>;
  }

  if (view.k === "adopt") return <><PageHead title="Archives" /><AdoptWizard onClose={() => setView({ k: "list" })} onDone={() => setView({ k: "list" })} /></>;
  if (view.k === "plan") {
    const a = byId(view.id);
    if (a) return <><PageHead title="Archives" /><PlanView archive={a} planId={view.planId} onClose={() => setView({ k: "list" })} /></>;
  }
  if (view.k === "history") {
    const a = byId(view.id);
    if (a) return <><PageHead title="Archives" /><ArchiveHistoryView archive={a} onClose={() => setView({ k: "list" })} /></>;
  }
  return (
    <>
      <PageHead title="Archives">
        <button className="btn" onClick={() => setView({ k: "adopt" })}>Adopt existing archive...</button>
        <button className="btn primary" onClick={() => setCreate(true)}>Create archive...</button>
      </PageHead>
      <div className="notice">A managed archive is a destination folder ImageVault keeps in sync with your library. It only ever changes files it copied itself, and only after you approve a preview. Sources are never modified.</div>
      {missing && <div className="notice warn">Managed archives are not available yet on this backend.</div>}
      {q.isError && !missing && <NotReady error={q.error} />}
      {q.isLoading && <div className="muted">Loading...</div>}
      {q.data && list.length === 0 && <div className="faint">No managed archives yet. Create one, or adopt a folder from an earlier export.</div>}
      <div className="col">
        {list.map((a) => <Card key={a.id} a={a} onPlan={(planId) => setView({ k: "plan", id: a.id, planId })} onHistory={() => setView({ k: "history", id: a.id })} />)}
      </div>
      {create && <CreateArchive onClose={() => setCreate(false)} onDone={() => setCreate(false)} />}
    </>
  );
}
