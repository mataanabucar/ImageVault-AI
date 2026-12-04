import { useEffect, useRef, useState } from "react";
import type { ReactElement } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useParams } from "react-router-dom";
import { Check } from "lucide-react";
import { api } from "../api/client";
import { STEP_LABELS, projectsApi } from "../api/projects";
import type { Project, ProjectCriteria, ProjectPreset, ProjectPatch, ProjectProcessing, ProjectStatus, ProjectStepId } from "../api/projects";
import type { ManagedArchive } from "../api/types";
import { Badge, FolderPicker, NotReady, PageHead, errMsg, fmtNum, isActiveJob, useToast } from "../components/common";
import { JobProgress } from "../components/jobs";
import { FORMATS } from "../components/FilterPanel";
import { DEFAULT_ORG, LayoutNaming } from "../components/ArchiveForms";
import { DEFAULT_NAMING } from "../components/NamingPanel";
import PlanView from "../components/ArchivePlan";
import { archiveBadge } from "./Archives";
import { reviewLink, reviewTotal, useReviewSummary } from "../components/useReviewSummary";
import { PresetChoice } from "./Projects";

type Save = (patch: ProjectPatch) => void;
interface Ctx { p: Project; status?: ProjectStatus; save: Save; go: (step: ProjectStepId) => void; next: () => void; saving: boolean; refresh: () => void }

const TOGGLES: [keyof ProjectProcessing, string, string][] = [
  ["dedup", "Find duplicates", "Compare exact and visually similar copies across the library"], ["classify", "Classify categories", "Sort images into categories"],
  ["faces", "Detect faces", "Group people"], ["ocr", "Read text (OCR)", "Make text searchable"], ["captions", "Captions", "Short AI descriptions"],
];
const ARCH_STATES = ["preview", "archive", "verify"];

function Footer({ ctx, canNext = true, hint, label = "Continue" }: { ctx: Ctx; canNext?: boolean; hint?: string; label?: string }) {
  return (
    <div className="row" style={{ marginTop: 6 }}>
      {hint && <span className="faint">{hint}</span>}<div className="grow" />
      <button className="btn primary" disabled={!canNext || ctx.saving} onClick={ctx.next}>{label}</button>
    </div>
  );
}

function JobWatch({ id, onFinish }: { id: number; onFinish?: (state: string) => void }) {
  const q = useQuery({ queryKey: ["wiz-job", id], queryFn: () => api.job(id), retry: false, refetchInterval: (x) => (x.state.data && !isActiveJob(x.state.data.state) ? false : 1000) });
  const state = q.data?.state;
  const fired = useRef(false);
  useEffect(() => { if (state && !isActiveJob(state) && !fired.current) { fired.current = true; onFinish?.(state); } }, [state, onFinish]);
  if (q.isError) return <NotReady error={q.error} />;
  if (!q.data) return <div className="muted">Loading job...</div>;
  return (
    <div className="col" style={{ gap: 3 }}>
      <div className="row"><b>#{q.data.id} {q.data.kind}</b><Badge kind={state === "completed" ? "ok" : state === "failed" ? "err" : "info"}>{state}</Badge></div>
      <JobProgress job={q.data} />
    </div>
  );
}

function SourcesStep({ ctx }: { ctx: Ctx }) {
  const qc = useQueryClient();
  const toast = useToast();
  const sources = useQuery({ queryKey: ["sources"], queryFn: api.sources, retry: false });
  const [pick, setPick] = useState(false);
  const sel = ctx.p.state.source_ids ?? [];
  const toggle = (id: number) => ctx.save({ state: { source_ids: sel.includes(id) ? sel.filter((x) => x !== id) : [...sel, id] } });
  const add = async (path: string) => {
    setPick(false);
    try { const s = await api.addSource({ path }); qc.invalidateQueries({ queryKey: ["sources"] }); ctx.save({ state: { source_ids: [...sel, s.id] } }); } catch (e) { toast("err", errMsg(e)); }
  };
  return (
    <div className="col">
      <div className="muted">Choose the folders to organize. They are only read, never changed.</div>
      {sources.isError && <NotReady error={sources.error} />}
      {sources.data?.length === 0 && <div className="faint">No folders yet. Add your first one.</div>}
      <table className="t"><tbody>{(sources.data ?? []).map((s) => (
        <tr key={s.id}>
          <td style={{ width: 24 }}><input type="checkbox" aria-label={`Include ${s.path}`} checked={sel.includes(s.id)} disabled={ctx.saving} onChange={() => toggle(s.id)} /></td>
          <td className="pathcell">{s.label || s.path}{s.label && <div className="faint mono">{s.path}</div>}</td>
          <td className="muted">{fmtNum(s.file_count)} files</td><td>{s.online ? <Badge kind="ok">online</Badge> : <Badge kind="err">offline</Badge>}</td></tr>))}</tbody></table>
      <div className="row"><button className="btn" disabled={ctx.saving} onClick={() => setPick(true)}>Add folder...</button><span className="faint">Drives and exclusions are managed on the <Link to="/sources">Sources</Link> page.</span></div>
      {pick && <FolderPicker title="Add source folder" onClose={() => setPick(false)} onPick={add} />}
      <Footer ctx={ctx} canNext={sel.length > 0} hint={sel.length ? `${sel.length} selected` : "Select at least one folder"} />
    </div>
  );
}

function CriteriaStep({ ctx }: { ctx: Ctx }) {
  const c: ProjectCriteria = ctx.p.state.criteria ?? {};
  const formats = c.formats ?? [];
  const [pick, setPick] = useState<"include_folders" | "exclude_folders" | null>(null);
  const [width, setWidth] = useState(c.min_width?.toString() ?? "");
  const [height, setHeight] = useState(c.min_height?.toString() ?? "");
  const validDimension = (s: string) => s === "" || (Number.isInteger(Number(s)) && Number(s) >= 1 && Number(s) <= 100000);
  const set = (patch: Partial<ProjectCriteria>) => ctx.save({ state: { criteria: { ...c, ...patch } } });
  const folderTypes = [["include_folders", "Include"], ["exclude_folders", "Exclude"]] as const;
  const valid = validDimension(width) && validDimension(height);
  const next = () => ctx.save({ step: "processing", state: { criteria: { ...c, min_width: width ? Number(width) : null, min_height: height ? Number(height) : null } } });
  return (
    <div className="col">
      <div className="muted">Leave formats empty to include every supported image.</div>
      <div className="chips" role="group" aria-label="Formats">
        {FORMATS.map((label) => {
          const f = label.toLowerCase();
          return <button key={f} className={`btn sm ${formats.includes(f) ? "active" : ""}`} aria-pressed={formats.includes(f)} disabled={ctx.saving} onClick={() => set({ formats: formats.includes(f) ? formats.filter((x) => x !== f) : [...formats, f] })}>{label}</button>;
        })}
      </div>
      <div className="row">
        <label className="field">Minimum width (px)<input type="number" min={1} max={100000} value={width} onChange={(e) => setWidth(e.target.value)} placeholder="Any" /></label>
        <label className="field">Minimum height (px)<input type="number" min={1} max={100000} value={height} onChange={(e) => setHeight(e.target.value)} placeholder="Any" /></label>
      </div>
      {folderTypes.map(([k, label]) => (
        <div key={k}>
          {(c[k] ?? []).map((f) => <div key={f} className="row"><span className="mono pathcell">{f}</span><button className="btn sm ghost" aria-label={`Remove ${f}`} disabled={ctx.saving} onClick={() => set({ [k]: c[k]?.filter((x) => x !== f) })}>Remove</button></div>)}
          <button className="btn sm" disabled={ctx.saving} onClick={() => setPick(k)}>{label} a folder...</button>
        </div>
      ))}
      <Link to="/exclusions">Manage library exclusions</Link>
      {pick && <FolderPicker title={pick === "include_folders" ? "Include folder" : "Exclude folder"} onClose={() => setPick(null)} onPick={(x) => { const folders = c[pick] ?? []; if (!folders.includes(x)) set({ [pick]: [...folders, x] }); setPick(null); }} />}
      <Footer ctx={{ ...ctx, next }} canNext={valid} hint={valid ? undefined : "Enter whole dimensions from 1 to 100,000 pixels"} />
    </div>
  );
}

function ProcessingStep({ ctx }: { ctx: Ctx }) {
  const presets = useQuery({ queryKey: ["project-presets"], queryFn: projectsApi.presets, retry: false });
  const pr: ProjectProcessing = ctx.p.state.processing ?? {};
  const set = (n: Partial<ProjectProcessing>) => ctx.save({ state: { processing: { ...pr, ...n } } });
  const apply = (id: string) => {
    const p: ProjectPreset | undefined = presets.data?.find((x) => x.id === id);
    if (p) ctx.save({ state: { preset: id, criteria: p.criteria, processing: p.processing } });
  };
  return (
    <div className="col">
      <fieldset className="col" disabled={ctx.saving} style={{ border: 0, padding: 0, margin: 0 }}>
      {presets.data && presets.data.length > 0 && <>
        <div className="muted">Start from a preset (replaces criteria and toggles below):</div>
        <PresetChoice presets={presets.data} value={ctx.p.state.preset ?? ""} onChange={apply} /></>}
      <label className="field" style={{ maxWidth: 260 }}>Speed vs. quality
        <select value={pr.mode ?? "balanced"} onChange={(e) => set({ mode: e.target.value as ProjectProcessing["mode"] })}>
          <option value="fast">Fast</option><option value="balanced">Balanced</option><option value="advanced">Advanced (slowest, best)</option></select></label>
      <div className="col" style={{ gap: 3 }}>
        {TOGGLES.map(([k, l, d]) => (
          <label key={k} className="row"><input type="checkbox" checked={!!(pr[k] ?? (k === "dedup" || k === "classify"))} onChange={(e) => set({ [k]: e.target.checked })} /><b>{l}</b><span className="faint">{d}</span></label>))}
      </div>
      </fieldset>
      <Footer ctx={ctx} />
    </div>
  );
}

function RunStep({ ctx }: { ctx: Ctx }) {
  const toast = useToast();
  const qc = useQueryClient();
  const ids = ctx.p.state.run?.job_ids ?? [];
  const run = useMutation({
    mutationFn: () => projectsApi.run(ctx.p.id),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ["project", ctx.p.id] }); qc.invalidateQueries({ queryKey: ["project-status", ctx.p.id] }); qc.invalidateQueries({ queryKey: ["jobs"] }); toast("info", "Processing started"); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const jobs = useQuery({ queryKey: ["wiz-jobs", ids.join(",")], queryFn: () => Promise.all(ids.map((i) => api.job(i))), enabled: ids.length > 0, retry: false, refetchInterval: 2000 });
  const running = (jobs.data ?? []).some((j) => isActiveJob(j.state));
  const finished = ctx.status?.steps.find((s) => s.id === "run")?.state === "done";
  return (
    <div className="col">
      <div className="muted">Scans your folders, then runs the analysis you selected. Sources stay read-only.</div>
      <div className="row"><button className="btn primary" disabled={run.isPending || running || !(ctx.p.state.source_ids?.length)} onClick={() => run.mutate()}>{ids.length ? "Run again" : "Start processing"}</button>
        {running && <span className="muted">Running... you can leave this page; progress is saved.</span>}</div>
      {ids.map((i) => <JobWatch key={i} id={i} />)}
      <Footer ctx={ctx} canNext={finished} hint={finished ? "Processing finished" : "Next unlocks when processing finishes"} />
    </div>
  );
}

function ReviewStep({ ctx }: { ctx: Ctx }) {
  const q = useReviewSummary(ctx.p.state.source_ids);
  const kinds = (q.data ?? []).filter((k) => k.count > 0);
  return (
    <div className="col">
      <div className="muted">Decisions for this project's folders. Review is optional now; you can return to it anytime.</div>
      {q.isError ? <NotReady error={q.error} /> : !q.data ? <div className="muted">Loading...</div> : kinds.length === 0 ? <div className="muted">Nothing needs review.</div> : (
        <div className="tiles">{kinds.map((k) => <Link key={k.kind} className="tile card-link" to={reviewLink(k.kind, ctx.p.id)}><div className="l">{k.label}</div><div className="v">{fmtNum(k.count)}</div><div className="s">Review</div></Link>)}</div>)}
      <div className="row"><Link className="btn" to={`/review?project=${ctx.p.id}`}>Open review center ({fmtNum(reviewTotal(q.data))})</Link></div>
      <Footer ctx={ctx} label={kinds.length ? "Continue without finishing review" : "Continue"} />
    </div>
  );
}

function OrganizeStep({ ctx }: { ctx: Ctx }) {
  const org = ctx.p.state.organize?.organization ?? { ...DEFAULT_ORG, layout: "organized" };
  const naming = ctx.p.state.organize?.naming ?? DEFAULT_NAMING;
  return (
    <div className="col">
      <div className="muted">How should the archive be laid out and named? You can preview before anything is copied.</div>
      <LayoutNaming org={org} onOrg={(organization) => ctx.save({ state: { organize: { organization, naming } } })} naming={naming} onNaming={(naming) => ctx.save({ state: { organize: { organization: org, naming } } })} archiveId={ctx.p.archive_id ?? undefined} />
      <Footer ctx={ctx} />
    </div>
  );
}

function usePickArchive(ctx: Ctx) {
  return useQuery({ queryKey: ["archives"], queryFn: api.archives, retry: false, refetchInterval: 6000, select: (l: ManagedArchive[]) => ({ list: l, cur: l.find((a) => a.id === ctx.p.archive_id) }) });
}

function PreviewStep({ ctx }: { ctx: Ctx }) {
  const toast = useToast();
  const qc = useQueryClient();
  const archives = usePickArchive(ctx);
  const [name, setName] = useState(`${ctx.p.name} archive`);
  const [root, setRoot] = useState("");
  const [pick, setPick] = useState(false);
  const [planJob, setPlanJob] = useState<number | null>(null);
  const cur = archives.data?.cur;
  const create = useMutation({
    mutationFn: () => api.createArchive({
      name: name.trim(), root: root.trim(), scope: ctx.p.archive_scope,
      organization: ctx.p.state.organize?.organization ?? { ...DEFAULT_ORG, layout: "organized" },
      naming: ctx.p.state.organize?.naming ?? DEFAULT_NAMING,
    }),
    onSuccess: (a) => { qc.invalidateQueries({ queryKey: ["archives"] }); ctx.save({ archive_id: a.id }); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const plan = useMutation({
    mutationFn: (id: number) => api.archivePlan(id),
    onSuccess: (j) => setPlanJob(j.id), onError: (e) => toast("err", errMsg(e)),
  });
  return (
    <div className="col">
      <div className="muted">Create an archive with this project?s settings, or use an existing archive with its saved layout, naming and scope.</div>
      <label className="field" style={{ maxWidth: 360 }}>Managed archive
        <select value={ctx.p.archive_id ?? ""} onChange={(e) => ctx.save({ archive_id: e.target.value ? Number(e.target.value) : null })}>
          <option value="">Create a new archive...</option>
          {(archives.data?.list ?? []).map((a) => <option key={a.id} value={a.id}>{a.name} ({archiveBadge(a).label})</option>)}</select></label>
      {!cur && (
        <div className="col">
          <label className="field" style={{ maxWidth: 360 }}>Name<input value={name} onChange={(e) => setName(e.target.value)} /></label>
          <div className="row"><input className="grow" placeholder="Destination folder, e.g. G:\Archive" value={root} onChange={(e) => setRoot(e.target.value)} /><button className="btn" onClick={() => setPick(true)}>Browse...</button></div>
          <div><button className="btn primary" disabled={!name.trim() || !root.trim() || create.isPending} onClick={() => create.mutate()}>Create archive</button></div>
          {pick && <FolderPicker title="Choose archive folder" onClose={() => setPick(false)} onPick={(x) => { setRoot(x); setPick(false); }} />}
        </div>)}
      {cur && (
        <div className="col">
          <div className="row"><b>{cur.name}</b><Badge kind={archiveBadge(cur).kind}>{archiveBadge(cur).label}</Badge><span className="mono muted">{cur.root}</span></div>
          <div className="row"><button className="btn primary" disabled={plan.isPending || planJob != null || cur.online === false} onClick={() => plan.mutate(cur.id)}>Check for changes</button>
            {cur.latest_plan_id != null && planJob == null && <span className="muted">A plan already exists ({cur.latest_plan_state ?? "ready"}).</span>}</div>
          {planJob != null && <JobWatch id={planJob} onFinish={(state) => { qc.invalidateQueries({ queryKey: ["archives"] }); ctx.refresh(); setPlanJob(null); if (state !== "completed") toast("err", `Archive preview ${state}. See Processing activity for details.`); }} />}
        </div>)}
      <Footer ctx={ctx} canNext={!!cur?.latest_plan_id && planJob == null && !cur.dirty && cur.online} label="Review plan" hint={cur?.latest_plan_id ? undefined : "Check for changes to create a plan"} />
    </div>
  );
}

function ArchiveStep({ ctx }: { ctx: Ctx }) {
  const archives = usePickArchive(ctx);
  const cur = archives.data?.cur;
  if (archives.isError) return <NotReady error={archives.error} />;
  if (!cur || cur.latest_plan_id == null) return <div className="col"><div className="muted">No plan yet. Go back to Preview to create one.</div><button className="btn" onClick={() => ctx.go("preview")}>Back to preview</button></div>;
  return (
    <div className="col">
      <div className="muted">Review the plan, untick anything you do not want, then apply. Only the selected files are copied.</div>
      <PlanView archive={cur} planId={cur.latest_plan_id} onClose={() => ctx.go("preview")} />
      <Footer ctx={ctx} canNext={ctx.status?.steps.find((s) => s.id === "archive")?.state === "done"} label="Continue to verify" hint="After applying, continue to verify the copies." />
    </div>
  );
}

function VerifyStep({ ctx }: { ctx: Ctx }) {
  const toast = useToast();
  const archives = usePickArchive(ctx);
  const [job, setJob] = useState<number | null>(null);
  const [ok, setOk] = useState<string | null>(null);
  const cur = archives.data?.cur;
  const verify = useMutation({ mutationFn: (id: number) => api.archiveVerifyEntries(id), onSuccess: (j) => { setJob(j.id); setOk(null); }, onError: (e) => toast("err", errMsg(e)) });
  return (
    <div className="col">
      <div className="muted">Re-reads every archived file and compares hashes. This never changes the archive.</div>
      {!cur ? <div className="muted">No archive selected.</div> : <div className="row"><button className="btn primary" disabled={verify.isPending || (job != null && ok == null)} onClick={() => verify.mutate(cur.id)}>Verify archive</button>
        <Link to="/verify" className="btn">Open verification page</Link></div>}
      {job != null && <JobWatch id={job} onFinish={(state) => { setOk(state); ctx.refresh(); }} />}
      <Footer ctx={ctx} canNext={ctx.status?.steps.find((s) => s.id === "verify")?.state === "done"} label="Finish project" hint={ok && ok !== "completed" ? `Verification ${ok}` : undefined} />
    </div>
  );
}

const PANELS: Record<string, (p: { ctx: Ctx }) => ReactElement> = {
  sources: SourcesStep, criteria: CriteriaStep, processing: ProcessingStep, run: RunStep, review: ReviewStep,
  organize: OrganizeStep, preview: PreviewStep, archive: ArchiveStep, verify: VerifyStep,
};

export default function ProjectWizard() {
  const id = Number(useParams().id);
  const toast = useToast();
  const qc = useQueryClient();
  const proj = useQuery({ queryKey: ["project", id], queryFn: () => projectsApi.get(id), retry: false });
  const status = useQuery({ queryKey: ["project-status", id], queryFn: () => projectsApi.status(id), retry: false, refetchInterval: 3000 });
  const [view, setView] = useState<ProjectStepId | null>(null);
  const p = proj.data;
  const refresh = () => { qc.invalidateQueries({ queryKey: ["project-status", id] }); };
  const patch = useMutation({
    mutationFn: (b: ProjectPatch) => projectsApi.patch(id, b),
    scope: { id: `project-${id}` },
    onSuccess: (r, b) => {
      qc.setQueryData(["project", id], r);
      refresh();
      qc.invalidateQueries({ queryKey: ["projects"] });
      if (b.step) setView(null);
    },
    onError: (e) => toast("err", errMsg(e)),
  });
  if (proj.isError) return <div className="page"><PageHead title="Project" /><NotReady error={proj.error} /><Link to="/projects">Back to projects</Link></div>;
  if (!p) return <div className="page"><PageHead title="Project" /><div className="muted">Loading...</div></div>;

  const cur = view ?? p.step;
  const order = STEP_LABELS.map((s) => s[0]);
  const idx = order.indexOf(cur);
  const ctx: Ctx = {
    p, status: status.data, save: patch.mutate, go: setView, saving: patch.isPending, refresh,
    next: () => {
      const next = order[idx + 1];
      if (next === "done") patch.mutate({ step: "done", status: "completed" });
      else if (next) patch.mutate({ step: next });
    },
  };
  const Panel = PANELS[cur];
  return (
    <div className="page">
      <PageHead title={p.name}><Link className="btn sm" to="/projects">All projects</Link></PageHead>
      <nav className="stepper" aria-label="Project steps">
        {STEP_LABELS.map(([sid, label], i) => {
          const st = status.data?.steps.find((s) => s.id === sid)?.state ?? (order.indexOf(p.step) > i ? "done" : p.step === sid ? "active" : "todo");
          return (
            <button key={sid} className={`${st} ${cur === sid ? "viewing" : ""}`} aria-current={cur === sid ? "step" : undefined} title={status.data?.steps.find((s) => s.id === sid)?.summary ?? undefined} disabled={i > order.indexOf(p.step) || patch.isPending} onClick={() => setView(sid)}>
              <span className="n">{st === "done" ? <Check size={10} /> : i + 1}</span>{label}
            </button>);
        })}
      </nav>
      <div className="panel">
        <div className="ph"><h3>{idx + 1}. {STEP_LABELS[idx]?.[1]}</h3>{status.data?.steps.find((s) => s.id === cur)?.summary && <span className="muted">{status.data.steps.find((s) => s.id === cur)?.summary}</span>}
          <div className="grow" />{ARCH_STATES.includes(cur) ? <Link className="btn sm" to="/archives">Open Managed archives</Link> : null}</div>
        <div className="pb">{Panel ? <Panel ctx={ctx} /> : <div className="col"><b>Archive verified and project complete.</b><Link to="/projects">Back to projects</Link></div>}</div>
      </div>
      <div className="row">
        <button className="btn" disabled={idx <= 0} onClick={() => setView(order[idx - 1])}>Back</button>
        <span className="faint">Progress is saved automatically. Experts can use any tool directly from the sidebar.</span>
      </div>
    </div>
  );
}
