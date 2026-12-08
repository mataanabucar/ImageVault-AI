import { useEffect, useMemo, useState, type ReactNode } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { FlaskConical, Play, RotateCcw } from "lucide-react";
import { api } from "../api/client";
import { calibrationApi } from "../api/calibration";
import {
  activeModelId, learningApi, thumb,
  type GroupItem, type Involvement, type LearnModel, type LabelItem, type Run, type RunRequest, type ScopeKind, type Strategy,
} from "../api/learning";
import { Badge, Bar, Dialog, PageHead, Q, errMsg, fmtDur, fmtNum, useToast } from "../components/common";
import { JobControls } from "../components/jobs";
import { hybridApi } from "../api/hybrid";
import HybridTab from "./HybridTab";

type Kind = "ok" | "warn" | "err" | "info" | "accent";
const TABS = ["Analyze & Improve", "Start", "Live run", "Rounds & models", "Labels", "Needs a person", "Group calibration", "History"] as const;
type Tab = (typeof TABS)[number];
const METRICS_NOTE = "Development validation on human-verified learning labels; not a population accuracy estimate.";
const ACTIVE = ["running", "queued", "paused", "cancelling"];
const PROV: Record<string, { kind?: Kind; label: string }> = {
  multi_model: { kind: "info", label: "AI: teacher + classifier agree" },
  teacher_verified: { kind: "info", label: "AI: teacher (verified)" },
  ai_teacher: { kind: "err", label: "AI: teacher (rejected)" },
  unresolved: { kind: "warn", label: "Needs a person" },
  human_group: { kind: "ok", label: "Group-approved (person)" },
};
const provBadge = (p: string) => <Badge kind={PROV[p]?.kind ?? "warn"} title="AI labels are never human-verified unless a person confirmed them">{PROV[p]?.label ?? `AI: ${p}`}</Badge>;
const STATUS_KIND: Record<string, Kind> = { active: "ok", retained: "ok", candidate: "info", rejected: "err", retired: "warn", accepted: "ok", pending: "warn", unresolved: "warn", running: "info", completed: "ok", failed: "err", cancelled: "warn" };
const INV: Record<Involvement, string> = {
  minimal: "Minimal: only hard conflicts with human labels are queued for a person.",
  balanced: "Balanced: verified disagreements that touch risky destinations are queued.",
  careful: "Careful: every verified disagreement is queued for a person.",
};
const STRAT_DESC: Record<Strategy, string> = { fast: "Fewest teacher calls; quick look.", balanced: "Default trade-off.", deep: "More rounds, more verification." };
const SCOPES: [ScopeKind, string][] = [
  ["library", "Whole library"], ["needs_review", "Needs review"], ["conflicts", "Conflicts"],
  ["domains", "Domains"], ["sources", "Sources + folder"], ["new", "New or changed"],
];

const Thumb = ({ id, size = 64 }: { id: number; size?: number }) => (
  <img src={thumb(id)} alt={`#${id}`} title={`#${id}`} loading="lazy" style={{ width: size, height: size, objectFit: "cover", borderRadius: 4, background: "var(--bg3)" }} />
);
const Ids = ({ ids, size = 44, max = 12 }: { ids: number[]; size?: number; max?: number }) => (
  <div className="row" style={{ flexWrap: "wrap", gap: 3 }}>{ids.slice(0, max).map((i) => <Thumb key={i} id={i} size={size} />)}{ids.length > max && <span className="muted">+{ids.length - max}</span>}</div>
);
const J = (v: unknown) => (v == null ? "-" : typeof v === "string" ? v : typeof v === "number" ? String(v) : JSON.stringify(v));
const Panel = ({ title, children, right }: { title: ReactNode; children: ReactNode; right?: ReactNode }) => (
  <div className="panel"><div className="ph"><b>{title}</b><span className="grow" style={{ flex: 1 }} />{right}</div><div className="pb">{children}</div></div>
);
const Counts = ({ m }: { m?: Record<string, number> | null }) => (
  <span className="row" style={{ flexWrap: "wrap", gap: 4 }}>{m && Object.keys(m).length ? Object.entries(m).map(([k, v]) => <span key={k} className="row" style={{ gap: 3 }}>{provBadge(k)}<span>{fmtNum(v)}</span></span>) : <span className="muted">-</span>}</span>
);

export default function LearningCenter() {
  const [tab, setTab] = useState<Tab>("Analyze & Improve");
  const hybrid = useQuery({ queryKey: ["hybrid", "status"], queryFn: hybridApi.status, refetchInterval: 5000, retry: false });
  const hybridActive = hybrid.data?.active_run ?? null;
  const [runId, setRunId] = useState<number | null>(null);
  const status = useQuery({ queryKey: ["learning", "status"], queryFn: learningApi.status, refetchInterval: 5000, retry: false });
  const runs = status.data?.runs ?? [];
  const latest = runs[0];
  useEffect(() => { if (runId == null && latest) setRunId(latest.id); }, [latest, runId]);
  const runQ = useQuery({
    queryKey: ["learning", "run", runId], queryFn: () => learningApi.run(runId!), enabled: runId != null, retry: false,
    refetchInterval: (q) => (ACTIVE.includes((q.state.data as Run | undefined)?.job?.state ?? "") || (q.state.data as Run | undefined)?.status === "running" ? 2000 : 8000),
  });
  const run = runQ.data;
  const active = activeModelId(status.data?.active_model);
  return (
    <div className="col" style={{ gap: 10 }} data-testid="learning-center">
      <PageHead title="Autonomous Learning Center">
        <Badge kind="warn" title="Experimental feature">Experimental</Badge>
        {active != null ? <Badge kind="ok">Active model #{active}</Badge> : <Badge>No learned model active</Badge>}
        {hybridActive != null && <Badge kind="ok">Active hybrid run #{hybridActive}</Badge>}
      </PageHead>
      <div className="notice warn">Experimental. A local AI teacher proposes labels; only labels backed by independent evidence become provisional training data. Nothing here moves, renames or deletes files, and human-confirmed labels always keep precedence.</div>
      <div className="tabs" role="tablist">
        {TABS.map((t) => <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>{t}{t === "Needs a person" && status.data?.pending_review ? ` (${fmtNum(status.data.pending_review)})` : ""}</button>)}
      </div>
      {tab === "Analyze & Improve" && <HybridTab />}
      {tab !== "Analyze & Improve" && <Q q={status}>{(s) => (
        <>
          {tab === "Start" && <StartTab s={s} onStarted={(id) => { setRunId(id); setTab("Live run"); }} />}
          {tab === "Live run" && <LiveTab run={run} />}
          {tab === "Rounds & models" && <ModelsTab run={run} />}
          {tab === "Labels" && <LabelsTab runId={runId} />}
          {tab === "Needs a person" && <QueueTab />}
          {tab === "Group calibration" && <GroupsTab />}
          {tab === "History" && <HistoryTab runs={runs} active={active} runId={runId} onPick={(id) => { setRunId(id); setTab("Live run"); }} />}
        </>
      )}</Q>}
    </div>
  );
}

// ------------------------------------------------------------------ Start
function StartTab({ s, onStarted }: { s: NonNullable<ReturnType<typeof useQuery<import("../api/learning").LearningStatus>>["data"]>; onStarted: (runId: number) => void }) {
  const qc = useQueryClient();
  const toast = useToast();
  const [scope, setScope] = useState<ScopeKind>("library");
  const [domains, setDomains] = useState<string[]>([]);
  const [sourceIds, setSourceIds] = useState<number[]>([]);
  const [folder, setFolder] = useState("");
  const [strategy, setStrategy] = useState<Strategy>("balanced");
  const rec = s.teachers.findIndex((t) => t.available && t.recommended);
  const firstOk = rec >= 0 ? rec : s.teachers.findIndex((t) => t.available);
  const [teacherIdx, setTeacherIdx] = useState(Math.max(0, firstOk));
  const [batch, setBatch] = useState(8);
  const [maxImages, setMaxImages] = useState(500);
  const [maxRounds, setMaxRounds] = useState(3);
  const [maxMin, setMaxMin] = useState(180);
  const [ram, setRam] = useState(12000);
  const [vram, setVram] = useState(7000);
  const [inv, setInv] = useState<Involvement>("balanced");
  const tax = useQuery({ queryKey: ["hierarchy-taxonomy"], queryFn: calibrationApi.taxonomy, retry: false });
  const sources = useQuery({ queryKey: ["sources"], queryFn: api.sources, retry: false });
  const roots = useMemo(() => (tax.data?.nodes ?? []).filter((n) => !n.parent), [tax.data]);
  const teacher = s.teachers[teacherIdx];
  const start = useMutation({
    mutationFn: () => {
      const body: RunRequest = {
        scope: { kind: scope, ...(scope === "domains" ? { domains } : {}), ...(scope === "sources" ? { source_ids: sourceIds, folder: folder || null } : {}) },
        strategy,
        teacher: { backend: teacher.backend, model: teacher.model, url: teacher.url ?? null, batch },
        budgets: { max_images: maxImages, max_rounds: maxRounds, max_runtime_s: maxMin * 60, ram_mb: ram, vram_mb: vram },
        involvement: inv,
      };
      return learningApi.startRun(body);
    },
    onSuccess: (r) => { toast("ok", `Learning run #${r.run_id} started`); qc.invalidateQueries({ queryKey: ["learning"] }); qc.invalidateQueries({ queryKey: ["jobs"] }); onStarted(r.run_id); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const toggle = <T,>(arr: T[], v: T) => (arr.includes(v) ? arr.filter((x) => x !== v) : [...arr, v]);
  const num_ = (set: (n: number) => void) => (e: React.ChangeEvent<HTMLInputElement>) => set(Number(e.target.value));
  const blocked = !teacher?.available || (scope === "domains" && !domains.length) || (scope === "sources" && !sourceIds.length);
  return (
    <div className="col" style={{ gap: 10 }}>
      <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
        <span>Images: <b>{fmtNum(s.images)}</b></span>
        <span title="Held-out evaluation images, their duplicate-group members and near-duplicates. Never labelled, clustered, trained on or used for tuning.">Protected: <b>{fmtNum(s.protected)}</b></span>
        <span>Human anchors: <b>{fmtNum(s.human_anchors)}</b></span>
        <span>Needs a person: <b>{fmtNum(s.pending_review)}</b></span>
      </div>
      {s.note && <div className="notice">{s.note}</div>}
      <Panel title="1. Scope">
        <div className="row" style={{ flexWrap: "wrap" }}>{SCOPES.map(([k, l]) => <button key={k} className={`chip ${scope === k ? "on" : ""}`} onClick={() => setScope(k)}>{l}</button>)}</div>
        {scope === "domains" && (
          <div className="row" style={{ flexWrap: "wrap", marginTop: 6 }}>
            {roots.length ? roots.map((n) => <button key={n.key} className={`chip ${domains.includes(n.key) ? "on" : ""}`} title={n.folder} onClick={() => setDomains(toggle(domains, n.key))}>{n.name}</button>) : <span className="muted">Taxonomy not available.</span>}
          </div>
        )}
        {scope === "sources" && (
          <div className="col" style={{ marginTop: 6 }}>
            <div className="row" style={{ flexWrap: "wrap" }}>{(sources.data ?? []).map((x) => <button key={x.id} className={`chip ${sourceIds.includes(x.id) ? "on" : ""}`} onClick={() => setSourceIds(toggle(sourceIds, x.id))}>{x.label || x.path}</button>)}</div>
            <label className="row">Folder prefix (optional) <input value={folder} onChange={(e) => setFolder(e.target.value)} style={{ flex: 1 }} placeholder="e.g. D:\Photos\2024" /></label>
          </div>
        )}
      </Panel>
      <Panel title="2. Strategy">
        <div className="grid3">
          {(["fast", "balanced", "deep"] as Strategy[]).map((k) => {
            const i = s.strategies[k];
            return (
              <button key={k} className={`panel ${strategy === k ? "sel" : ""}`} style={{ textAlign: "left", cursor: "pointer", padding: 8, borderColor: strategy === k ? "var(--accent)" : undefined, background: strategy === k ? "var(--accent-bg)" : undefined }} onClick={() => setStrategy(k)} aria-pressed={strategy === k}>
                <b style={{ textTransform: "capitalize" }}>{k}</b> <span className="muted">{STRAT_DESC[k]}</span>
                {i && <div className="muted">First round {fmtNum(i.first_round)} images, then {fmtNum(i.per_round)} per round; {i.verify_pairs ? "verifies disagreements in both option orders" : "no pairwise verification (disagreements are queued)"}; algorithms: {i.algos.join(", ")}</div>}
              </button>
            );
          })}
        </div>
      </Panel>
      <Panel title="3. Teacher">
        <div className="col">
          {s.teachers.map((t, i) => (
            <label key={`${t.backend}:${t.model}`} className="row" style={{ opacity: t.available ? 1 : 0.55 }}>
              <input type="radio" name="teacher" disabled={!t.available} checked={teacherIdx === i} onChange={() => setTeacherIdx(i)} />
              <b>{t.model}</b> <Badge>{t.backend}</Badge> {t.available ? <Badge kind="ok">available</Badge> : <Badge kind="err">unavailable</Badge>}
              <span className="muted">{t.note}</span>
            </label>
          ))}
          <label className="row">Batch size <input type="number" min={1} max={16} value={batch} onChange={num_(setBatch)} style={{ width: 70 }} /></label>
        </div>
      </Panel>
      <Panel title="4. Budgets">
        <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
          <label>Max images <input type="number" min={1} max={5000} value={maxImages} onChange={num_(setMaxImages)} style={{ width: 80 }} /></label>
          <label>Max rounds <input type="number" min={1} max={10} value={maxRounds} onChange={num_(setMaxRounds)} style={{ width: 60 }} /></label>
          <label>Max runtime (min) <input type="number" min={1} max={2880} value={maxMin} onChange={num_(setMaxMin)} style={{ width: 70 }} /></label>
          <label>RAM (MB) <input type="number" min={1000} max={64000} value={ram} onChange={num_(setRam)} style={{ width: 80 }} /></label>
          <label>VRAM (MB) <input type="number" min={1000} max={48000} value={vram} onChange={num_(setVram)} style={{ width: 80 }} /></label>
        </div>
      </Panel>
      <Panel title="5. Human involvement">
        <div className="col">
          {(["minimal", "balanced", "careful"] as Involvement[]).map((k) => (
            <label key={k} className="row"><input type="radio" name="inv" checked={inv === k} onChange={() => setInv(k)} /><span>{INV[k]}</span></label>
          ))}
        </div>
      </Panel>
      <div className="row">
        <button className="btn primary" disabled={blocked || start.isPending} onClick={() => start.mutate()}><Play size={13} />Start learning run</button>
        {blocked && <span className="muted">{!teacher?.available ? "Choose an available teacher." : scope === "domains" ? "Choose at least one domain." : "Choose at least one source."}</span>}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ Live
function LiveTab({ run }: { run?: Run }) {
  if (!run) return <div className="empty">No learning run yet. Start one from the Start tab.</div>;
  const p = run.progress ?? {};
  const job = run.job;
  const jobState = job?.state ?? run.status;
  const jp = (() => { try { const v = typeof job?.progress_json === "string" ? JSON.parse(job.progress_json) : job?.progress_json; return (v && typeof v === "object" ? v : {}) as Record<string, unknown>; } catch { return {} as Record<string, unknown>; } })();
  const stat = (l: string, v: ReactNode) => <div className="panel" style={{ padding: 8, minWidth: 130 }}><div className="muted">{l}</div><b style={{ fontSize: 16 }}>{v}</b></div>;
  return (
    <div className="col" style={{ gap: 10 }} data-testid="live-run">
      <div className="row" style={{ flexWrap: "wrap" }}>
        <b>Run #{run.id}</b> <Badge kind={STATUS_KIND[run.status]}>{run.status}</Badge>
        {run.state && <Badge>{run.state}</Badge>} {run.round != null && <span>Round {run.round}</span>}
        {job && <><Badge kind={STATUS_KIND[job.state]}>job #{job.id}: {job.state}</Badge>
          {ACTIVE.includes(job.state) && <JobControls job={{ id: job.id, kind: "autolearn", state: job.state as never, stage: null, progress_done: 0, progress_total: null, bytes_done: 0, rate: null, eta_seconds: null, error_count: 0, message: null, params: {}, created_at: "", started_at: null, finished_at: null }} />}</>}
      </div>
      {typeof jp.done === "number" && typeof jp.total === "number" && <Bar done={jp.done} total={jp.total} />}
      {job && Object.keys(jp).length > 0 && <div className="muted mono">{Object.entries(jp).map(([k, v]) => `${k}=${J(v)}`).join("  ")}</div>}
      {run.summary?.stop_reason && <div className="notice">Stopped: {run.summary.stop_reason}{jobState === "completed" ? "" : ""}</div>}
      <div className="row" style={{ flexWrap: "wrap" }}>
        {stat("Images / min", p.images_per_minute != null ? p.images_per_minute.toFixed(1) : "-")}
        {stat("Teacher labels", fmtNum(p.teacher_labels))}
        {stat("Teacher failures", <span className={p.teacher_failures ? "err" : ""}>{fmtNum(p.teacher_failures)}</span>)}
        {stat("Accepted (provisional)", fmtNum(p.accepted))}
        {stat("Rejected", fmtNum(p.rejected))}
        {stat("Unresolved", fmtNum(p.unresolved))}
        {stat("Disagreements", fmtNum(p.disagreements))}
        {stat("Verifications", fmtNum(p.verifications))}
        {stat("Teacher time", fmtDur(p.teacher_seconds))}
      </div>
      <Panel title="Labels by provenance"><Counts m={p.by_provenance} /></Panel>
      {run.label_counts && Object.keys(run.label_counts).length > 0 && (
        <Panel title="Stored labels (provenance : status)"><div className="row mono" style={{ flexWrap: "wrap", gap: 12 }}>{Object.entries(run.label_counts).map(([k, v]) => <span key={k}>{k} = {fmtNum(v)}</span>)}</div></Panel>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ Models
function ModelsTab({ run }: { run?: Run }) {
  const qc = useQueryClient();
  const toast = useToast();
  const models = useQuery({ queryKey: ["learning", "models"], queryFn: learningApi.models, retry: false });
  const [confirm, setConfirm] = useState<LearnModel | null>(null);
  const [sel, setSel] = useState<number | null>(null);
  const done = () => { qc.invalidateQueries({ queryKey: ["learning"] }); };
  const activate = useMutation({
    mutationFn: (id: number) => learningApi.activate(id),
    onSuccess: (r) => { toast("ok", `Model activated${r.changed != null ? `; ${fmtNum(r.changed)} automatic classifications change` : ""}. Archive previews must be run again.`); setConfirm(null); done(); },
    onError: (e) => { toast("err", errMsg(e)); setConfirm(null); },
  });
  const rollback = useMutation({
    mutationFn: learningApi.rollback,
    onSuccess: () => { toast("ok", "Rolled back to the previous classifier. Archive previews must be run again."); done(); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const rounds = run?.summary?.rounds ?? [];
  return (
    <div className="col" style={{ gap: 10 }}>
      <div className="notice">{METRICS_NOTE}</div>
      <Panel title={`Rounds${run ? ` (run #${run.id})` : ""}`}>
        {rounds.length ? (
          <table className="t" data-testid="rounds-table"><thead><tr><th>Round</th><th>Algo</th><th className="num">Selected</th><th className="num">Labelled</th><th className="num">New accepted</th><th className="num">Dev correct</th><th className="num">Trusted baseline</th><th className="num">Human-only ablation</th><th>Retained</th><th>Decision</th><th className="num">Library changes</th><th>Training</th></tr></thead>
            <tbody>{rounds.map((r) => (
              <tr key={r.round}>
                <td>{r.round}</td><td>{r.algo ?? "-"}</td><td className="num">{fmtNum(r.selected)}</td><td className="num">{fmtNum(r.labelled)}</td><td className="num">{fmtNum(r.accepted_new)}</td>
                <td className="num">{r.dev_correct ?? "-"} / {r.dev_total ?? "-"}</td><td className="num">{r.trusted_correct ?? "-"}</td><td className="num">{r.human_only_correct ?? "-"}</td>
                <td>{r.retained == null ? "-" : r.retained ? <Badge kind="ok">retained</Badge> : <Badge kind="err">not retained</Badge>}</td>
                <td>{r.decision ?? "-"}</td><td className="num">{fmtNum(r.library_changes)}</td>
                <td>{r.training ? <><span>{fmtNum(r.training.items)} </span><Counts m={r.training.by_provenance} /></> : "-"}</td>
              </tr>))}</tbody></table>
        ) : <div className="muted">No completed rounds yet.</div>}
      </Panel>
      <Panel title="Learned models" right={<button className="btn sm danger" disabled={rollback.isPending} onClick={() => { if (window.confirm("Roll back to the previous automatic classifier? Archive previews will become stale.")) rollback.mutate(); }}><RotateCcw size={12} />Rollback</button>}>
        <Q q={models} empty={(d) => !d.models.length}>{(d) => {
          const act = activeModelId(d.active);
          return (
            <div className="col" style={{ gap: 8 }}>
              {d.models.map((m) => <ModelCard key={m.id} m={m} isActive={act === m.id} open={sel === m.id} onToggle={() => setSel(sel === m.id ? null : m.id)} onActivate={() => setConfirm(m)} />)}
            </div>
          );
        }}</Q>
      </Panel>
      {confirm && (
        <Dialog title={`Activate model #${confirm.id}?`} onClose={() => setConfirm(null)} footer={<>
          <button className="btn" onClick={() => setConfirm(null)}>Cancel</button>
          <button className="btn primary" disabled={activate.isPending} onClick={() => activate.mutate(confirm.id)}>Activate</button></>}>
          <ul>
            <li>This changes <b>automatic broad domains only</b>.</li>
            <li>Human-confirmed labels keep precedence.</li>
            <li>Archive previews become stale and must be previewed again.</li>
            <li>Nothing is executed: no files are moved, renamed or deleted.</li>
          </ul>
          <div className="muted">The server re-checks its regression guards and may refuse.</div>
        </Dialog>
      )}
    </div>
  );
}

function ModelCard({ m, isActive, open, onToggle, onActivate }: { m: LearnModel; isActive: boolean; open: boolean; onToggle: () => void; onActivate: () => void }) {
  const st = isActive ? "active" : m.status;
  const d = m.decision;
  const mt = m.metrics ?? {};
  const vs = mt.vs_trusted;
  const lib = mt.library;
  const devPc = mt.dev?.per_class ?? {};
  const trPc = mt.trusted?.per_class ?? {};
  const classes = Array.from(new Set([...Object.keys(devPc), ...Object.keys(trPc)]));
  const pc = (c?: { correct: number; actual: number }) => (c ? `${c.correct}/${c.actual}` : "-");
  const trans = Object.entries(lib?.transitions ?? {});
  return (
    <div className="panel" data-testid={`model-${m.id}`}>
      <div className="ph">
        <b>Model #{m.id}</b><Badge kind={STATUS_KIND[st]}>{st}</Badge><span className="muted">run #{m.run_id}, round {m.round}, {m.algo ?? "-"}, target {m.target ?? "-"}</span>
        <span style={{ flex: 1 }} />
        <button className="btn sm" onClick={onToggle}>{open ? "Hide details" : "Details"}</button>
        <button className="btn sm primary" disabled={isActive || m.status === "rejected"} onClick={onActivate}>Activate</button>
      </div>
      <div className="pb col">
        <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
          <span>Dev: <b>{mt.dev?.correct ?? "-"}/{mt.dev?.total ?? "-"}</b></span>
          <span>Trusted baseline: <b>{mt.trusted?.correct ?? "-"}/{mt.trusted?.total ?? "-"}</b></span>
          <span>Human-only ablation: <b>{mt.human_only?.correct ?? d?.human_only_correct ?? "-"}/{mt.human_only?.total ?? "-"}</b></span>
          {vs && <span>Improved {vs.improved.length} / regressed {vs.regressed.length} (net {vs.net})</span>}
          {lib && <span>Library changes {fmtNum(lib.changed)} / {fmtNum(lib.total)}</span>}
        </div>
        <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
          {Object.entries(d?.checks ?? {}).map(([k, v]) => <Badge key={k} kind={v ? "ok" : "err"}>{v ? "pass" : "fail"}: {k.replace(/_/g, " ")}</Badge>)}
          {d?.gain_attributable_to_provisional_labels != null && <Badge kind={d.gain_attributable_to_provisional_labels ? "accent" : undefined}>Gain from AI labels: {d.gain_attributable_to_provisional_labels ? "yes" : "no"}</Badge>}
          {d?.reason && <span className="muted">{d.reason}</span>}
        </div>
        <div className="muted">{mt.note ?? METRICS_NOTE}</div>
        {open && (
          <div className="col" style={{ gap: 10 }}>
            {m.training && <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>Training: {fmtNum(m.training.items)} items <Counts m={m.training.by_provenance} /></div>}
            {classes.length > 0 && (
              <table className="t"><thead><tr><th>Class</th><th className="num">Dev (correct/actual)</th><th className="num">Trusted baseline</th></tr></thead>
                <tbody>{classes.map((c) => <tr key={c}><td>{c}</td><td className="num">{pc(devPc[c])}</td><td className="num">{pc(trPc[c])}</td></tr>)}</tbody></table>
            )}
            {vs && Object.keys(vs.class_losses ?? {}).length > 0 && <div className="muted">Class losses: {Object.entries(vs.class_losses ?? {}).map(([k, v]) => `${k}: ${v}`).join(", ")}</div>}
            {!!vs?.improved.length && <div><b>Improved</b><Ids ids={vs.improved} /></div>}
            {!!vs?.regressed.length && <div><b>Regressed</b><Ids ids={vs.regressed} /></div>}
            {trans.length > 0 && (
              <table className="t"><thead><tr><th>Library transition (before to after)</th><th className="num">Count</th><th>Examples</th></tr></thead>
                <tbody>{trans.map(([k, n]) => <tr key={k}><td>{k.replace("->", "\u2192")}</td><td className="num">{fmtNum(n)}</td><td><Ids ids={lib?.examples?.[k] ?? []} size={36} max={6} /></td></tr>)}</tbody></table>
            )}
            {lib?.guards && <div className="muted">Guards: {Object.entries(lib.guards).map(([k, v]) => `${k.replace(/_/g, " ")}: ${v}`).join(", ")}; person to no-person: {lib.person_to_no_person ?? 0}</div>}
            {!!mt.candidates?.length && (
              <table className="t"><thead><tr><th>Candidate algo</th><th className="num">Correct</th><th className="num">Abstained</th></tr></thead>
                <tbody>{mt.candidates.map((c, i) => <tr key={i}><td>{c.algo}</td><td className="num">{c.correct}/{c.total}</td><td className="num">{c.abstained ?? "-"}</td></tr>)}</tbody></table>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ Labels
function LabelsTab({ runId }: { runId: number | null }) {
  const [prov, setProv] = useState("");
  const [st, setSt] = useState("");
  const [page, setPage] = useState(0);
  const LIM = 48;
  const q = useQuery({ queryKey: ["learning", "labels", runId, prov, st, page], queryFn: () => learningApi.labels(runId!, { provenance: prov, status: st, limit: LIM, offset: page * LIM }), enabled: runId != null, retry: false });
  if (runId == null) return <div className="empty">No learning run yet.</div>;
  return (
    <div className="col" style={{ gap: 8 }}>
      <div className="row" style={{ flexWrap: "wrap" }}>
        <label>Provenance <select value={prov} onChange={(e) => { setProv(e.target.value); setPage(0); }}><option value="">All</option>{Object.keys(PROV).map((k) => <option key={k} value={k}>{PROV[k].label}</option>)}</select></label>
        <label>Status <select value={st} onChange={(e) => { setSt(e.target.value); setPage(0); }}><option value="">All</option><option value="accepted">accepted</option><option value="rejected">rejected</option><option value="pending">pending</option><option value="superseded">superseded</option></select></label>
        <span className="muted">Run #{runId}. AI labels are provisional and are never shown as verified.</span>
      </div>
      <Q q={q} empty={(d) => !d.items.length}>{(d) => (
        <>
          <div className="row"><span className="muted">{fmtNum(d.total)} labels</span><button className="btn sm" disabled={page === 0} onClick={() => setPage(page - 1)}>Prev</button><button className="btn sm" disabled={(page + 1) * LIM >= d.total} onClick={() => setPage(page + 1)}>Next</button></div>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(300px, 1fr))", gap: 8 }}>
            {d.items.map((l) => <LabelCard key={`${l.content_id}-${l.round}-${l.provenance}`} l={l} />)}
          </div>
        </>
      )}</Q>
    </div>
  );
}
function LabelCard({ l }: { l: LabelItem }) {
  const t = l.teacher;
  return (
    <div className="panel" style={{ padding: 6, display: "flex", gap: 8 }}>
      <Thumb id={l.content_id} size={84} />
      <div className="col" style={{ gap: 3, minWidth: 0 }}>
        <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>{provBadge(l.provenance)}<Badge kind={STATUS_KIND[l.status]}>{l.status}</Badge><span className="muted">#{l.content_id} r{l.round}</span></div>
        <div>Destination: <b>{t?.destination ?? l.node ?? "-"}</b>{t?.confidence != null && <span className="muted"> ({(t.confidence * 100).toFixed(0)}%)</span>}</div>
        {t?.broad_domain && <div className="muted">Domain: {t.broad_domain}</div>}
        {t?.visible_content && <div className="muted">{t.visible_content}</div>}
        {t?.evidence != null && <div className="muted">Evidence: {J(t.evidence)}</div>}
        {!!t?.uncertain_fields?.length && <div>Uncertain: {t.uncertain_fields.map((f) => <Badge key={f} kind="warn">{f}</Badge>)}</div>}
        {!!t?.not_applicable_fields?.length && <div>N/A: {t.not_applicable_fields.map((f) => <Badge key={f}>{f}</Badge>)}</div>}
        {l.agreement != null && <div className="muted">Agreement: {J(l.agreement)}</div>}
        {l.reason && <div className="muted">Reason: {l.reason}</div>}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ Queue
function QueueTab() {
  const q = useQuery({ queryKey: ["learning", "queue"], queryFn: learningApi.queue, refetchInterval: 10000, retry: false });
  return (
    <Q q={q} empty={(d) => !d.items.length}>{(d) => {
      const by = new Map<string, typeof d.items>();
      for (const i of d.items) by.set(i.reason, [...(by.get(i.reason) ?? []), i]);
      return (
        <div className="col" style={{ gap: 10 }}>
          <div className="muted">Images the learning agent could not settle without a person. Label them in <Link to="/calibration">Classification calibration</Link>.</div>
          {[...by.entries()].map(([reason, items]) => (
            <Panel key={reason} title={<>{reason} <Badge>{d.by_reason?.[reason] ?? items.length}</Badge></>}>
              <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                {items.map((i) => (
                  <div key={i.content_id} className="col" style={{ gap: 2, width: 90 }}>
                    <Thumb id={i.content_id} size={90} />
                    <span className="mono">#{i.content_id}</span>
                    {(i.node ?? i.root) && <span className="muted" style={{ fontSize: 10 }}>{i.node ?? i.root}</span>}
                  </div>
                ))}
              </div>
            </Panel>
          ))}
        </div>
      );
    }}</Q>
  );
}

// ------------------------------------------------------------------ Groups
function GroupsTab() {
  const [sim, setSim] = useState(0.86);
  const q = useQuery({ queryKey: ["learning", "groups", sim], queryFn: () => learningApi.groups(sim), retry: false });
  const [open, setOpen] = useState<GroupItem | null>(null);
  return (
    <div className="col" style={{ gap: 8 }}>
      <div className="notice">Similar is not duplicate. Approval records a group label for learning; it does not change destinations or duplicate decisions.</div>
      <label className="row">Similarity <input type="range" min={0.7} max={0.99} step={0.01} value={sim} onChange={(e) => setSim(Number(e.target.value))} /> <b>{sim.toFixed(2)}</b></label>
      <Q q={q} empty={(d) => !d.groups.length}>{(d) => (
        <>
          {d.note && <div className="muted">{d.note}</div>}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(360px, 1fr))", gap: 8 }}>
            {d.groups.map((g) => (
              <div className="panel" key={g.key} style={{ padding: 8 }}>
                <div className="row" style={{ flexWrap: "wrap" }}><b>{fmtNum(g.size)} images</b><span className="muted">cohesion {g.cohesion?.toFixed(2) ?? "-"}</span>{g.disagreement ? <Badge kind="warn">disagreement {g.disagreement.toFixed?.(2) ?? g.disagreement}</Badge> : null}<span style={{ flex: 1 }} /><span className="muted">affects {fmtNum(g.affected)}</span></div>
                <Ids ids={g.representatives} size={72} max={4} />
                <div>Proposed: <b>{g.proposed_destination ?? "-"}</b> <span className="muted">{g.basis}</span></div>
                <div className="row" style={{ flexWrap: "wrap", gap: 3 }}>{Object.entries(g.shared_attributes ?? {}).map(([k, v]) => <Badge key={k}>{k}: {v}</Badge>)}</div>
                <div className="muted">Teacher: {J(g.teacher_destinations)} | Trusted: {J(g.trusted_destinations)}</div>
                {!!g.outliers?.length && <div><Badge kind="warn">outliers</Badge> <Ids ids={g.outliers} size={32} max={8} /></div>}
                {!!g.needs_individual_review?.length && <div><Badge kind="err">needs individual review</Badge> <Ids ids={g.needs_individual_review} size={32} max={8} /></div>}
                <button className="btn sm primary" style={{ marginTop: 6 }} onClick={() => setOpen(g)}>Review and approve...</button>
              </div>
            ))}
          </div>
        </>
      )}</Q>
      {open && <ApproveDialog g={open} onClose={() => setOpen(null)} />}
    </div>
  );
}
function ApproveDialog({ g, onClose }: { g: GroupItem; onClose: () => void }) {
  const toast = useToast();
  const qc = useQueryClient();
  const tax = useQuery({ queryKey: ["hierarchy-taxonomy"], queryFn: calibrationApi.taxonomy, retry: false });
  const [node, setNode] = useState(g.proposed_destination ?? "");
  const flagged = useMemo(() => new Set([...(g.outliers ?? []), ...(g.needs_individual_review ?? [])]), [g]);
  const [exc, setExc] = useState<number[]>(() => [...flagged]);
  const [keep, setKeep] = useState<string[]>(() => Object.keys(g.shared_attributes ?? {}));
  const [result, setResult] = useState<Awaited<ReturnType<typeof learningApi.approveGroup>> | null>(null);
  const toggle = <T,>(a: T[], v: T) => (a.includes(v) ? a.filter((x) => x !== v) : [...a, v]);
  const nodes = tax.data?.nodes ?? [];
  const m = useMutation({
    mutationFn: () => learningApi.approveGroup({ members: g.members, node, attributes: Object.fromEntries(Object.entries(g.shared_attributes ?? {}).filter(([k]) => keep.includes(k))), exceptions: exc }),
    onSuccess: (r) => { setResult(r); toast("ok", `${fmtNum(r.recorded)} group labels recorded`); qc.invalidateQueries({ queryKey: ["learning"] }); },
    onError: (e) => toast("err", errMsg(e)),
  });
  return (
    <Dialog wide title={`Approve group of ${g.size}`} onClose={onClose} footer={result ? <button className="btn" onClick={onClose}>Close</button> : <>
      <button className="btn" onClick={onClose}>Cancel</button>
      <button className="btn primary" disabled={!node || m.isPending || exc.length >= g.members.length} onClick={() => m.mutate()}>Approve {fmtNum(g.members.length - exc.length)} members</button></>}>
      <div className="col" style={{ gap: 8 }}>
        <div className="notice">Similar is not duplicate. Approval records a group label for learning; it does not change destinations or duplicate decisions.</div>
        {result ? (
          <div className="col"><b>Recorded {fmtNum(result.recorded)} labels{result.provenance ? ` (${result.provenance})` : ""}.</b>
            <div>Skipped: {Object.entries(result.skipped).map(([k, v]) => <Badge key={k}>{k.replace(/_/g, " ")}: {v}</Badge>)}</div></div>
        ) : (
          <>
            <label className="row">Destination <select value={node} onChange={(e) => setNode(e.target.value)}>
              {!nodes.some((n) => n.key === node) && node && <option value={node}>{node}</option>}
              <option value="">Choose...</option>
              {nodes.map((n) => <option key={n.key} value={n.key}>{n.parent ? "\u00A0\u00A0" : ""}{n.name}</option>)}</select></label>
            {Object.keys(g.shared_attributes ?? {}).length > 0 && <div className="row" style={{ flexWrap: "wrap" }}>Attributes to keep: {Object.entries(g.shared_attributes ?? {}).map(([k, v]) => <button key={k} className={`chip ${keep.includes(k) ? "on" : ""}`} onClick={() => setKeep(toggle(keep, k))}>{k}: {v}</button>)}</div>}
            <div>Members ({fmtNum(g.members.length - exc.length)} approved, {exc.length} excluded). Click to exclude or include. Flagged images start excluded.</div>
            <div className="row" style={{ flexWrap: "wrap", gap: 4, maxHeight: 280, overflow: "auto" }}>
              {g.members.map((id) => (
                <button key={id} onClick={() => setExc(toggle(exc, id))} aria-pressed={!exc.includes(id)} title={`#${id}${flagged.has(id) ? " (flagged)" : ""}`} style={{ padding: 0, border: `2px solid ${exc.includes(id) ? "var(--err)" : flagged.has(id) ? "var(--warn)" : "var(--ok)"}`, borderRadius: 5, background: "none", opacity: exc.includes(id) ? 0.4 : 1, cursor: "pointer" }}>
                  <Thumb id={id} size={56} />
                </button>
              ))}
            </div>
          </>
        )}
      </div>
    </Dialog>
  );
}

// ------------------------------------------------------------------ History
function HistoryTab({ runs, active, runId, onPick }: { runs: Run[]; active: number | null; runId: number | null; onPick: (id: number) => void }) {
  return (
    <div className="col" style={{ gap: 8 }}>
      <div className="row"><FlaskConical size={14} />Active learned model: {active != null ? <Badge kind="ok">#{active}</Badge> : <Badge>none (built-in classifier)</Badge>}</div>
      {runs.length ? (
        <table className="t"><thead><tr><th>Run</th><th>Status</th><th>Stop reason</th><th className="num">Rounds</th><th className="num">Runtime</th><th className="num">Images</th><th>Started</th><th /></tr></thead>
          <tbody>{runs.map((r) => (
            <tr key={r.id} style={r.id === runId ? { background: "var(--accent-bg)" } : undefined}>
              <td>#{r.id}</td><td><Badge kind={STATUS_KIND[r.status]}>{r.status}</Badge></td><td>{r.summary?.stop_reason ?? "-"}</td>
              <td className="num">{r.summary?.rounds?.length ?? r.round ?? "-"}</td><td className="num">{fmtDur(r.summary?.runtime_s)}</td><td className="num">{fmtNum(r.summary?.scope_images)}</td>
              <td>{(r.started_at ?? r.created_at ?? "").replace("T", " ").slice(0, 19)}</td>
              <td><button className="btn sm" onClick={() => onPick(r.id)}>Open</button></td>
            </tr>))}</tbody></table>
      ) : <div className="empty">No learning runs yet.</div>}
    </div>
  );
}
