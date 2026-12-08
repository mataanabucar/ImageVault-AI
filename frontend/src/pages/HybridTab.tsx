import { useMemo, useState, type ReactNode } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Play, RotateCcw } from "lucide-react";
import { api } from "../api/client";
import { calibrationApi } from "../api/calibration";
import {
  DECISION_LABEL, hybridApi,
  type Decision, type HGroup, type HybridMode, type HybridRun, type HybridRunDetail, type HybridRunRequest, type HybridScopeKind, type Observation, type Proposal,
} from "../api/hybrid";
import { Badge, Bar, Dialog, Q, errMsg, fmtDur, fmtNum, useToast } from "../components/common";
import { JobControls } from "../components/jobs";

type Kind = "ok" | "warn" | "err" | "info" | "accent";
const ACTIVE_JOB = ["running", "queued", "paused", "cancelling"];
const STATUS_KIND: Record<string, Kind> = { running: "info", completed: "ok", active: "ok", failed: "err", cancelled: "warn", stopped: "warn", rolled_back: "warn" };
const DEC_KIND: Record<Decision, Kind | undefined> = { keep: undefined, confirm: "ok", refine: "info", fill: "info", correct: "accent", unresolved: "warn", blocked: "err" };
const MODE_LABEL: Record<HybridMode, string> = { fast: "Fast", balanced: "Balanced", deep: "Deep Intelligence" };
const SCOPES: [HybridScopeKind, string][] = [
  ["library", "Whole library"], ["needs_review", "Needs review"], ["conflicts", "Conflicts"], ["new", "New or changed"],
  ["domains", "Domains"], ["nodes", "Categories"], ["sources", "Sources + folder"],
];
const FILTERS = [["changed", "Changed only"], ["unresolved", "Unresolved"], ["blocked", "Blocked"], ["all", "All"]] as const;
type Filter = (typeof FILTERS)[number][0];
const SIMILAR_NOTE = "Similar is not duplicate. Group actions apply to members you did not exclude; members that were not individually inspected by the teacher are not individually verified.";

const Panel = ({ title, children, right, testid }: { title: ReactNode; children: ReactNode; right?: ReactNode; testid?: string }) => (
  <div className="panel" data-testid={testid}><div className="ph"><b>{title}</b><span style={{ flex: 1 }} />{right}</div><div className="pb">{children}</div></div>
);
const Thumb = ({ id, size = 64 }: { id: number; size?: number }) => (
  <img src={`/api/thumbs/${id}`} alt={`#${id}`} title={`#${id}`} loading="lazy" style={{ width: size, height: size, objectFit: "cover", borderRadius: 4, background: "var(--bg3)", flexShrink: 0 }} />
);
const mb = (v?: number | null) => (v == null ? "-" : `${fmtNum(Math.round(v))} MB`);
const toggle = <T,>(a: T[], v: T) => (a.includes(v) ? a.filter((x) => x !== v) : [...a, v]);
const arrow = (s: string) => s.replace("->", "\u2192");

function useNames() {
  const tax = useQuery({ queryKey: ["hierarchy-taxonomy"], queryFn: calibrationApi.taxonomy, retry: false });
  const nodes = useMemo(() => tax.data?.nodes ?? [], [tax.data]);
  const map = useMemo(() => new Map(nodes.map((n) => [n.key, n.name])), [nodes]);
  const name = (k?: string | null) => (k ? map.get(k) ?? k : "-");
  return { nodes, name };
}

export default function HybridTab() {
  const qc = useQueryClient();
  const toast = useToast();
  const [runId, setRunId] = useState<number | null>(null);
  const [confirmRollback, setConfirmRollback] = useState(false);
  const names = useNames();
  const status = useQuery({ queryKey: ["hybrid", "status"], queryFn: hybridApi.status, refetchInterval: 5000, retry: false });
  const runs = status.data?.runs ?? [];
  const selId = runId ?? runs[0]?.id ?? null;
  const runQ = useQuery({
    queryKey: ["hybrid", "run", selId], queryFn: () => hybridApi.run(selId!), enabled: selId != null, retry: false,
    refetchInterval: (q) => { const d = q.state.data as HybridRunDetail | undefined; return d?.status === "running" || ACTIVE_JOB.includes(d?.job?.state ?? "") ? 2000 : 8000; },
  });
  const run = runQ.data;
  const rollback = useMutation({
    mutationFn: hybridApi.rollback,
    onSuccess: () => { toast("ok", "Rolled back. Archive previews must be run again."); setConfirmRollback(false); qc.invalidateQueries({ queryKey: ["hybrid"] }); qc.invalidateQueries({ queryKey: ["learning"] }); },
    onError: (e) => { toast("err", errMsg(e)); setConfirmRollback(false); },
  });
  return (
    <div className="col" style={{ gap: 10 }} data-testid="hybrid-tab">
      <Q q={status}>{(s) => (
        <>
          <div className="row" style={{ flexWrap: "wrap" }}>
            {s.active_run != null ? <><Badge kind="ok">Active hybrid run #{s.active_run}</Badge>
              <button className="btn sm danger" data-testid="hybrid-rollback" onClick={() => setConfirmRollback(true)}><RotateCcw size={12} />Roll back</button></> : <Badge>No hybrid run active</Badge>}
            {s.observations && <span className="muted">Stored observations: {fmtNum(s.observations.total)} on {fmtNum(s.observations.images)} images (reused as cache)</span>}
          </div>
          {s.note && <div className="notice">{s.note}</div>}
          <TeacherCard s={s} />
          <StartForm s={s} names={names} onStarted={(id) => setRunId(id)} />
          <HistoryPanel runs={runs} selId={selId} active={s.active_run} onPick={setRunId} />
        </>
      )}</Q>
      {run && <RunDetail run={run} names={names} active={status.data?.active_run ?? null} />}
      {confirmRollback && (
        <Dialog title="Roll back the active hybrid run?" onClose={() => setConfirmRollback(false)} footer={<>
          <button className="btn" onClick={() => setConfirmRollback(false)}>Cancel</button>
          <button className="btn primary" disabled={rollback.isPending} onClick={() => rollback.mutate()}>Roll back</button></>}>
          Automatic classifications return to their previous state. Human decisions are untouched and nothing is moved. Archive previews become stale and must be previewed again.
        </Dialog>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ Teacher status
function TeacherCard({ s }: { s: NonNullable<ReturnType<typeof useQuery<import("../api/hybrid").HybridStatus>>["data"]> }) {
  const t = s.teacher;
  const r = t.resources;
  return (
    <Panel title="Vision teacher runtime" testid="hybrid-status" right={t.available ? <Badge kind="ok">available</Badge> : <Badge kind="err">unavailable</Badge>}>
      <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
        <span>Model: <b>{t.model ?? "-"}</b></span>
        <span>Runtime: <b>{t.runtime ?? "-"}</b></span>
        <span>Slots: <b>{t.slots ?? "-"}</b></span>
        <span>Free RAM: <b>{mb(r?.available_mb)}</b></span>
        <span>llama-server working set: <b>{mb(r?.llama_ws_mb)}</b></span>
        <span>GPU used: <b>{mb(r?.gpu_used_mb)}</b></span>
        {t.url && <span className="muted mono">{t.url}</span>}
      </div>
      {!t.available && (
        <div className="notice warn" style={{ marginTop: 6 }}>
          The vision teacher is not running, so only Fast mode can be used. Start it yourself in a terminal (this app never launches programs):
          <pre className="mono" style={{ whiteSpace: "pre-wrap", margin: "4px 0 0" }}>{t.instructions || "tools\\start_teacher_server.ps1 -Parallel auto"}</pre>
        </div>
      )}
    </Panel>
  );
}

// ------------------------------------------------------------------ Start form
function StartForm({ s, names, onStarted }: { s: NonNullable<ReturnType<typeof useQuery<import("../api/hybrid").HybridStatus>>["data"]>; names: ReturnType<typeof useNames>; onStarted: (id: number) => void }) {
  const qc = useQueryClient();
  const toast = useToast();
  const [mode, setMode] = useState<HybridMode>("fast");
  const [scope, setScope] = useState<HybridScopeKind>("library");
  const [domains, setDomains] = useState<string[]>([]);
  const [nodeKeys, setNodeKeys] = useState<string[]>([]);
  const [sourceIds, setSourceIds] = useState<number[]>([]);
  const [folder, setFolder] = useState("");
  const [maxImages, setMaxImages] = useState(250);
  const [maxVer, setMaxVer] = useState(400);
  const [maxHires, setMaxHires] = useState(40);
  const [maxMin, setMaxMin] = useState(240);
  const [ram, setRam] = useState(14000);
  const [minFree, setMinFree] = useState(1500);
  const [vram, setVram] = useState(7800);
  const [parallel, setParallel] = useState<"auto" | number>("auto");
  const [hires, setHires] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const sources = useQuery({ queryKey: ["sources"], queryFn: api.sources, retry: false });
  const roots = names.nodes.filter((n) => !n.parent);
  const teacherUp = s.teacher.available;
  const num_ = (set: (n: number) => void) => (e: React.ChangeEvent<HTMLInputElement>) => set(Number(e.target.value));
  const start = useMutation({
    mutationFn: () => {
      const body: HybridRunRequest = {
        mode,
        scope: { kind: scope, ...(scope === "domains" ? { domains } : {}), ...(scope === "nodes" ? { nodes: nodeKeys } : {}), ...(scope === "sources" ? { source_ids: sourceIds, folder: folder || null } : {}) },
        budgets: { max_images: maxImages, max_verifications: maxVer, max_hires: maxHires, max_runtime_s: maxMin * 60, ram_mb: ram, min_free_ram_mb: minFree, vram_mb: vram },
        parallel, hires, order: "diverse", activation_include_auto: true,
      };
      return hybridApi.startRun(body);
    },
    onSuccess: (r) => { setErr(null); toast("ok", `Hybrid run #${r.run_id} started. You can leave this page; review the result later.`); qc.invalidateQueries({ queryKey: ["hybrid"] }); qc.invalidateQueries({ queryKey: ["jobs"] }); onStarted(r.run_id); },
    onError: (e) => { setErr(errMsg(e)); toast("err", errMsg(e)); },
  });
  const blocked = (mode !== "fast" && !teacherUp) || (scope === "domains" && !domains.length) || (scope === "nodes" && !nodeKeys.length) || (scope === "sources" && !sourceIds.length);
  const field = (l: string, v: number, set: (n: number) => void, w = 80, min = 0) => <label>{l} <input type="number" min={min} value={v} onChange={num_(set)} style={{ width: w }} /></label>;
  return (
    <Panel title="Analyze & Improve">
      <div className="col" style={{ gap: 10 }}>
        <div className="muted">Unattended: start a run, leave, and review the proposals later. Nothing is moved, renamed or deleted, and human decisions always win.</div>
        <div className="grid3">
          {(["fast", "balanced", "deep"] as HybridMode[]).map((k) => {
            const off = k !== "fast" && !teacherUp;
            return (
              <button key={k} disabled={off} title={off ? "Requires the vision teacher runtime, which is not running." : undefined} className={`panel ${mode === k ? "sel" : ""}`}
                style={{ textAlign: "left", cursor: off ? "not-allowed" : "pointer", padding: 8, opacity: off ? 0.5 : 1, borderColor: mode === k ? "var(--accent)" : undefined, background: mode === k ? "var(--accent-bg)" : undefined }}
                onClick={() => setMode(k)} aria-pressed={mode === k}>
                <b>{MODE_LABEL[k]}</b>{off && <> <Badge kind="warn">needs teacher</Badge></>}
                <div className="muted">{s.modes?.[k] ?? ""}</div>
              </button>
            );
          })}
        </div>
        <div>
          <b>Scope</b>
          <div className="row" style={{ flexWrap: "wrap", marginTop: 4 }}>{SCOPES.map(([k, l]) => <button key={k} className={`chip ${scope === k ? "on" : ""}`} onClick={() => setScope(k)}>{l}</button>)}</div>
          {scope === "domains" && <div className="row" style={{ flexWrap: "wrap", marginTop: 6 }}>{roots.length ? roots.map((n) => <button key={n.key} className={`chip ${domains.includes(n.key) ? "on" : ""}`} title={n.folder} onClick={() => setDomains(toggle(domains, n.key))}>{n.name}</button>) : <span className="muted">Taxonomy not available.</span>}</div>}
          {scope === "nodes" && <div className="row" style={{ flexWrap: "wrap", marginTop: 6, maxHeight: 160, overflow: "auto" }}>{names.nodes.length ? names.nodes.map((n) => <button key={n.key} className={`chip ${nodeKeys.includes(n.key) ? "on" : ""}`} title={n.key} onClick={() => setNodeKeys(toggle(nodeKeys, n.key))}>{n.parent ? "\u21B3 " : ""}{n.name}</button>) : <span className="muted">Taxonomy not available.</span>}</div>}
          {scope === "sources" && (
            <div className="col" style={{ marginTop: 6 }}>
              <div className="row" style={{ flexWrap: "wrap" }}>{(sources.data ?? []).map((x) => <button key={x.id} className={`chip ${sourceIds.includes(x.id) ? "on" : ""}`} onClick={() => setSourceIds(toggle(sourceIds, x.id))}>{x.label || x.path}</button>)}</div>
              <label className="row">Folder prefix (optional) <input value={folder} onChange={(e) => setFolder(e.target.value)} style={{ flex: 1 }} placeholder="e.g. D:\Photos\2024" /></label>
            </div>
          )}
        </div>
        <div>
          <b>Budgets</b>
          <div className="row" style={{ flexWrap: "wrap", gap: 14, marginTop: 4 }}>
            {field("Max images", maxImages, setMaxImages, 80, 1)}
            {field("Verification passes", maxVer, setMaxVer)}
            {field("Hi-res passes", maxHires, setMaxHires, 70)}
            {field("Runtime (min)", maxMin, setMaxMin, 70, 1)}
            {field("RAM (MB)", ram, setRam)}
            {field("Min free RAM (MB)", minFree, setMinFree)}
            {field("VRAM (MB)", vram, setVram)}
          </div>
        </div>
        <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
          <span>Parallel:</span>
          {(["auto", 1, 2, 4] as const).map((p) => <button key={String(p)} className={`chip ${parallel === p ? "on" : ""}`} onClick={() => setParallel(p)}>{p}</button>)}
          <label className="row"><input type="checkbox" checked={hires} onChange={(e) => setHires(e.target.checked)} />Allow hi-res passes</label>
        </div>
        {err && <div className="notice warn" style={{ whiteSpace: "pre-wrap" }}>{err}</div>}
        <div className="row">
          <button className="btn primary" data-testid="hybrid-start" disabled={blocked || start.isPending} onClick={() => start.mutate()}><Play size={13} />Analyze and Improve</button>
          {blocked && <span className="muted">{mode !== "fast" && !teacherUp ? "Start the vision teacher or choose Fast." : "Choose at least one item for the selected scope."}</span>}
        </div>
      </div>
    </Panel>
  );
}

// ------------------------------------------------------------------ History
function HistoryPanel({ runs, selId, active, onPick }: { runs: HybridRun[]; selId: number | null; active: number | null; onPick: (id: number) => void }) {
  return (
    <Panel title="Run history" testid="hybrid-run-select">
      {runs.length ? (
        <table className="t"><thead><tr><th>Run</th><th>Mode</th><th>Status</th><th className="num">Images</th><th className="num">Proposed changes</th><th>Decisions</th><th>Created</th><th /></tr></thead>
          <tbody>{runs.map((r) => (
            <tr key={r.id} style={r.id === selId ? { background: "var(--accent-bg)" } : undefined}>
              <td>#{r.id}{active === r.id && <> <Badge kind="ok">active</Badge></>}</td>
              <td>{MODE_LABEL[r.mode] ?? r.mode}</td>
              <td><Badge kind={STATUS_KIND[r.status]}>{r.status}</Badge></td>
              <td className="num">{fmtNum(r.summary?.images ?? r.progress?.selected)}</td>
              <td className="num">{r.summary?.proposed_changes != null ? fmtNum(r.summary.proposed_changes) : "-"}</td>
              <td className="muted">{r.summary?.decisions ? Object.entries(r.summary.decisions).map(([k, v]) => `${DECISION_LABEL[k as Decision] ?? k} ${v}`).join(", ") : "-"}</td>
              <td>{(r.created_at ?? "").replace("T", " ").slice(0, 19)}</td>
              <td><button className="btn sm" onClick={() => onPick(r.id)}>Open</button></td>
            </tr>))}</tbody></table>
      ) : <div className="empty">No hybrid runs yet.</div>}
    </Panel>
  );
}

// ------------------------------------------------------------------ Selected run
function RunDetail({ run, names, active }: { run: HybridRunDetail; names: ReturnType<typeof useNames>; active: number | null }) {
  const done = run.status !== "running" && !!run.phase && run.phase === "done";
  const hasResults = run.status === "completed" || run.status === "active" || run.status === "rolled_back" || done;
  return (
    <>
      <ProgressPanel run={run} />
      {hasResults && <ActivatePanel run={run} active={active} />}
      {hasResults && <ProposalsPanel run={run} names={names} />}
      {hasResults && <GroupsPanel run={run} names={names} />}
      {hasResults && <PreviewPanel run={run} names={names} />}
    </>
  );
}

function ProgressPanel({ run }: { run: HybridRunDetail }) {
  const p = run.progress ?? {};
  const job = run.job;
  const running = run.status === "running" || ACTIVE_JOB.includes(job?.state ?? "");
  const stat = (l: string, v: ReactNode) => <div className="panel" style={{ padding: 8, minWidth: 120 }}><div className="muted">{l}</div><b style={{ fontSize: 15 }}>{v}</b></div>;
  const c = p.calls ?? {};
  const m = p.memory ?? {};
  const sum = run.summary;
  return (
    <Panel title={<>Run #{run.id} <Badge kind={STATUS_KIND[run.status]}>{run.status}</Badge> {run.phase && <Badge>{run.phase}</Badge>} <Badge>{MODE_LABEL[run.mode] ?? run.mode}</Badge></>} testid="hybrid-progress"
      right={running && job && ACTIVE_JOB.includes(job.state) ? <JobControls job={{ id: job.id, kind: "hybrid", state: job.state as never, stage: null, progress_done: 0, progress_total: null, bytes_done: 0, rate: null, eta_seconds: null, error_count: 0, message: null, params: {}, created_at: "", started_at: null, finished_at: null }} /> : undefined}>
      <div className="col" style={{ gap: 8 }}>
        <Bar done={p.done ?? 0} total={p.selected ?? 0} indet={running && !p.selected} />
        <div className="muted">{fmtNum(p.done)} of {fmtNum(p.selected)} selected images ({fmtNum(p.eligible)} eligible, {fmtNum(p.protected_excluded)} protected excluded){job?.message ? ` - ${job.message}` : ""}</div>
        <div className="row" style={{ flexWrap: "wrap" }}>
          {stat("Cached", fmtNum(p.cached))}
          {stat("Newly analyzed", fmtNum(p.analyzed))}
          {stat("Failures", <span className={p.failures ? "err" : ""}>{fmtNum(p.failures)}</span>)}
          {stat("Kept without teacher", fmtNum(p.kept_without_teacher))}
          {stat("Workers", p.workers ?? p.runtime?.slots ?? "-")}
          {stat("Images / min", p.images_per_minute != null ? p.images_per_minute.toFixed(1) : "-")}
        </div>
        <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
          <span>Calls:</span>
          <span>staged <b>{fmtNum(c.staged)}</b></span><span>focused <b>{fmtNum(c.focused)}</b></span><span>pair verify <b>{fmtNum(c.verify_pair)}</b></span>
          <span>person verify <b>{fmtNum(c.verify_person)}</b></span><span>hi-res <b>{fmtNum(c.hires)}</b></span>
        </div>
        <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
          <span>Memory:</span><span>free RAM <b>{mb(m.available_mb)}</b></span><span>this app <b>{mb(m.self_rss_mb)}</b></span>
          <span>llama-server <b>{mb(m.llama_ws_mb)}</b></span><span>GPU <b>{mb(m.gpu_used_mb)}</b></span>
        </div>
        <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
          <span>Decisions so far:</span>
          {Object.entries(p.decisions ?? sum?.decisions ?? {}).map(([k, v]) => <span key={k} className="row" style={{ gap: 3 }}><Badge kind={DEC_KIND[k as Decision]}>{DECISION_LABEL[k as Decision] ?? k}</Badge>{fmtNum(v)}</span>)}
        </div>
        {sum && (
          <div className="muted">
            {sum.stop_reason ? `Stopped: ${sum.stop_reason}. ` : ""}{sum.runtime_s != null ? `Runtime ${fmtDur(sum.runtime_s)}. ` : ""}{sum.teacher_passes != null ? `${fmtNum(sum.teacher_passes)} teacher passes. ` : ""}
            {sum.proposed_changes != null ? `${fmtNum(sum.proposed_changes)} proposed changes.` : ""}
          </div>
        )}
        {sum?.error && <div className="notice warn" style={{ whiteSpace: "pre-wrap" }}>{sum.error}</div>}
      </div>
    </Panel>
  );
}

// ------------------------------------------------------------------ Activation
function ActivatePanel({ run, active }: { run: HybridRunDetail; active: number | null }) {
  const qc = useQueryClient();
  const toast = useToast();
  const [open, setOpen] = useState(false);
  const m = useMutation({
    mutationFn: () => hybridApi.activate(run.id),
    onSuccess: (r) => { toast("ok", `Run #${run.id} activated${r.changed != null ? `; ${fmtNum(r.changed)} automatic classifications changed` : ""}. Archive previews must be run again.`); setOpen(false); qc.invalidateQueries({ queryKey: ["hybrid"] }); qc.invalidateQueries({ queryKey: ["learning"] }); },
    onError: (e) => { toast("err", errMsg(e)); setOpen(false); },
  });
  const isActive = active === run.id;
  return (
    <div className="row" style={{ flexWrap: "wrap" }}>
      {isActive ? <Badge kind="ok">This run is active</Badge> : (
        <button className="btn primary" data-testid="hybrid-activate" disabled={!run.activatable} onClick={() => setOpen(true)} title={run.activatable ? undefined : "Only completed, reviewed-able runs can be activated."}>Activate this run</button>
      )}
      {!isActive && !run.activatable && <span className="muted">This run cannot be activated (failed, cancelled or stopped runs never can).</span>}
      {open && (
        <Dialog title={`Activate hybrid run #${run.id}?`} onClose={() => setOpen(false)} footer={<>
          <button className="btn" onClick={() => setOpen(false)}>Cancel</button>
          <button className="btn primary" disabled={m.isPending} onClick={() => m.mutate()}>Activate</button></>}>
          <ul>
            <li>Only <b>automatic classifications</b> change.</li>
            <li>Human decisions keep precedence.</li>
            <li>Archive previews become stale and must be previewed again.</li>
            <li>Nothing is moved, renamed or deleted.</li>
            <li>You can roll this back at any time.</li>
          </ul>
        </Dialog>
      )}
    </div>
  );
}

// ------------------------------------------------------------------ Proposals
function obsOf(p: Proposal): Observation | undefined {
  const o = p.observations ?? {};
  return o["staged@th"] ?? o["staged@hi"] ?? Object.values(o).find((x) => x?.visible_content);
}
function ProposalsPanel({ run, names }: { run: HybridRunDetail; names: ReturnType<typeof useNames> }) {
  const [filter, setFilter] = useState<Filter>("changed");
  const [page, setPage] = useState(0);
  const LIM = 30;
  const params = filter === "changed" ? { changed_only: true } : filter === "unresolved" ? { decision: "unresolved" } : filter === "blocked" ? { decision: "blocked" } : {};
  const q = useQuery({ queryKey: ["hybrid", "proposals", run.id, filter, page], queryFn: () => hybridApi.proposals(run.id, { ...params, limit: LIM, offset: page * LIM }), retry: false });
  return (
    <Panel title="Proposed changes" testid="hybrid-proposals" right={<div className="row">{FILTERS.map(([k, l]) => <button key={k} className={`chip ${filter === k ? "on" : ""}`} onClick={() => { setFilter(k); setPage(0); }}>{l}</button>)}</div>}>
      <div className="muted" style={{ marginBottom: 6 }}>These are AI proposals, not verified facts. Nothing changes until you activate the run.</div>
      <Q q={q} empty={(d) => !d.items.length}>{(d) => (
        <div className="col" style={{ gap: 6 }}>
          <div className="row"><span className="muted">{fmtNum(d.total)} images</span><button className="btn sm" disabled={page === 0} onClick={() => setPage(page - 1)}>Prev</button><button className="btn sm" disabled={(page + 1) * LIM >= d.total} onClick={() => setPage(page + 1)}>Next</button></div>
          {d.items.map((p) => <ProposalRow key={p.content_id} p={p} names={names} />)}
        </div>
      )}</Q>
    </Panel>
  );
}
function ProposalRow({ p, names }: { p: Proposal; names: ReturnType<typeof useNames> }) {
  const o = obsOf(p);
  const proposed = p.proposed_node ?? p.candidate_node ?? p.teacher_node;
  return (
    <div className="panel" data-testid={`proposal-${p.content_id}`} style={{ padding: 6, display: "flex", gap: 8 }}>
      <Thumb id={p.content_id} size={84} />
      <div className="col" style={{ gap: 3, minWidth: 0, flex: 1 }}>
        <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
          <Badge kind={DEC_KIND[p.decision]}>{DECISION_LABEL[p.decision] ?? p.decision}</Badge>
          {p.cached && <Badge>cached</Badge>}
          {p.review_state && p.review_state !== "auto" && <Badge kind="info">{p.review_state}</Badge>}
          <span className="muted">#{p.content_id}</span>
        </div>
        <div>Automatic: <b>{names.name(p.trusted_node)}</b>{p.trusted_status ? <span className="muted"> ({p.trusted_status})</span> : null} {"\u2192"} Hybrid proposal: <b>{names.name(proposed)}</b></div>
        {p.human_node && <div><Badge kind="ok">Human decision (wins)</Badge> <b>{names.name(p.human_node)}</b></div>}
        {p.reason && <div className="muted">{p.reason}</div>}
        {o?.visible_content && <div className="muted">Visible: {o.visible_content}</div>}
        {!!p.contradictions?.length && <div>{p.contradictions.map((c) => <Badge key={c} kind="warn">{c}</Badge>)}</div>}
        {!!p.alternatives?.length && <div className="muted">Alternatives: {p.alternatives.map((a) => names.name(a)).join(", ")}</div>}
      </div>
    </div>
  );
}

// ------------------------------------------------------------------ Groups
function GroupsPanel({ run, names }: { run: HybridRunDetail; names: ReturnType<typeof useNames> }) {
  const [only, setOnly] = useState(true);
  const [open, setOpen] = useState<HGroup | null>(null);
  const q = useQuery({ queryKey: ["hybrid", "groups", run.id, only], queryFn: () => hybridApi.groups(run.id, { only_disagreements: only, limit: 40 }), retry: false });
  return (
    <Panel title="Unresolved and group review" testid="hybrid-groups" right={<label className="row"><input type="checkbox" checked={only} onChange={(e) => setOnly(e.target.checked)} />Disagreements only</label>}>
      <div className="notice" style={{ marginBottom: 6 }}>{SIMILAR_NOTE}</div>
      <Q q={q} empty={(d) => !d.groups.length}>{(d) => (
        <>
          {d.note && <div className="muted">{d.note}</div>}
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(340px, 1fr))", gap: 8 }}>
            {d.groups.map((g) => (
              <div className="panel" key={g.id} data-testid={`group-${g.id}`} style={{ padding: 8 }}>
                <div className="row" style={{ flexWrap: "wrap" }}><b>{fmtNum(g.size)} images</b>{!!g.disagreements && <Badge kind="warn">{g.disagreements} disagreements</Badge>}{!!g.exceptions?.length && <Badge kind="err">{g.exceptions.length} exceptions</Badge>}</div>
                <div className="row" style={{ flexWrap: "wrap", gap: 3, margin: "4px 0" }}>{g.representatives.slice(0, 5).map((i) => <Thumb key={i} id={i} size={64} />)}</div>
                <div>Target: <b>{names.name(g.target)}</b></div>
                <div className="muted">Automatic mix: {g.trusted && Object.keys(g.trusted).length ? Object.entries(g.trusted).map(([k, v]) => `${names.name(k)} ${v}`).join(", ") : "-"}</div>
                {g.decisions && <div className="row" style={{ flexWrap: "wrap", gap: 3 }}>{Object.entries(g.decisions).map(([k, v]) => <Badge key={k} kind={DEC_KIND[k as Decision]}>{DECISION_LABEL[k as Decision] ?? k}: {v}</Badge>)}</div>}
                {!!g.exceptions?.length && <div className="row" style={{ flexWrap: "wrap", gap: 3, marginTop: 4, outline: "2px solid var(--warn)", borderRadius: 4, padding: 2 }}>{g.exceptions.slice(0, 8).map((i) => <Thumb key={i} id={i} size={36} />)}</div>}
                <button className="btn sm primary" style={{ marginTop: 6 }} onClick={() => setOpen(g)}>Review group...</button>
              </div>
            ))}
          </div>
        </>
      )}</Q>
      {open && <GroupDialog runId={run.id} g={open} names={names} onClose={() => setOpen(null)} />}
    </Panel>
  );
}
function GroupDialog({ runId, g, names, onClose }: { runId: number; g: HGroup; names: ReturnType<typeof useNames>; onClose: () => void }) {
  const qc = useQueryClient();
  const toast = useToast();
  const [exc, setExc] = useState<number[]>(() => [...(g.exceptions ?? [])]);
  const [node, setNode] = useState(g.target ?? "");
  const exSet = new Set(g.exceptions ?? []);
  const m = useMutation({
    mutationFn: (action: "approve" | "reject" | "correct" | "leave") => hybridApi.reviewGroup(runId, { members: g.members, action, ...(action === "correct" ? { node } : {}), exclude: exc, group_id: g.id }),
    onSuccess: (r) => { toast("ok", `${fmtNum(r.updated)} updated, ${fmtNum(r.excluded)} excluded (${r.state})`); qc.invalidateQueries({ queryKey: ["hybrid", "groups"] }); qc.invalidateQueries({ queryKey: ["hybrid", "proposals"] }); qc.invalidateQueries({ queryKey: ["hybrid", "preview"] }); onClose(); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const run = (a: "approve" | "reject" | "correct" | "leave") => m.mutate(a);
  return (
    <Dialog wide title={`Group of ${g.size}: ${names.name(g.target)}`} onClose={onClose} footer={<>
      <button className="btn" onClick={onClose}>Close</button>
      <button className="btn" disabled={m.isPending} onClick={() => run("leave")}>Leave pending</button>
      <button className="btn danger" disabled={m.isPending} onClick={() => run("reject")}>Reject</button>
      <button className="btn" disabled={m.isPending || !node} onClick={() => run("correct")}>Correct to selected</button>
      <button className="btn primary" disabled={m.isPending || exc.length >= g.members.length} onClick={() => run("approve")}>Approve proposed classification</button></>}>
      <div className="col" style={{ gap: 8 }}>
        <div className="notice">{SIMILAR_NOTE}</div>
        <label className="row">Correct destination
          <select value={node} onChange={(e) => setNode(e.target.value)}>
            <option value="">Choose...</option>
            {names.nodes.map((n) => <option key={n.key} value={n.key}>{n.parent ? "\u00A0\u00A0" : ""}{n.name}</option>)}
          </select></label>
        {!!g.examples?.length && (
          <div className="col" style={{ gap: 2 }}>{g.examples.slice(0, 4).map((e) => <div key={e.content_id} className="muted">#{e.content_id}: {e.visible ?? "-"}{e.decision ? ` (${DECISION_LABEL[e.decision as Decision] ?? e.decision})` : ""}</div>)}</div>
        )}
        <div>Members: {fmtNum(g.members.length - exc.length)} included, {exc.length} excluded. Click a thumbnail to exclude or include it. Flagged exceptions start excluded.</div>
        <div className="row" style={{ flexWrap: "wrap", gap: 4, maxHeight: 300, overflow: "auto" }}>
          {g.members.map((id) => (
            <button key={id} onClick={() => setExc(toggle(exc, id))} aria-pressed={!exc.includes(id)} title={`#${id}${exSet.has(id) ? " (exception)" : ""}`}
              style={{ padding: 0, border: `2px solid ${exc.includes(id) ? "var(--err)" : exSet.has(id) ? "var(--warn)" : "var(--ok)"}`, borderRadius: 5, background: "none", opacity: exc.includes(id) ? 0.4 : 1, cursor: "pointer" }}>
              <Thumb id={id} size={56} />
            </button>
          ))}
        </div>
      </div>
    </Dialog>
  );
}

// ------------------------------------------------------------------ Preview
function PreviewPanel({ run, names }: { run: HybridRunDetail; names: ReturnType<typeof useNames> }) {
  const q = useQuery({ queryKey: ["hybrid", "preview", run.id], queryFn: () => hybridApi.preview(run.id), retry: false });
  const row = (key: string, before: number, after: number, indent: boolean, folder?: string) => (
    <tr key={key} style={before !== after ? { background: "var(--accent-bg)" } : undefined}>
      <td style={{ paddingLeft: indent ? 22 : undefined }} title={folder}>{names.name(key)}{folder ? <span className="muted"> {folder}</span> : null}</td>
      <td className="num">{fmtNum(before)}</td><td className="num">{fmtNum(after)}</td>
      <td className="num">{after - before === 0 ? "" : <b>{after > before ? "+" : ""}{fmtNum(after - before)}</b>}</td>
    </tr>
  );
  return (
    <Panel title="Before / after organization preview" testid="hybrid-preview">
      <Q q={q}>{(d) => (
        <div className="col" style={{ gap: 8 }}>
          {d.note && <div className="muted">{d.note}</div>}
          <div className="muted">{fmtNum(d.changed)} images would change automatic classification.</div>
          <table className="t"><thead><tr><th>Folder</th><th className="num">Before</th><th className="num">After</th><th className="num">Change</th></tr></thead>
            <tbody>{d.tree.flatMap((n) => [row(n.key, n.before, n.after, false, n.folder), ...(n.children ?? []).map((c) => row(c.key, c.before, c.after, true, c.folder))])}</tbody></table>
          {Object.keys(d.moves ?? {}).length > 0 && (
            <div><b>Top moves</b>
              <table className="t"><thead><tr><th>From to</th><th className="num">Images</th></tr></thead>
                <tbody>{Object.entries(d.moves).sort((a, b) => b[1] - a[1]).slice(0, 15).map(([k, v]) => {
                  const [a, b] = k.split(" -> ");
                  return <tr key={k}><td>{names.name(a)} {"\u2192"} {names.name(b)}<span className="muted"> ({arrow(k)})</span></td><td className="num">{fmtNum(v)}</td></tr>;
                })}</tbody></table>
            </div>
          )}
        </div>
      )}</Q>
    </Panel>
  );
}
