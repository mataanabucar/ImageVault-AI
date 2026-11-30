import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Gauge, Play, Sparkles, Workflow } from "lucide-react";
import { api } from "../api/client";
import type { PerformanceOverview, SettingsMap } from "../api/types";
import { Badge, errMsg, fmtNum, isActiveJob, useToast } from "./common";
import { JobProgress } from "./jobs";

type Section = Record<string, unknown>;
const num = (v: unknown, d = 0) => (typeof v === "number" ? v : Number(v ?? d));

function Row({ label, hint, children }: { label: string; hint?: string; children: React.ReactNode }) {
  return <label className="field" title={hint}>{label}{children}{hint && <span className="faint" style={{ fontSize: 10 }}>{hint}</span>}</label>;
}

/** Profiles, hardware recommendation and the built-in quick benchmark. */
export function PerformancePanel() {
  const qc = useQueryClient();
  const toast = useToast();
  const ov = useQuery({ queryKey: ["performance"], queryFn: api.performance, retry: false });
  const [jobId, setJobId] = useState<number | null>(null);
  const job = useQuery({ queryKey: ["job", jobId], queryFn: () => api.job(jobId!), enabled: jobId != null,
    refetchInterval: (q) => (q.state.data && !isActiveJob(q.state.data.state) ? false : 1000) });
  useEffect(() => { if (job.data && !isActiveJob(job.data.state)) qc.invalidateQueries({ queryKey: ["performance"] }); }, [job.data?.state]); // eslint-disable-line react-hooks/exhaustive-deps
  const apply = useMutation({ mutationFn: (profile: string) => api.applyProfile(profile),
    onSuccess: () => { for (const k of ["performance", "settings"]) qc.invalidateQueries({ queryKey: [k] }); toast("ok", "Performance profile applied"); },
    onError: (e) => toast("err", errMsg(e)) });
  const bench = useMutation({ mutationFn: api.startBenchmark, onSuccess: (j) => setJobId(j.id), onError: (e) => toast("err", errMsg(e)) });
  const d: PerformanceOverview | undefined = ov.data;
  if (!d) return <div className="panel"><div className="ph"><h3>Performance</h3></div><div className="pb muted">{ov.isError ? errMsg(ov.error) : "Loading..."}</div></div>;
  const hw = d.hardware, rec = d.recommendation;
  return (
    <div className="panel">
      <div className="ph"><h3><Gauge size={13} /> Performance</h3>
        <span className="muted">{hw.cpu_threads} CPU threads, {hw.ram_gb} GB RAM{hw.gpu ? `, ${hw.gpu} (${hw.vram_gb} GB)` : ", no GPU"}{hw.cuda ? "" : " - AI runs on the CPU"}</span>
      </div>
      <div className="pb col">
        <div className="tiles">
          {d.profiles.map((p) => {
            const l = p.limits as Section, pr = p.prefs as Section;
            const active = d.active_profile === p.id;
            return (
              <div key={p.id} className="tile" style={active ? { borderColor: "var(--accent)" } : undefined}>
                <div className="row" style={{ gap: 4 }}><b>{p.label}</b>{rec.profile === p.id && <Badge kind="ok">recommended</Badge>}{active && <Badge kind="accent">active</Badge>}</div>
                <div className="s">{num(l.cpu_workers)} CPU workers, {num(l.scan_cpu_slots) || "auto"} parallel images</div>
                <div className="s">RAM {num(l.ram_budget_gb)} GB, VRAM {num(l.gpu_memory_budget_gb)} GB, AI batch {num(l.ai_batch_size)}</div>
                <div className="s">faces {num(pr.face_detection_max_side)} px, captions {num(pr.caption_beams) === 1 ? "fast" : "accurate"}</div>
                <button className="btn sm" style={{ marginTop: 4 }} disabled={apply.isPending || active} onClick={() => apply.mutate(p.id)}>{active ? "Active" : "Apply"}</button>
              </div>);
          })}
        </div>
        <div className="notice"><b>Recommendation: {rec.label}.</b> {rec.reasons.join("; ")}.
          <button className="btn sm" style={{ marginLeft: 8 }} disabled={apply.isPending} onClick={() => apply.mutate("recommended")}><Sparkles size={11} /> Apply recommended</button></div>
        <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
          <button className="btn" disabled={bench.isPending || (job.data != null && isActiveJob(job.data.state))} onClick={() => bench.mutate()}><Play size={12} /> Run quick benchmark (~1 min)</button>
          <span className="faint">Measures image-analysis scaling on your CPU and AI throughput on your GPU with synthetic images (your files are not read), then tunes the recommendation.</span>
        </div>
        {job.data && isActiveJob(job.data.state) && <JobProgress job={job.data} />}
        {d.benchmark && (
          <div className="grid2">
            <table className="t"><thead><tr><th>Parallel images</th><th className="num">Images/s (analysis)</th></tr></thead>
              <tbody>{d.benchmark.scan_scaling.map((r) => <tr key={r.slots}><td>{r.slots}</td><td className="num">{r.images_per_s}</td></tr>)}</tbody></table>
            <table className="t"><thead><tr><th>AI batch</th><th className="num">Images/s (embedding)</th></tr></thead>
              <tbody>{d.benchmark.gpu_batch.length ? d.benchmark.gpu_batch.map((r) => <tr key={r.batch}><td>{r.batch}</td><td className="num">{r.images_per_s}</td></tr>) : <tr><td colSpan={2} className="faint">No CUDA GPU</td></tr>}</tbody></table>
          </div>)}
        {d.benchmark && <div className="faint">Last benchmark {d.benchmark.at.replace("T", " ").slice(0, 16)}.</div>}
      </div>
    </div>
  );
}

/** Friendly resource, model and workflow controls (writes the same settings as the advanced editor). */
export function ResourceControls() {
  const qc = useQueryClient();
  const toast = useToast();
  const s = useQuery({ queryKey: ["settings"], queryFn: api.settings, retry: false });
  const ov = useQuery({ queryKey: ["performance"], queryFn: api.performance, retry: false });
  const [limits, setLimits] = useState<Section | null>(null);
  const [prefs, setPrefs] = useState<Section | null>(null);
  useEffect(() => {
    const data = s.data as SettingsMap | undefined;
    if (data) { setLimits({ ...(data.limits as Section) }); setPrefs({ ...(data.prefs as Section) }); }
  }, [s.data]);
  const save = useMutation({
    mutationFn: () => api.putSettings({ limits: limits!, prefs: { ...prefs!, performance_profile: "custom" } }),
    onSuccess: (d) => { qc.setQueryData(["settings"], d); qc.invalidateQueries({ queryKey: ["performance"] }); toast("ok", "Settings saved (custom profile)"); },
    onError: (e) => toast("err", errMsg(e)),
  });
  if (!limits || !prefs) return null;
  const hw = ov.data?.hardware;
  const L = (k: string, v: unknown) => setLimits({ ...limits, [k]: v });
  const P = (k: string, v: unknown) => setPrefs({ ...prefs, [k]: v });
  const maxThreads = hw?.cpu_threads ?? 32;
  return (
    <div className="panel">
      <div className="ph"><h3>Resources, models and workflow</h3><div className="grow" />
        <button className="btn primary" disabled={save.isPending} onClick={() => save.mutate()}>Save</button></div>
      <div className="pb col">
        <div className="form-grid">
          <Row label={`RAM budget: ${num(limits.ram_budget_gb)} GB`} hint="Caps parallel image analysis and AI memory">
            <input type="range" min={2} max={Math.max(4, Math.floor(hw?.ram_gb ?? 16))} step={0.5} value={num(limits.ram_budget_gb)} onChange={(e) => L("ram_budget_gb", Number(e.target.value))} /></Row>
          <Row label={`VRAM budget: ${num(limits.gpu_memory_budget_gb)} GB`} hint="GPU memory the AI models may use">
            <input type="range" min={0.5} max={Math.max(1, hw?.vram_gb ?? 8)} step={0.5} value={num(limits.gpu_memory_budget_gb)} onChange={(e) => L("gpu_memory_budget_gb", Number(e.target.value))} /></Row>
          <Row label={`CPU workers: ${num(limits.cpu_workers)}`} hint="Duplicate verification and analysis threads">
            <input type="range" min={1} max={maxThreads} value={num(limits.cpu_workers)} onChange={(e) => L("cpu_workers", Number(e.target.value))} /></Row>
          <Row label={`Parallel images while scanning: ${num(limits.scan_cpu_slots) || "auto"}`} hint="0 = automatic (CPU workers, limited by the RAM budget)">
            <input type="range" min={0} max={maxThreads} value={num(limits.scan_cpu_slots)} onChange={(e) => L("scan_cpu_slots", Number(e.target.value))} /></Row>
          <Row label={`SSD read workers: ${num(limits.ssd_scan_workers)}`} hint="Concurrent file reads per SSD source">
            <input type="range" min={1} max={16} value={num(limits.ssd_scan_workers)} onChange={(e) => L("ssd_scan_workers", Number(e.target.value))} /></Row>
          <Row label={`Hard-disk read workers: ${num(limits.hdd_scan_workers)}`} hint="1 keeps hard disks reading sequentially (recommended)">
            <input type="range" min={1} max={4} value={num(limits.hdd_scan_workers)} onChange={(e) => L("hdd_scan_workers", Number(e.target.value))} /></Row>
          <Row label={`AI batch size: ${num(limits.ai_batch_size)} (adaptive up to ${num(limits.ai_max_batch_size)})`} hint="Starting batch; grows on success and halves on GPU out-of-memory">
            <input type="range" min={1} max={128} value={num(limits.ai_batch_size)} onChange={(e) => L("ai_batch_size", Number(e.target.value))} /></Row>
          <Row label="Face detection resolution" hint="Higher finds more small faces in group photos; reads source files for images with people">
            <select value={num(prefs.face_detection_max_side)} onChange={(e) => P("face_detection_max_side", Number(e.target.value))}>
              <option value={384}>Thumbnails only (fastest)</option><option value={640}>640 px</option><option value={1024}>1024 px (default)</option><option value={1280}>1280 px</option></select></Row>
          <Row label="Caption decoding" hint="Accurate: beam search. Fast: 38 % faster, slightly more invented objects">
            <select value={num(prefs.caption_beams)} onChange={(e) => P("caption_beams", Number(e.target.value))}>
              <option value={3}>Accurate (beam 3)</option><option value={1}>Fast (greedy)</option></select></Row>
          <Row label="Inference runtime" hint="Alternatives were benchmarked; see the release notes">
            <select value={String(prefs.inference_runtime)} onChange={(e) => P("inference_runtime", e.target.value)}>
              <option value="pytorch">PyTorch CUDA FP16 (stable)</option></select></Row>
        </div>
        <div className="row" style={{ gap: 14, flexWrap: "wrap" }}>
          <label className="chk"><input type="checkbox" checked={Boolean(limits.allow_gpu)} onChange={(e) => L("allow_gpu", e.target.checked)} /> Use the GPU</label>
          <label className="chk"><input type="checkbox" checked={Boolean(limits.use_fp16)} onChange={(e) => L("use_fp16", e.target.checked)} /> FP16 inference</label>
        </div>
        <div className="col" style={{ gap: 4 }}>
          <b><Workflow size={12} /> Automatic workflow after each scan</b>
          <div className="row" style={{ gap: 14, flexWrap: "wrap" }}>
            <label className="chk"><input type="checkbox" checked={Boolean(prefs.auto_detect_duplicates)} onChange={(e) => P("auto_detect_duplicates", e.target.checked)} /> Detect and verify duplicates</label>
            <label className="chk"><input type="checkbox" checked={Boolean(prefs.auto_classify)} onChange={(e) => P("auto_classify", e.target.checked)} /> Classify new images and update search</label>
            <label className="chk"><input type="checkbox" checked={Boolean(prefs.face_grouping_enabled)} onChange={(e) => P("face_grouping_enabled", e.target.checked)} /> Detect and group faces</label>
          </div>
          <span className="faint">The workflow prepares the duplicate review queue. It never approves uncertain groups and never starts a copy.</span>
        </div>
      </div>
    </div>
  );
}

export function ModelsPanel() {
  const ov = useQuery({ queryKey: ["performance"], queryFn: api.performance, retry: false });
  const models = ov.data?.models ?? [];
  return (
    <div className="panel">
      <div className="ph"><h3>Local AI models</h3><span className="muted">only one large model is loaded at a time; results are cached per image and model</span></div>
      <table className="t"><thead><tr><th>Model</th><th>Role</th><th>Status</th><th>Licence</th><th className="num">Download</th><th>Measured</th></tr></thead>
        <tbody>{models.map((m) => (
          <tr key={m.id}><td className="mono">{m.id}</td><td>{m.role}</td>
            <td><Badge kind={m.status.startsWith("default") ? "ok" : undefined}>{m.status}</Badge></td><td>{m.license}</td>
            <td className="num">{m.download_gb} GB</td><td className="muted">{m.measured}</td></tr>))}</tbody></table>
    </div>
  );
}

/** Live per-stage metrics of the running (or last) job. */
export function LiveStages() {
  const q = useQuery({ queryKey: ["stages"], queryFn: api.stages, refetchInterval: 2000, retry: false });
  const stages = Object.entries(q.data?.stages ?? {}).filter(([, v]) => v.items > 0 || v.busy_s > 0.05)
    .sort((a, b) => b[1].busy_s - a[1].busy_s);
  return (
    <div className="panel">
      <div className="ph"><h3>Processing stages (current or last job)</h3>{q.data && <span className="muted">{Math.round(q.data.elapsed_s)} s</span>}</div>
      {stages.length === 0 ? <div className="pb muted">No stage metrics yet.</div> : (
        <table className="t"><thead><tr><th>Stage</th><th className="num">Items</th><th className="num">ms / item</th><th className="num">Items/s (per worker)</th><th className="num">Busy s</th></tr></thead>
          <tbody>{stages.map(([name, v]) => (
            <tr key={name}><td className="mono">{name}</td><td className="num">{fmtNum(v.items)}</td><td className="num">{v.ms_per_item ?? "-"}</td>
              <td className="num">{v.items_per_busy_s ?? "-"}</td><td className="num">{v.busy_s.toFixed(1)}</td></tr>))}</tbody></table>)}
    </div>
  );
}
