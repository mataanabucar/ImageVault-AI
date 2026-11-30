import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "../api/client";
import type { SettingsMap } from "../api/types";
import { Badge, NotReady, PageHead, Q, errMsg, fmtBytes, fmtDate, useTheme, useToast } from "../components/common";
import ResetPanel from "../components/ResetPanel";
import { ModelsPanel, PerformancePanel, ResourceControls } from "../components/PerformanceSettings";

function SettingField({ k, v, onChange }: { k: string; v: unknown; onChange: (v: unknown) => void }) {
  const label = k.replace(/_/g, " ");
  if (typeof v === "boolean") return <label className="chk"><input type="checkbox" checked={v} onChange={(e) => onChange(e.target.checked)} /> {label}</label>;
  if (typeof v === "number") return <label className="field">{label}<input type="number" step="any" value={v} onChange={(e) => onChange(e.target.value === "" ? 0 : Number(e.target.value))} /></label>;
  if (typeof v === "string") return <label className="field">{label}<input value={v} onChange={(e) => onChange(e.target.value)} /></label>;
  return <label className="field">{label} (JSON)<input value={JSON.stringify(v)} onChange={(e) => { try { onChange(JSON.parse(e.target.value)); } catch { /* ignore partial input */ } }} /></label>;
}

function SettingsForm() {
  const qc = useQueryClient();
  const toast = useToast();
  const q = useQuery({ queryKey: ["settings"], queryFn: api.settings, retry: false });
  const [draft, setDraft] = useState<SettingsMap>({});
  useEffect(() => { if (q.data) setDraft(q.data); }, [q.data]);
  const save = useMutation({
    mutationFn: () => {
      const changed: SettingsMap = {};
      for (const [k, v] of Object.entries(draft)) if (JSON.stringify(v) !== JSON.stringify(q.data?.[k])) changed[k] = v;
      return api.putSettings(changed);
    },
    onSuccess: (d) => { qc.setQueryData(["settings"], d); toast("ok", "Settings saved"); },
    onError: (e) => toast("err", errMsg(e)),
  });
  return (
    <div className="panel">
      <div className="ph"><h3>Resource limits and preferences</h3><div className="grow" /><button className="btn primary" disabled={save.isPending || !q.data} onClick={() => save.mutate()}>Save</button></div>
      <div className="pb">
        <Q q={q}>{() => <div className="form-grid">{Object.entries(draft).map(([k, v]) => <SettingField key={k} k={k} v={v} onChange={(nv) => setDraft({ ...draft, [k]: nv })} />)}</div>}</Q>
      </div>
    </div>
  );
}

function Hardware() {
  const sys = useQuery({ queryKey: ["system"], queryFn: api.system, retry: false, refetchInterval: 5000 });
  const health = useQuery({ queryKey: ["health"], queryFn: api.health, retry: false });
  const ai = useQuery({ queryKey: ["aistatus"], queryFn: api.aiStatus, retry: false });
  const m = sys.data;
  return (
    <div className="panel">
      <div className="ph"><h3>Hardware and runtime</h3></div>
      <div className="pb">
        {sys.isError ? <NotReady error={sys.error} /> : m && (
          <table className="t"><tbody>
            <tr><td>CPU</td><td>{m.cpu_count} threads, {m.cpu_pct.toFixed(0)}% now</td></tr>
            <tr><td>RAM</td><td>{fmtBytes(m.ram_used_mb * 1048576)} / {fmtBytes(m.ram_total_mb * 1048576)} (app {fmtBytes(m.process_rss_mb * 1048576)})</td></tr>
            <tr><td>GPU</td><td>{m.gpu.name ?? "none"} {m.gpu.cuda_available ? <Badge kind="ok">CUDA</Badge> : <Badge>CPU only</Badge>} driver {m.gpu.driver ?? "-"}, torch {m.gpu.torch_version ?? "-"}</td></tr>
            <tr><td>VRAM</td><td>{m.gpu.vram_used_mb ?? "-"} / {m.gpu.vram_total_mb ?? "-"} MB</td></tr>
            <tr><td>Loaded models</td><td>{m.loaded_models.join(", ") || "none"}</td></tr>
            {ai.data && <tr><td>AI</td><td>{ai.data.model} on {ai.data.device}, batch {ai.data.batch_size}{ai.data.fp16 ? ", fp16" : ""}</td></tr>}
            {health.data && <><tr><td>Data directory</td><td className="mono">{health.data.data_dir}</td></tr><tr><td>Database</td><td className="mono">{health.data.db_path}</td></tr><tr><td>Version</td><td>{health.data.version}</td></tr></>}
          </tbody></table>)}
      </div>
    </div>
  );
}

function ActivityLog() {
  const [level, setLevel] = useState("");
  const q = useQuery({ queryKey: ["activity", level], queryFn: () => api.activity(level || undefined, 300), retry: false, refetchInterval: 5000 });
  return (
    <div className="panel">
      <div className="ph"><h3>Activity log</h3>
        <select value={level} onChange={(e) => setLevel(e.target.value)}><option value="">All levels</option><option>DEBUG</option><option>INFO</option><option>WARNING</option><option>ERROR</option></select>
      </div>
      <Q q={q} empty={(d) => d.length === 0}>{(list) => (
        <div style={{ maxHeight: 420, overflow: "auto" }}>
          <table className="t"><thead><tr><th>Time</th><th>Level</th><th>Component</th><th>Message</th></tr></thead>
            <tbody>{list.map((a) => (
              <tr key={a.id}><td style={{ whiteSpace: "nowrap" }}>{fmtDate(a.ts)}</td>
                <td><Badge kind={/err/i.test(a.level) ? "err" : /warn/i.test(a.level) ? "warn" : undefined}>{a.level}</Badge></td><td>{a.component}</td>
                <td>{a.message}{a.data && <div className="faint mono">{JSON.stringify(a.data)}</div>}</td></tr>))}</tbody></table>
        </div>)}
      </Q>
    </div>
  );
}

function JobErrorsPanel() {
  const jobs = useQuery({ queryKey: ["jobs", 50], queryFn: () => api.jobs(50), retry: false });
  const bad = jobs.data?.filter((j) => j.error_count > 0) ?? [];
  const [id, setId] = useState<number | null>(null);
  const sel = id ?? bad[0]?.id ?? null;
  const errs = useQuery({ queryKey: ["joberrors", sel], queryFn: () => api.jobErrors(sel!), enabled: sel != null, retry: false });
  return (
    <div className="panel">
      <div className="ph"><h3>Job errors</h3>
        <select value={sel ?? ""} onChange={(e) => setId(Number(e.target.value))}>
          {bad.length === 0 && <option value="">no jobs with errors</option>}
          {bad.map((j) => <option key={j.id} value={j.id}>#{j.id} {j.kind} ({j.error_count} errors)</option>)}
        </select>
      </div>
      {errs.data && (
        <div style={{ maxHeight: 300, overflow: "auto" }}>
          <table className="t"><thead><tr><th>Time</th><th>Stage</th><th>Path</th><th>Error</th></tr></thead>
            <tbody>{errs.data.map((e) => <tr key={e.id}><td>{fmtDate(e.created_at)}</td><td>{e.stage}</td><td className="pathcell">{e.path}</td><td className="err">{e.error}</td></tr>)}</tbody></table>
        </div>)}
    </div>
  );
}

export default function SettingsPage() {
  const [theme, setTheme] = useTheme();
  return (
    <div className="page">
      <PageHead title="Settings and Activity" />
      <div className="panel"><div className="ph"><h3>Appearance</h3></div><div className="pb row">
        <span>Theme</span>
        <button className={`btn ${theme === "dark" ? "active" : ""}`} onClick={() => setTheme("dark")}>Dark</button>
        <button className={`btn ${theme === "light" ? "active" : ""}`} onClick={() => setTheme("light")}>Light</button>
      </div></div>
      <PerformancePanel />
      <ResourceControls />
      <ModelsPanel />
      <details className="panel"><summary className="ph" style={{ cursor: "pointer" }}><h3>Advanced settings (all values)</h3></summary><SettingsForm /></details>
      <Hardware />
      <ActivityLog />
      <JobErrorsPanel />
      <ResetPanel />
    </div>
  );
}
