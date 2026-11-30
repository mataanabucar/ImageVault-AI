import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import type { SystemMetrics } from "../api/types";
import { NotReady, PageHead, Q, Sparkline, fmtBytes, fmtDate, fmtNum } from "../components/common";
import { JobProgress, activeJobOf, useJobs } from "../components/jobs";
import { LiveStages } from "../components/PerformanceSettings";

const N = 60;
type Hist = { cpu: number[]; ram: number[]; gpu: number[]; vram: number[]; disk: number[]; ips: number[] };
const push = (a: number[], v: number) => [...a.slice(-(N - 1)), v];

function Metric({ label, value, data, max, color }: { label: string; value: string; data: number[]; max?: number; color?: string }) {
  return (
    <div className="tile">
      <div className="l">{label}</div>
      <div className="row"><div className="v" style={{ fontSize: 16 }}>{value}</div><div className="grow" /><Sparkline data={data} max={max} color={color} w={110} h={26} /></div>
    </div>
  );
}

export default function Dashboard() {
  const stats = useQuery({ queryKey: ["stats"], queryFn: api.stats, refetchInterval: 5000, retry: false });
  const sys = useQuery({ queryKey: ["system"], queryFn: api.system, refetchInterval: 2000, retry: false });
  const jobs = useJobs();
  const job = activeJobOf(jobs.data);
  const [h, setH] = useState<Hist>({ cpu: [], ram: [], gpu: [], vram: [], disk: [], ips: [] });
  const last = useRef(0);
  useEffect(() => {
    const m: SystemMetrics | undefined = sys.data;
    if (!m || sys.dataUpdatedAt === last.current) return;
    last.current = sys.dataUpdatedAt;
    setH((p) => ({
      cpu: push(p.cpu, m.cpu_pct),
      ram: push(p.ram, m.ram_total_mb ? (m.ram_used_mb / m.ram_total_mb) * 100 : 0),
      gpu: push(p.gpu, m.gpu.utilization_pct ?? 0),
      vram: push(p.vram, m.gpu.vram_total_mb ? ((m.gpu.vram_used_mb ?? 0) / m.gpu.vram_total_mb) * 100 : 0),
      disk: push(p.disk, m.disk_read_mb_s + m.disk_write_mb_s),
      ips: push(p.ips, m.images_per_sec),
    }));
  }, [sys.dataUpdatedAt, sys.data]);
  const m = sys.data;

  return (
    <div className="page">
      <PageHead title="Dashboard" />
      <Q q={stats}>{(s) => (
        <>
          <div className="tiles">
            <div className="tile"><div className="l">Files discovered</div><div className="v">{fmtNum(s.files_discovered)}</div><div className="s">{fmtNum(s.files_included)} included, {s.sources} sources</div></div>
            <div className="tile"><div className="l">Unique images</div><div className="v">{fmtNum(s.unique_contents)}</div><div className="s">{fmtBytes(s.total_bytes)} total</div></div>
            <div className="tile"><div className="l">Exact duplicate files</div><div className="v">{fmtNum(s.exact_duplicate_files)}</div><div className="s">{fmtBytes(s.recoverable_bytes_exact)} recoverable</div></div>
            <div className="tile"><div className="l">Visual groups (confirmed)</div><div className="v">{fmtNum(s.visual_groups_confirmed)}</div><div className="s">{fmtNum(s.visual_groups_uncertain)} uncertain (review), {fmtBytes(s.recoverable_bytes_visual)} recoverable</div></div>
            <div className="tile"><div className="l">Excluded files</div><div className="v">{fmtNum(s.excluded_files)}</div><div className="s">{fmtNum(s.excluded_dirs)} excluded folders</div></div>
            <div className="tile"><div className="l">Uncertain origin</div><div className="v">{fmtNum(s.uncertain_origin)}</div><div className="s">needs review</div></div>
            <div className="tile"><div className="l">Recoverable storage</div><div className="v">{fmtBytes(s.recoverable_bytes_exact + s.recoverable_bytes_visual)}</div><div className="s">exact + confirmed visual (nothing deleted)</div></div>
            <div className="tile"><div className="l">Corrupt / errors</div><div className="v">{fmtNum(s.corrupt_files)} / {fmtNum(s.errors)}</div><div className="s">AI {fmtNum(s.ai_done)} done, {fmtNum(s.ai_pending)} pending</div></div>
          </div>
          <div className="faint">Last scan: {fmtDate(s.last_scan_at)}</div>
        </>
      )}</Q>

      <div className="grid2">
        <div className="panel">
          <div className="ph"><h3>Active job</h3></div>
          <div className="pb">
            {jobs.isError ? <NotReady error={jobs.error} /> : job ? <JobProgress job={job} /> : <div className="muted">No job running. Start a scan from Sources.</div>}
          </div>
        </div>
        <div className="panel">
          <div className="ph"><h3>System (live, 2 s)</h3>{m && m.loaded_models.length > 0 && <span className="muted">models: {m.loaded_models.join(", ")}</span>}</div>
          <div className="pb">
            {sys.isError ? <NotReady error={sys.error} /> : !m ? <div className="muted">Loading...</div> : (
              <div className="grid2">
                <Metric label={`CPU (${m.cpu_count} threads)`} value={`${m.cpu_pct.toFixed(0)}%`} data={h.cpu} max={100} />
                <Metric label={`RAM ${fmtBytes(m.ram_used_mb * 1048576)} / ${fmtBytes(m.ram_total_mb * 1048576)}`} value={`${((m.ram_used_mb / m.ram_total_mb) * 100).toFixed(0)}%`} data={h.ram} max={100} color="var(--info)" />
                <Metric label={`GPU ${m.gpu.name ?? "n/a"}`} value={m.gpu.utilization_pct != null ? `${m.gpu.utilization_pct.toFixed(0)}%` : "-"} data={h.gpu} max={100} color="var(--ok)" />
                <Metric label={`VRAM ${m.gpu.vram_used_mb ?? "-"} / ${m.gpu.vram_total_mb ?? "-"} MB`} value={m.gpu.vram_total_mb ? `${(((m.gpu.vram_used_mb ?? 0) / m.gpu.vram_total_mb) * 100).toFixed(0)}%` : "-"} data={h.vram} max={100} color="var(--warn)" />
                <Metric label={`Disk R ${m.disk_read_mb_s.toFixed(1)} / W ${m.disk_write_mb_s.toFixed(1)} MB/s`} value={`${(m.disk_read_mb_s + m.disk_write_mb_s).toFixed(1)}`} data={h.disk} />
                <Metric label="Images/s" value={m.images_per_sec.toFixed(1)} data={h.ips} color="var(--accent)" />
              </div>
            )}
          </div>
        </div>
      </div>

      <Q q={stats}>{(s) => {
        const entries = Object.entries(s.formats).sort((a, b) => b[1] - a[1]);
        const max = Math.max(1, ...entries.map((e) => e[1]));
        return (
          <div className="panel">
            <div className="ph"><h3>Format breakdown</h3></div>
            <div className="pb">
              {entries.length === 0 ? <div className="muted">No images indexed yet.</div> : (
                <table className="t"><tbody>
                  {entries.map(([f, c]) => (
                    <tr key={f}><td style={{ width: 80 }}>{f}</td><td style={{ width: "70%" }}><div className="bar"><i style={{ width: `${(c / max) * 100}%` }} /></div></td><td className="num">{fmtNum(c)}</td></tr>
                  ))}
                </tbody></table>
              )}
            </div>
          </div>
        );
      }}</Q>
      <LiveStages />
    </div>
  );
}
