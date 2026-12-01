import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, PowerOff, Trash2 } from "lucide-react";
import { ApiError, api } from "../api/client";
import type { AiModel } from "../api/types";
import { Badge, ConfirmDialog, errMsg, fmtBytes, useToast } from "./common";
import { JobProgress } from "./jobs";
import { useJobs } from "./jobs";
import { ModelsPanel } from "./PerformanceSettings";

const SELECTABLE = new Set(["classifier", "captions"]);

export default function ModelManager() {
  const qc = useQueryClient();
  const toast = useToast();
  const q = useQuery({ queryKey: ["aimodels"], queryFn: api.aiModels, retry: false, refetchInterval: 5000 });
  const jobs = useJobs();
  const installs = jobs.data?.filter((j) => j.kind === "model_install" && ["queued", "running"].includes(j.state)) ?? [];
  const [rm, setRm] = useState<AiModel | null>(null);
  const refresh = () => { qc.invalidateQueries({ queryKey: ["aimodels"] }); qc.invalidateQueries({ queryKey: ["system"] }); qc.invalidateQueries({ queryKey: ["settings"] }); qc.invalidateQueries({ queryKey: ["jobs"] }); };
  const err = (e: unknown) => toast("err", errMsg(e));
  const install = useMutation({ mutationFn: (id: string) => api.installModel(id), onSuccess: (j) => { toast("info", `Download job #${j.id} started`); refresh(); }, onError: err });
  const unload = useMutation({ mutationFn: api.unloadModels, onSuccess: (r) => { toast("ok", r.unloaded.length ? `Unloaded ${r.unloaded.join(", ")}` : "No model was loaded"); refresh(); }, onError: err });
  const select = useMutation({ mutationFn: (m: AiModel) => api.selectModel(m.role, m.id), onSuccess: () => { toast("ok", "Model selected. Existing results of other models are kept; re-run AI analysis to use it."); refresh(); }, onError: err });
  const remove = useMutation({ mutationFn: (id: string) => api.removeModel(id), onSuccess: (r) => { toast("ok", `Removed, freed ${fmtBytes(r.freed_bytes)}`); refresh(); }, onError: err });

  if (q.isError && q.error instanceof ApiError && q.error.missing) {
    return (<><div className="notice warn">The model manager endpoint (/ai/models) is not available on this backend yet; showing the read-only list.</div><ModelsPanel /></>);
  }
  const models = q.data ?? [];
  const vramLoaded = models.filter((m) => m.loaded).reduce((a, m) => a + (m.vram_gb ?? 0), 0);
  return (
    <div className="panel" data-testid="model-manager">
      <div className="ph"><h3>AI model manager</h3>
        <span className="muted">only one large model is loaded at a time{vramLoaded ? `; loaded now ~${vramLoaded.toFixed(1)} GB VRAM` : ""}</span><div className="grow" />
        <button className="btn sm" disabled={unload.isPending || !models.some((m) => m.loaded)} onClick={() => unload.mutate()} title="Free GPU memory"><PowerOff size={11} /> Unload all</button></div>
      <div className="pb col">
        {q.isError && <div className="notice err">{errMsg(q.error)}</div>}
        {installs.map((j) => <JobProgress key={j.id} job={j} />)}
        <table className="t"><thead><tr><th>Model</th><th>Role</th><th>Status</th><th className="num">Size</th><th className="num">VRAM</th><th>Licence</th><th>Measured</th><th /></tr></thead>
          <tbody>{models.map((m) => (
            <tr key={m.id} data-model={m.id}>
              <td className="mono">{m.id}</td><td>{m.role}<div className="faint">{m.stage}</div></td>
              <td><div className="row" style={{ gap: 3, flexWrap: "wrap" }}>
                {m.installed ? <Badge kind="ok">installed</Badge> : <Badge>not installed</Badge>}
                {m.active && <Badge kind="accent">in use</Badge>}{m.loaded && <Badge kind="info">loaded</Badge>}
                <span className="faint">{m.status}</span></div></td>
              <td className="num">{fmtBytes(m.size_bytes)}</td><td className="num">{m.vram_gb != null ? `${m.vram_gb} GB` : "-"}</td>
              <td>{m.license}</td><td className="muted">{m.measured ?? ""}</td>
              <td><div className="row" style={{ gap: 3 }}>
                {!m.installed && <button className="btn sm primary" disabled={install.isPending || installs.length > 0} onClick={() => install.mutate(m.id)}><Download size={11} /> Install</button>}
                {m.installed && !m.active && SELECTABLE.has(m.role) && <button className="btn sm" disabled={select.isPending} onClick={() => select.mutate(m)}>Use</button>}
                {m.installed && <button className="btn sm danger" disabled={!m.removable || m.active} title={m.active ? "In use: select another model first" : !m.removable ? "Removal is disabled for this model (shared or protected)" : "Remove from disk"} onClick={() => setRm(m)}><Trash2 size={11} /></button>}
              </div></td>
            </tr>))}
            {q.isSuccess && models.length === 0 && <tr><td colSpan={8} className="faint">No models listed.</td></tr>}
          </tbody></table>
        <span className="faint">Downloads need an internet connection; everything else runs locally. Results are cached per image and model and never mixed between models.</span>
      </div>
      {rm && <ConfirmDialog title="Remove model" confirmLabel="Remove model" danger onConfirm={() => remove.mutate(rm.id)} onClose={() => setRm(null)}>
        <p>Remove <b className="mono">{rm.id}</b> from disk ({fmtBytes(rm.size_bytes)})? Stored results remain, but you must download it again to analyse new images with it.</p></ConfirmDialog>}
    </div>
  );
}
