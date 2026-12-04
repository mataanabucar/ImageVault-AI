import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { projectsApi, isProjectActive, STEP_LABELS } from "../api/projects";
import type { ProjectPreset } from "../api/projects";
import { Badge, ConfirmDialog, Dialog, NotReady, PageHead, errMsg, fmtDate, useToast } from "../components/common";

const FALLBACK_PRESETS: ProjectPreset[] = [
  { id: "quick_tidy", name: "Quick tidy", description: "Find duplicates and sort into folders. Fastest." },
  { id: "full_organize", name: "Full organize", description: "Duplicates, categories, faces and text search." },
  { id: "product_catalog", name: "Product catalog", description: "Group product shots by category with strict duplicate review." },
];

export function PresetChoice({ presets, value, onChange }: { presets: ProjectPreset[]; value: string; onChange: (id: string) => void }) {
  return (
    <div className="tiles" role="radiogroup" aria-label="Project preset">
      {presets.map((p) => (
        <button key={p.id} role="radio" aria-checked={value === p.id} className={`choice ${value === p.id ? "selected" : ""}`} onClick={() => onChange(p.id)}>
          <b>{p.name}</b><span className="muted">{p.description}</span>
        </button>))}
    </div>
  );
}

function NewProject({ onClose }: { onClose: () => void }) {
  const toast = useToast();
  const nav = useNavigate();
  const qc = useQueryClient();
  const presets = useQuery({ queryKey: ["project-presets"], queryFn: projectsApi.presets, retry: false });
  const list = presets.data?.length ? presets.data : FALLBACK_PRESETS;
  const [name, setName] = useState("");
  const [preset, setPreset] = useState("");
  const chosen = preset || list[0]?.id || "";
  const create = useMutation({
    mutationFn: () => projectsApi.create({ name: name.trim(), preset: chosen }),
    onSuccess: (p) => { qc.invalidateQueries({ queryKey: ["projects"] }); nav(`/projects/${p.id}`); },
    onError: (e) => toast("err", errMsg(e)),
  });
  return (
    <Dialog title="New organization project" wide onClose={onClose} footer={<>
      <button className="btn" onClick={onClose}>Cancel</button>
      <button className="btn primary" disabled={!name.trim() || create.isPending} onClick={() => create.mutate()}>Create and continue</button></>}>
      <div className="col">
        <label className="field">Project name<input autoFocus value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Family photos 2024" onKeyDown={(e) => { if (e.key === "Enter" && name.trim()) create.mutate(); }} /></label>
        <div className="muted">Start from a preset. You can change every setting in the next steps.</div>
        <PresetChoice presets={list} value={chosen} onChange={setPreset} />
      </div>
    </Dialog>
  );
}

export default function Projects() {
  const toast = useToast();
  const qc = useQueryClient();
  const [params, setParams] = useSearchParams();
  const [creating, setCreating] = useState(params.get("new") === "1");
  const [del, setDel] = useState<{ id: number; name: string } | null>(null);
  useEffect(() => { if (params.get("new") === "1") { setCreating(true); setParams({}, { replace: true }); } }, [params, setParams]);
  const q = useQuery({ queryKey: ["projects"], queryFn: projectsApi.list, retry: false, refetchInterval: 10000 });
  const remove = useMutation({
    mutationFn: (id: number) => projectsApi.remove(id),
    onSuccess: () => { setDel(null); qc.invalidateQueries({ queryKey: ["projects"] }); },
    onError: (e) => { setDel(null); toast("err", errMsg(e)); },
  });
  const list = q.data ?? [];
  return (
    <div className="page">
      <PageHead title="Organization projects"><button className="btn primary" onClick={() => setCreating(true)}>New project</button></PageHead>
      <div className="notice">A project walks you through sources, processing, review and a verified archive. Prefer to work directly? Every step is also available as its own page in the sidebar.</div>
      {q.isError && <NotReady error={q.error} />}
      {q.isLoading && <div className="muted">Loading...</div>}
      {q.data && list.length === 0 && (
        <div className="empty-cta"><b>No projects yet</b><span className="muted">Create one to be guided from your folders to an organized, verified archive.</span>
          <button className="btn primary" onClick={() => setCreating(true)}>New project</button></div>)}
      {list.length > 0 && (
        <div className="panel"><table className="t">
          <thead><tr><th>Name</th><th>Step</th><th>Status</th><th>Updated</th><th /></tr></thead>
          <tbody>{list.map((p) => (
            <tr key={p.id}>
              <td><Link to={`/projects/${p.id}`}><b>{p.name}</b></Link></td>
              <td>{STEP_LABELS.find((s) => s[0] === p.step)?.[1] ?? p.step}</td>
              <td><Badge kind={isProjectActive(p) ? "info" : "ok"}>{isProjectActive(p) ? "In progress" : "Done"}</Badge></td>
              <td className="muted">{fmtDate(p.updated_at)}</td>
              <td style={{ textAlign: "right" }}>
                <Link className="btn sm primary" to={`/projects/${p.id}`}>{isProjectActive(p) ? "Continue" : "Open"}</Link>{" "}
                <button className="btn sm danger" onClick={() => setDel({ id: p.id, name: p.name })}>Remove</button></td>
            </tr>))}</tbody></table></div>)}
      {creating && <NewProject onClose={() => setCreating(false)} />}
      {del && (
        <ConfirmDialog title={`Remove project ${del.name}`} confirmLabel="Remove project" danger onConfirm={() => remove.mutate(del.id)} onClose={() => setDel(null)}>
          <p>Only the project record is removed. Your images, library and archives are not touched.</p>
        </ConfirmDialog>)}
    </div>
  );
}
