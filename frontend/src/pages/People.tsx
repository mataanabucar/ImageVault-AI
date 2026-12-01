import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { EyeOff, Eye, RefreshCw, Scissors, UserMinus, UserPlus } from "lucide-react";
import { ApiError, api, faceCropUrl } from "../api/client";
import type { Face, FaceCluster } from "../api/types";
import { Dialog, PageHead, errMsg, fmtNum, useToast } from "../components/common";

function Faces({ cluster, all, onClose }: { cluster: FaceCluster; all: FaceCluster[]; onClose: () => void }) {
  const qc = useQueryClient();
  const toast = useToast();
  const [tab, setTab] = useState<"faces" | "suggestions">("faces");
  const [sel, setSel] = useState<Set<number>>(new Set());
  const faces = useQuery({ queryKey: ["faces", cluster.id], queryFn: () => api.clusterFaces(cluster.id), retry: false });
  const sugg = useQuery({ queryKey: ["suggestions", cluster.id], queryFn: () => api.clusterSuggestions(cluster.id), retry: false, enabled: tab === "suggestions" });
  const suggMissing = sugg.error instanceof ApiError && sugg.error.missing;
  const refresh = () => { for (const k of ["faces", "clusters", "suggestions"]) qc.invalidateQueries({ queryKey: [k] }); };
  const fail = (e: unknown) => toast("err", errMsg(e));
  const assign = useMutation({ mutationFn: ({ f, c }: { f: number; c: number }) => api.assignFace(f, c), onSuccess: () => { refresh(); toast("ok", "Face reassigned"); }, onError: fail });
  const unassign = useMutation({ mutationFn: (f: number) => api.unassignFace(f), onSuccess: () => { refresh(); toast("ok", "Face removed from this person"); }, onError: fail });
  const ignore = useMutation({ mutationFn: ({ f, v }: { f: number; v: boolean }) => api.ignoreFace(f, v), onSuccess: (_r, a) => { refresh(); toast("ok", a.v ? "Face ignored" : "Face restored"); }, onError: fail });
  const split = useMutation({ mutationFn: () => api.splitCluster(cluster.id, [...sel]), onSuccess: () => { setSel(new Set()); refresh(); toast("ok", `Split ${sel.size} faces into a new person`); }, onError: fail });
  const toggle = (id: number) => setSel((s) => { const n = new Set(s); n.has(id) ? n.delete(id) : n.add(id); return n; });
  const list: Face[] = tab === "faces" ? faces.data ?? [] : sugg.data ?? [];
  return (
    <Dialog wide title={`Faces: ${cluster.name ?? `Person #${cluster.id}`}`} onClose={onClose}>
      <div className="tabs" style={{ marginBottom: 6 }}>
        <button className={tab === "faces" ? "on" : ""} onClick={() => setTab("faces")}>Faces ({fmtNum(faces.data?.length ?? cluster.face_count)})</button>
        <button className={tab === "suggestions" ? "on" : ""} onClick={() => setTab("suggestions")}>Suggestions</button>
      </div>
      {tab === "faces" && (
        <div className="row" style={{ marginBottom: 6, flexWrap: "wrap" }}>
          <button className="btn sm" disabled={sel.size === 0 || sel.size >= (faces.data?.length ?? 0) || split.isPending} onClick={() => split.mutate()}
            title="Move the selected faces into a new person"><Scissors size={11} /> Split {sel.size || ""} selected into new person</button>
          <button className="btn sm" onClick={() => setSel(new Set((faces.data ?? []).map((f) => f.id)))}>Select all</button>
          <button className="btn sm" disabled={sel.size === 0} onClick={() => setSel(new Set())}>Clear</button>
          <span className="faint">Tick the faces that are a different person, then split.</span>
        </div>)}
      {tab === "suggestions" && <div className="faint" style={{ marginBottom: 6 }}>Faces that look like this person but are in other groups or unassigned. Nothing is moved until you add them.</div>}
      {(tab === "faces" ? faces : sugg).isLoading && <div className="empty">Loading...</div>}
      {tab === "faces" && faces.isError && <div className="notice warn">Face list unavailable: {errMsg(faces.error)}</div>}
      {tab === "suggestions" && suggMissing && <div className="notice warn">Suggestions need a newer backend.</div>}
      {tab === "suggestions" && sugg.isError && !suggMissing && <div className="notice err">{errMsg(sugg.error)}</div>}
      {tab === "suggestions" && sugg.isSuccess && list.length === 0 && <div className="empty">No suggestions.</div>}
      <div className="tiles" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(130px, 1fr))" }}>
        {list.map((f) => (
          <div key={f.id} className="tile" style={{ padding: 4, opacity: f.ignored ? 0.5 : 1 }} data-face={f.id}>
            <div style={{ position: "relative" }}>
              <img src={f.crop_url || faceCropUrl(f.id)} alt="" style={{ width: "100%", aspectRatio: "1", objectFit: "cover" }} />
              {tab === "faces" && <input type="checkbox" aria-label="Select face" checked={sel.has(f.id)} onChange={() => toggle(f.id)} style={{ position: "absolute", top: 3, left: 3 }} />}
            </div>
            <div className="faint">det. score {f.score.toFixed(2)}{f.ignored ? " (ignored)" : ""}</div>
            {tab === "faces" ? (
              <>
                <select style={{ width: "100%" }} value={cluster.id} onChange={(e) => assign.mutate({ f: f.id, c: Number(e.target.value) })}>
                  {all.map((c) => <option key={c.id} value={c.id}>{c.name ?? `Person #${c.id}`}</option>)}
                </select>
                <div className="row" style={{ gap: 3, marginTop: 3 }}>
                  <button className="btn sm" title="Remove from this person (becomes unassigned)" onClick={() => unassign.mutate(f.id)}><UserMinus size={11} /></button>
                  <button className="btn sm" title={f.ignored ? "Stop ignoring" : "Ignore this face (not a person, or unwanted)"} onClick={() => ignore.mutate({ f: f.id, v: !f.ignored })}>{f.ignored ? <Eye size={11} /> : <EyeOff size={11} />}</button>
                </div>
              </>
            ) : (
              <button className="btn sm primary" style={{ width: "100%" }} onClick={() => assign.mutate({ f: f.id, c: cluster.id })}><UserPlus size={11} /> Add to this person</button>
            )}
          </div>))}
      </div>
    </Dialog>
  );
}

function Card({ c, onOpen }: { c: FaceCluster; onOpen: (c: FaceCluster) => void }) {
  const qc = useQueryClient();
  const toast = useToast();
  const [name, setName] = useState(c.name ?? "");
  const rename = useMutation({ mutationFn: () => api.renameCluster(c.id, name.trim()), onSuccess: () => { qc.invalidateQueries({ queryKey: ["clusters"] }); toast("ok", "Renamed"); }, onError: (e) => toast("err", errMsg(e)) });
  return (
    <div className="tile" style={{ padding: 6 }}>
      <div style={{ aspectRatio: "1", background: "var(--bg3)", cursor: "pointer" }} onClick={() => onOpen(c)}>
        {(c.cover_url || c.cover_face_id != null) && <img src={c.cover_url ?? faceCropUrl(c.cover_face_id!)} alt="" style={{ width: "100%", height: "100%", objectFit: "cover" }} />}
      </div>
      <div className="row" style={{ marginTop: 4 }}>
        <input className="grow" value={name} placeholder={`Person #${c.id}`} onChange={(e) => setName(e.target.value)} onKeyDown={(e) => e.key === "Enter" && name.trim() && rename.mutate()} />
        <button className="btn sm" disabled={!name.trim() || name === (c.name ?? "")} onClick={() => rename.mutate()}>Save</button>
      </div>
      <div className="muted">{fmtNum(c.face_count)} faces, {fmtNum(c.image_count)} images</div>
      <div className="row"><button className="btn sm" onClick={() => onOpen(c)}>Faces</button><Link className="btn sm" to={`/library?cluster=${c.id}`}>Images</Link></div>
    </div>
  );
}

export default function People() {
  const qc = useQueryClient();
  const toast = useToast();
  const q = useQuery({ queryKey: ["clusters"], queryFn: api.clusters, retry: false });
  const [open, setOpen] = useState<FaceCluster | null>(null);
  const [unnamedOnly, setUnnamedOnly] = useState(false);
  const missing = q.error instanceof ApiError && q.error.missing && q.error.status !== 0;
  const recluster = useMutation({
    mutationFn: api.recluster,
    onSuccess: (j) => { qc.invalidateQueries({ queryKey: ["jobs"] }); toast("ok", `Re-clustering job #${j.id} started. Names and faces you assigned are kept.`); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const list = (q.data ?? []).filter((c) => !unnamedOnly || !c.name);
  return (
    <div className="page">
      <PageHead title="People">
        <label className="chk"><input type="checkbox" checked={unnamedOnly} onChange={(e) => setUnnamedOnly(e.target.checked)} /> Unnamed only</label>
        <button className="btn" disabled={recluster.isPending} onClick={() => recluster.mutate()} title="Re-group all faces with the current settings; keeps names and faces you assigned yourself"><RefreshCw size={12} /> Re-cluster</button>
      </PageHead>
      {q.isLoading && <div className="empty">Loading...</div>}
      {missing && <div className="notice warn">Face grouping not enabled yet.</div>}
      {q.isError && !missing && <div className="notice err">{errMsg(q.error)}</div>}
      {q.data && q.data.length === 0 && <div className="empty">No face clusters yet. Enable face detection in Settings and run AI analysis (Categories).</div>}
      <div className="tiles" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(160px, 1fr))" }}>
        {list.map((c) => <Card key={c.id} c={c} onOpen={setOpen} />)}
      </div>
      {open && q.data && <Faces cluster={open} all={q.data} onClose={() => setOpen(null)} />}
    </div>
  );
}
