import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { ApiError, api, faceCropUrl } from "../api/client";
import type { FaceCluster } from "../api/types";
import { Dialog, PageHead, errMsg, fmtNum, useToast } from "../components/common";

function Faces({ cluster, all, onClose }: { cluster: FaceCluster; all: FaceCluster[]; onClose: () => void }) {
  const qc = useQueryClient();
  const toast = useToast();
  const faces = useQuery({ queryKey: ["faces", cluster.id], queryFn: () => api.clusterFaces(cluster.id), retry: false });
  const assign = useMutation({
    mutationFn: ({ f, c }: { f: number; c: number }) => api.assignFace(f, c),
    onSuccess: () => { qc.invalidateQueries({ queryKey: ["faces"] }); qc.invalidateQueries({ queryKey: ["clusters"] }); toast("ok", "Face reassigned"); },
    onError: (e) => toast("err", errMsg(e)),
  });
  return (
    <Dialog wide title={`Faces: ${cluster.name ?? `Person #${cluster.id}`}`} onClose={onClose}>
      {faces.isLoading && <div className="empty">Loading...</div>}
      {faces.isError && <div className="notice warn">Face list unavailable: {errMsg(faces.error)}</div>}
      <div className="tiles" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(120px, 1fr))" }}>
        {faces.data?.map((f) => (
          <div key={f.id} className="tile" style={{ padding: 4 }}>
            <img src={f.crop_url || faceCropUrl(f.id)} alt="" style={{ width: "100%", aspectRatio: "1", objectFit: "cover" }} />
            <div className="faint">det. score {f.score.toFixed(2)}</div>
            <select style={{ width: "100%" }} value={cluster.id} onChange={(e) => assign.mutate({ f: f.id, c: Number(e.target.value) })}>
              {all.map((c) => <option key={c.id} value={c.id}>{c.name ?? `Person #${c.id}`}</option>)}
            </select>
          </div>))}
      </div>
    </Dialog>
  );
}

function Card({ c, all, onOpen }: { c: FaceCluster; all: FaceCluster[]; onOpen: (c: FaceCluster) => void }) {
  const qc = useQueryClient();
  const toast = useToast();
  const [name, setName] = useState(c.name ?? "");
  const rename = useMutation({ mutationFn: () => api.renameCluster(c.id, name.trim()), onSuccess: () => { qc.invalidateQueries({ queryKey: ["clusters"] }); toast("ok", "Renamed"); }, onError: (e) => toast("err", errMsg(e)) });
  void all;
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
  const q = useQuery({ queryKey: ["clusters"], queryFn: api.clusters, retry: false });
  const [open, setOpen] = useState<FaceCluster | null>(null);
  const missing = q.error instanceof ApiError && q.error.missing && q.error.status !== 0;
  return (
    <div className="page">
      <PageHead title="People" />
      {q.isLoading && <div className="empty">Loading...</div>}
      {missing && <div className="notice warn">Face grouping not enabled yet.</div>}
      {q.isError && !missing && <div className="notice err">{errMsg(q.error)}</div>}
      {q.data && q.data.length === 0 && <div className="empty">No face clusters yet. Run AI analysis (Categories) with face detection enabled.</div>}
      <div className="tiles" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(160px, 1fr))" }}>
        {q.data?.map((c) => <Card key={c.id} c={c} all={q.data!} onOpen={setOpen} />)}
      </div>
      {open && q.data && <Faces cluster={open} all={q.data} onClose={() => setOpen(null)} />}
    </div>
  );
}
