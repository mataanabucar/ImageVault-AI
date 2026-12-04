import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api, previewUrl } from "../api/client";
import type { ImageDetail } from "../api/types";
import ExplainPanel from "./ExplainPanel";
import { DetailsOrganization } from "./OrgPanels";
import { Badge, Dialog, NotReady, fmtBytes, fmtDate, fmtDims, fmtScore } from "./common";

function KV({ k, v }: { k: string; v: React.ReactNode }) {
  if (v == null || v === "" || v === "-") return null;
  return (<><dt>{k}</dt><dd>{v}</dd></>);
}

const relPath = (p: string, root?: string) => (root && p.toLowerCase().startsWith(root.toLowerCase()) ? p.slice(root.length).replace(/^[\/]+/, "") : p);

function Detail({ d }: { d: ImageDetail }) {
  const srcs = useQuery({ queryKey: ["sources"], queryFn: api.sources, retry: false });
  const [big, setBig] = useState(false);
  const exif = Object.entries(d.exif ?? {});
  const qual = Object.entries(d.quality ?? {});
  return (
    <>
      <div className="sec">
        <img src={d.thumb_url} alt="" style={{ width: "100%", maxHeight: 240, objectFit: "contain", background: "var(--bg)", cursor: "zoom-in" }} onClick={() => setBig(true)} />
        <div className="row" style={{ marginTop: 4, flexWrap: "wrap" }}>
          <Badge>{d.format ?? "?"}</Badge><span>{fmtDims(d.width, d.height)}</span><span>{fmtBytes(d.size)}</span>
          {d.decode_status !== "ok" && <Badge kind="err" title={d.decode_error ?? ""}>decode: {d.decode_status}</Badge>}
        </div>
        <div className="row" style={{ marginTop: 4, flexWrap: "wrap" }}>
          <Link className="btn sm" to={`/search?similar=${d.content_id}`}>Find similar</Link>
          {d.dup_group_id != null && <Link className="btn sm" to={`/duplicates?group=${d.dup_group_id}`}>Duplicate group #{d.dup_group_id}</Link>}
        </div>
      </div>
      <div className="sec"><h3>Quality (heuristic)</h3>
        <dl>
          <KV k="Quality score" v={fmtScore(d.quality_score, 1)} />
          <KV k="Sharpness" v={fmtScore(d.sharpness, 1)} />
          <KV k="Noise" v={fmtScore(d.noise, 2)} />
          <KV k="JPEG quality est." v={d.jpeg_quality_est} />
          <KV k="Upscale score" v={fmtScore(d.upscale_score)} />
          <KV k="Watermark score" v={fmtScore(d.watermark_score)} />
          <KV k="AI-generated score" v={d.ai_generated_score != null ? `${fmtScore(d.ai_generated_score)} (unreliable heuristic)` : null} />
          <KV k="People / faces" v={d.people_count != null || d.face_count != null ? `${d.people_count ?? "-"} / ${d.face_count ?? "-"}` : null} />
          {qual.map(([k, v]) => <KV key={k} k={k} v={typeof v === "number" ? v.toFixed(2) : String(v)} />)}
        </dl>
      </div>
      <div className="sec"><h3>Categories</h3>
        {d.categories.length === 0 ? <span className="faint">None</span> : (
          <div className="col">{d.categories.map((c) => (
            <div key={c.category_id} className="row">
              <Badge kind={c.state === "confirmed" ? "ok" : c.state === "rejected" ? "err" : undefined}>{c.name}</Badge>
              <span className="faint">{c.source}/{c.state}</span>
              {c.score != null && <span className="muted" title="Cosine similarity, not a probability">similarity {c.score.toFixed(3)} (not probability)</span>}
            </div>))}
          </div>)}
      </div>
      <DetailsOrganization key={`org-${d.content_id}`} contentId={d.content_id} />
      <ExplainPanel key={d.content_id} contentId={d.content_id} />
      <div className="sec"><h3>Capture / camera</h3>
        <dl>
          <KV k="Captured" v={d.capture_time ? fmtDate(d.capture_time) : null} />
          <KV k="Camera" v={[d.camera_make, d.camera_model].filter(Boolean).join(" ")} />
          <KV k="Lens" v={d.lens} /><KV k="Software" v={d.software} />
          <KV k="GPS" v={d.gps_lat != null && d.gps_lon != null ? `${d.gps_lat.toFixed(5)}, ${d.gps_lon.toFixed(5)}` : null} />
          <KV k="Mode / depth" v={d.mode ? `${d.mode} / ${d.bit_depth ?? "?"} bit` : null} />
          <KV k="BLAKE3" v={<span className="mono">{d.blake3.slice(0, 20)}...</span>} />
        </dl>
      </div>
      <div className="sec"><h3>Files ({d.files.length})</h3>
        <div className="col">
          {d.files.map((f) => (
            <div key={f.id} style={{ borderBottom: "1px dashed var(--line)", paddingBottom: 4 }}>
              <div className="pathcell" title={f.path}>{relPath(f.path, srcs.data?.find((s) => s.id === f.source_id)?.path)}</div>
              <div className="row" style={{ flexWrap: "wrap", gap: 4 }}>
                <span className="muted">{fmtBytes(f.size)}</span>
                <Badge kind={f.origin === "user" ? "ok" : f.origin === "system" ? "err" : "warn"}>{f.origin}{f.origin_score != null ? ` ${f.origin_score.toFixed(2)}` : ""}</Badge>
                {f.excluded && <Badge kind="err" title={f.exclusion_rule ?? ""}>excluded</Badge>}
                {f.override && <Badge kind="info">override: {f.override}</Badge>}
                {f.ext_mismatch && <Badge kind="warn" title={`detected ${f.detected_format}`}>ext mismatch</Badge>}
                {f.status !== "ok" && <Badge kind="err" title={f.error ?? ""}>{f.status}</Badge>}
              </div>
              {f.origin_reasons.length > 0 && (
                <ul style={{ margin: "2px 0 0 14px", padding: 0 }} className="muted">
                  {f.origin_reasons.map((r, i) => <li key={i}>{Object.entries(r).map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : String(v)}`).join(", ")}</li>)}
                </ul>)}
            </div>))}
        </div>
        <div className="faint" style={{ marginTop: 4 }}>Origin confidence is an uncalibrated heuristic, not a probability.</div>
      </div>
      {exif.length > 0 && (
        <div className="sec"><h3>EXIF</h3><dl>{exif.map(([k, v]) => <KV key={k} k={k} v={typeof v === "object" ? JSON.stringify(v) : String(v)} />)}</dl></div>
      )}
      {big && (
        <Dialog wide title="Preview" onClose={() => setBig(false)}>
          <img src={previewUrl(d.content_id)} alt="" style={{ width: "100%", maxHeight: "70vh", objectFit: "contain" }} />
        </Dialog>)}
    </>
  );
}

export default function DetailsPanel({ contentId }: { contentId: number | null }) {
  const q = useQuery({ queryKey: ["content", contentId], queryFn: () => api.content(contentId!), enabled: contentId != null, retry: false });
  return (
    <aside className="details">
      {contentId == null && <div className="empty">Select an image to see details.</div>}
      {contentId != null && q.isLoading && <div className="empty">Loading...</div>}
      {q.isError && <div style={{ padding: 8 }}><NotReady error={q.error} /></div>}
      {q.data && <Detail d={q.data} />}
    </aside>
  );
}
