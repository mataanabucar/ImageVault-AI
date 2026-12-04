import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { api } from "../../api/client";
import type { ImageDetail } from "../../api/types";
import ExplainPanel from "../ExplainPanel";
import { DetailsOrganization } from "../OrgPanels";
import { Badge, NotReady, errMsg, fmtBytes, fmtDims, useToast } from "../common";

function Categories({ d, onChanged }: { d: ImageDetail; onChanged: () => void }) {
  const toast = useToast();
  const fb = useMutation({
    mutationFn: (v: { id: number; verdict: "confirm" | "reject" }) => api.categoryFeedback(v.id, d.content_id, v.verdict),
    onSuccess: (_r, v) => { toast("ok", v.verdict === "confirm" ? "Category confirmed" : "Category assignment rejected"); onChanged(); },
    onError: (e) => toast("err", errMsg(e)),
  });
  return (
    <div className="sec"><h3>Category assignments</h3>
      {d.categories.length === 0 ? <span className="faint">None</span> : (
        <div className="col" style={{ gap: 4 }}>{d.categories.map((c) => (
          <div key={c.category_id} className="row" style={{ flexWrap: "wrap", gap: 4 }}>
            <Badge kind={c.state === "confirmed" ? "ok" : c.state === "rejected" ? "err" : undefined}>{c.name}</Badge>
            <span className="faint">{c.source}/{c.state}</span>
            <span className="grow" style={{ flex: 1 }} />
            <button className="btn sm" disabled={fb.isPending || c.state === "confirmed"} onClick={() => fb.mutate({ id: c.category_id, verdict: "confirm" })}>Confirm</button>
            <button className="btn sm danger" disabled={fb.isPending || c.state === "rejected"} onClick={() => fb.mutate({ id: c.category_id, verdict: "reject" })}>Reject</button>
          </div>))}
        </div>)}
    </div>
  );
}

function Eligibility({ d, onChanged }: { d: ImageDetail; onChanged: () => void }) {
  const toast = useToast();
  const ids = d.files.map((f) => f.id);
  const anyExcluded = d.files.some((f) => f.excluded);
  const m = useMutation({
    mutationFn: (action: "include" | "exclude") => api.override({ file_ids: ids, action }),
    onSuccess: (_r, a) => { toast("ok", a === "exclude" ? "Excluded from organizing" : "Restored (included)"); onChanged(); },
    onError: (e) => toast("err", errMsg(e)),
  });
  return (
    <div className="sec"><h3>Eligibility</h3>
      <div className="row" style={{ flexWrap: "wrap" }}>
        {anyExcluded ? <Badge kind="err">excluded</Badge> : <Badge kind="ok">eligible</Badge>}
        {anyExcluded
          ? <button className="btn sm" disabled={m.isPending} onClick={() => m.mutate("include")}>Restore</button>
          : <button className="btn sm danger" disabled={m.isPending} onClick={() => m.mutate("exclude")}>Exclude</button>}
        <Link className="btn sm" to="/exclusions">Open exclusions</Link>
      </div>
    </div>
  );
}

function DupRelationships({ groupId, contentId }: { groupId: number; contentId: number }) {
  const q = useQuery({ queryKey: ["dupgroup", groupId], queryFn: () => api.dupGroup(groupId), retry: false });
  return (
    <div className="sec"><h3>Duplicate group #{groupId}</h3>
      {q.isLoading && <span className="faint">Loading...</span>}
      {q.isError && <NotReady error={q.error} />}
      {q.data && (
        <div className="col" style={{ gap: 4 }}>
          <div className="row" style={{ flexWrap: "wrap" }}><Badge>{q.data.kind}</Badge><Badge kind={q.data.status === "uncertain" ? "warn" : "ok"}>{q.data.status}</Badge><span className="muted">confidence {q.data.confidence.toFixed(2)}</span></div>
          {q.data.members.map((m) => (
            <div key={m.content_id} className="row" style={{ gap: 6, outline: m.content_id === contentId ? "1px solid var(--accent)" : undefined }}>
              <img src={m.thumb_url} alt="" width={36} height={36} style={{ objectFit: "cover" }} loading="lazy" />
              <div className="col" style={{ gap: 0, flex: 1, minWidth: 0 }}>
                <span>#{m.content_id} {m.format ?? ""} {fmtDims(m.width, m.height)} {fmtBytes(m.size)}</span>
                <span className="faint">{m.relation}{m.recommended ? " | recommended" : ""}{m.user_keep ? " | kept" : ""}</span>
              </div>
              <Badge kind={m.role === "master" || m.role === "keep" ? "ok" : undefined}>{m.role}</Badge>
            </div>))}
          <Link className="btn sm" to={`/duplicates?group=${groupId}`}>Open in Duplicates</Link>
        </div>)}
    </div>
  );
}

function Similar({ contentId }: { contentId: number }) {
  const [go, setGo] = useState(false);
  const q = useQuery({ queryKey: ["review-similar", contentId], queryFn: () => api.searchImageById(contentId, undefined, 12), enabled: go, retry: false });
  return (
    <div className="sec"><h3>Find similar</h3>
      <div className="row"><button className="btn sm" onClick={() => setGo(true)} disabled={q.isFetching}>{q.isFetching ? "Searching..." : "Find similar here"}</button>
        <Link className="btn sm" to={`/search?similar=${contentId}`}>Open in Search</Link></div>
      {q.isError && <NotReady error={q.error} />}
      {q.data && (q.data.items.length === 0 ? <div className="faint">No similar images.</div> : (
        <div className="row" style={{ flexWrap: "wrap", gap: 3, marginTop: 4 }}>
          {q.data.items.map((i) => <Link key={i.content_id} to={`/search?similar=${i.content_id}`} title={`#${i.content_id}`}><img src={i.thumb_url} alt="" width={52} height={52} style={{ objectFit: "cover" }} loading="lazy" /></Link>)}
        </div>))}
    </div>
  );
}

/** In-place actions for one image; never navigates away unless a link is clicked. */
export default function ImageActionsPanel({ contentId }: { contentId: number | null }) {
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["content", contentId], queryFn: () => api.content(contentId!), enabled: contentId != null, retry: false });
  const refresh = () => { for (const k of ["content", "organization", "dupgroup", "review-summary", "review-center-summary", "review-items"]) qc.invalidateQueries({ queryKey: [k] }); };
  return (
    <aside className="details" aria-label="Image actions" style={{ width: 340, flexShrink: 0 }}>
      {contentId == null && <div className="empty">Select an item to act on it here.</div>}
      {contentId != null && q.isLoading && <div className="empty">Loading...</div>}
      {q.isError && <div style={{ padding: 8 }}><NotReady error={q.error} /></div>}
      {q.data && (
        <>
          <div className="sec">
            <img src={q.data.thumb_url} alt="" style={{ width: "100%", maxHeight: 200, objectFit: "contain", background: "var(--bg)" }} />
            <div className="row" style={{ marginTop: 4, flexWrap: "wrap" }}><Badge>{q.data.format ?? "?"}</Badge><span>{fmtDims(q.data.width, q.data.height)}</span><span>{fmtBytes(q.data.size)}</span>
              {q.data.decode_status !== "ok" && <Badge kind="err" title={q.data.decode_error ?? ""}>decode: {q.data.decode_status}</Badge>}</div>
            {q.data.files[0] && <div className="pathcell" title={q.data.files[0].path}>{q.data.files[0].path}</div>}
          </div>
          <Categories d={q.data} onChanged={refresh} />
          <DetailsOrganization key={`org-${q.data.content_id}`} contentId={q.data.content_id} />
          <div className="sec"><h3>Archive copy</h3>
            <div className="faint">Category and naming changes appear in the next archive preview.</div>
            <Link className="btn sm" style={{ marginTop: 4 }} to="/archives">Open archive plan</Link></div>
          <Eligibility d={q.data} onChanged={refresh} />
          {q.data.dup_group_id != null && <DupRelationships groupId={q.data.dup_group_id} contentId={q.data.content_id} />}
          <Similar key={`sim-${q.data.content_id}`} contentId={q.data.content_id} />
          <ExplainPanel key={q.data.content_id} contentId={q.data.content_id} />
        </>)}
    </aside>
  );
}
