import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ApiError, api } from "../api/client";
import { Badge, errMsg, useToast, reasonText } from "./common";

const KIND_LABEL: Record<string, string> = {
  prompt: "matches prompt", negative: "negative prompt", detector: "detector", path: "folder/file name", examples: "your examples", advanced: "advanced re-check",
};

const TIER_KIND: Record<string, "ok" | "info" | "warn" | "err"> = { strong: "ok", possible: "info", review: "warn", rejected: "err" };

/** "Why these categories?" explanation for one image (GET /ai/explain/{id}); collapsed until opened. */
export default function ExplainPanel({ contentId }: { contentId: number }) {
  const [open, setOpen] = useState(false);
  const toast = useToast();
  const qc = useQueryClient();
  const q = useQuery({ queryKey: ["explain", contentId], queryFn: () => api.explain(contentId), enabled: open, retry: false });
  const analyze = useMutation({
    mutationFn: () => api.aiAnalyze([contentId], true),
    onSuccess: (j) => { toast("ok", `Detailed analysis job #${j.id} started (captions, OCR, re-check)`); qc.invalidateQueries({ queryKey: ["jobs"] }); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const missing = q.error instanceof ApiError && q.error.missing;
  return (
    <div className="sec" data-testid="explain">
      <div className="row"><h3 style={{ margin: 0 }}>Why these categories?</h3><div className="grow" />
        <button className="btn sm" onClick={() => setOpen(!open)}>{open ? "Hide" : "Explain"}</button>
        <button className="btn sm" disabled={analyze.isPending} onClick={() => analyze.mutate()} title="Caption, read text and re-check this image with the advanced models">Analyze in detail</button></div>
      {open && (q.isLoading ? <div className="faint">Loading...</div>
        : missing ? <div className="faint">Explanations need a newer backend.</div>
        : q.isError ? <div className="notice err">{errMsg(q.error)}</div>
        : q.data && (
          <div className="col" style={{ marginTop: 4 }}>
            {q.data.caption && <div><span className="faint">Caption: </span>{q.data.caption}</div>}
            {q.data.ocr_text && <div><span className="faint">Text found: </span><span className="mono" style={{ whiteSpace: "pre-wrap" }}>{q.data.ocr_text.slice(0, 400)}</span></div>}
            {q.data.people.length > 0 && <div><span className="faint">People: </span>{q.data.people.join(", ")}</div>}
            {q.data.categories.length === 0 && <div className="faint">No category evidence stored for this image.</div>}
            {q.data.categories.map((c) => (
              <div key={c.category_id} style={{ borderBottom: "1px dashed var(--line)", paddingBottom: 3 }}>
                <div className="row" style={{ gap: 4 }}>
                  <b>{c.name}</b><Badge kind={c.state === "confirmed" ? "ok" : c.state === "rejected" ? "err" : undefined}>{c.state}</Badge>
                  <span className="faint">{c.source}</span>
                  {c.tier && <Badge kind={TIER_KIND[c.tier]} title="Evidence tier from the category rules">{c.tier}</Badge>}
                  {c.conflict && <Badge kind="err" title="You assigned this by hand, but the rules say it does not belong">conflict</Badge>}
                  {c.stale && <Badge kind="warn" title="Rules or model changed since this was scored; re-apply the category">stale</Badge>}
                  <span className="grow" /><span className="mono" title="similarity share vs threshold; not a probability">{c.score.toFixed(2)} / {c.threshold.toFixed(2)}</span>
                </div>
                {(c.hard_reasons ?? []).length > 0 && <div className="err" style={{ marginLeft: 8 }}>Hard reasons: {reasonText(c.hard_reasons)}</div>}
                {c.signals.map((s, i) => (
                  <div key={i} className="row faint" style={{ gap: 4, marginLeft: 8 }}>
                    <span className={s.delta >= 0 ? "ok" : "err"} style={{ width: 44, textAlign: "right" }}>{s.delta >= 0 ? "+" : ""}{s.delta.toFixed(2)}</span>
                    <span>{KIND_LABEL[s.kind] ?? s.kind}</span><span className="muted">{s.label}</span>
                  </div>))}
              </div>))}
          </div>))}
    </div>
  );
}
