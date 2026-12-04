import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Cpu } from "lucide-react";
import { ApiError, api } from "../api/client";
import type { AiAction } from "../api/types";
import { Badge, errMsg, fmtNum, useToast } from "./common";
import { useGalleryState } from "./selection";

/** Fallback copy used only if the backend does not provide GET /ai/actions yet. */
const FALLBACK: AiAction[] = [
  { id: "reapply_rules", label: "Re-apply category rules", description: "Re-evaluates every category from stored analysis. Fast; your manual decisions are kept.", uses_cache: true, affected: 0 },
  { id: "analyze_pending", label: "Analyze new images", description: "Runs image analysis on images that have not been analysed yet.", uses_cache: false, affected: 0 },
];

/** One list of every AI processing action, with an honest cost badge and affected count. */
export default function AiActions({ categoryIds, compact }: { categoryIds?: number[]; compact?: boolean }) {
  const qc = useQueryClient();
  const toast = useToast();
  const sel = useGalleryState().ids;
  const q = useQuery({ queryKey: ["ai-actions", sel.length ? sel.slice(0, 5000) : null], queryFn: () => api.aiActions(sel), retry: false });
  const run = useMutation({
    mutationFn: (a: AiAction) => api.runAiAction(a.id, {
      content_ids: a.id === "reanalyze_selected" ? sel : undefined,
      category_ids: a.id === "reapply_rules" && categoryIds?.length ? categoryIds : undefined,
    }),
    onSuccess: (j, a) => { toast("ok", `${a.label} started (job #${j.id})`); qc.invalidateQueries({ queryKey: ["jobs"] }); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const missing = q.isError && q.error instanceof ApiError && q.error.missing;
  const actions = q.data ?? (missing ? FALLBACK : []);
  return (
    <div className="panel" data-testid="ai-actions">
      <div className="ph"><h3><Cpu size={13} /> AI actions</h3>{missing && <span className="muted">basic list (backend has no action list yet)</span>}</div>
      <div className="pb col">
        {q.isError && !missing && <div className="notice err">{errMsg(q.error)}</div>}
        {q.isLoading && <div className="muted">Loading...</div>}
        {actions.map((a) => {
          const needsSel = a.id === "reanalyze_selected";
          const disabled = run.isPending || (needsSel && sel.length === 0) || (a.affected === 0 && !missing && !needsSel && a.id !== "reapply_rules");
          return (
            <div key={a.id} className="row" data-action={a.id} style={{ alignItems: "flex-start", gap: 10 }}>
              <div className="grow col" style={{ gap: 2 }}>
                <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                  <b>{a.label}</b>
                  <Badge kind={a.uses_cache ? "ok" : "warn"}>{a.uses_cache ? "Uses cached analysis" : "Runs image analysis"}</Badge>
                  <span className="muted">{needsSel ? `${fmtNum(sel.length)} selected` : `${fmtNum(a.affected)} images affected`}</span>
                </div>
                {!compact && <div className="faint">{a.description}{needsSel && sel.length === 0 ? " Select images in the Library first." : ""}</div>}
              </div>
              <button className="btn sm primary" disabled={disabled} onClick={() => run.mutate(a)}>Run</button>
            </div>);
        })}
      </div>
    </div>
  );
}
