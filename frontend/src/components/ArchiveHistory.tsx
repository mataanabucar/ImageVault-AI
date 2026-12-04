import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ApiError, api } from "../api/client";
import type { ArchiveHistoryPlan, ManagedArchive } from "../api/types";
import { Badge, ConfirmDialog, NotReady, errMsg, fmtBytes, fmtDate, fmtNum, useToast } from "./common";

const STATE_KIND: Record<string, "ok" | "warn" | "err" | "info" | undefined> = { completed: "ok", failed: "err", interrupted: "err", running: "info", previewed: undefined, superseded: undefined };

export default function ArchiveHistoryView({ archive, onClose }: { archive: ManagedArchive; onClose: () => void }) {
  const toast = useToast();
  const qc = useQueryClient();
  const [undo, setUndo] = useState<ArchiveHistoryPlan | null>(null);
  const q = useQuery({ queryKey: ["archive-history", archive.id], queryFn: () => api.archiveHistory(archive.id), retry: false });
  const refresh = () => { qc.invalidateQueries({ queryKey: ["archive-history", archive.id] }); qc.invalidateQueries({ queryKey: ["archives"] }); };
  const undoM = useMutation({
    mutationFn: (id: number) => api.archiveUndo(archive.id, id),
    onSuccess: () => { setUndo(null); toast("info", "Undo started. Copies are moved to quarantine, never deleted."); refresh(); },
    onError: (e) => { setUndo(null); toast("err", errMsg(e)); },
  });
  const restoreM = useMutation({
    mutationFn: (id: number) => api.archiveRestore(archive.id, id),
    onSuccess: () => { toast("ok", "File restored."); refresh(); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const h = q.data ?? { plans: [], quarantine: [] };
  return (
    <div className="panel" data-testid="archive-history">
      <div className="ph"><h3>History - {archive.name}</h3><div className="grow" /><button className="btn sm" onClick={onClose}>Back to archives</button></div>
      <div className="pb col">
        {q.isError && (q.error instanceof ApiError && q.error.missing ? <div className="notice warn">History is not available yet on this backend.</div> : <NotReady error={q.error} />)}
        {q.isLoading && <div className="muted">Loading...</div>}
        {q.data && <>
          <h3>Sync plans</h3>
          <table className="t"><thead><tr><th>Plan</th><th>State</th><th>Created</th><th>Executed</th><th>Counts</th><th></th></tr></thead>
            <tbody>
              {h.plans.length === 0 && <tr><td colSpan={6} className="faint">No plans yet.</td></tr>}
              {h.plans.map((p) => (
                <tr key={p.id}><td>#{p.id}</td><td><Badge kind={STATE_KIND[p.state]}>{p.state}</Badge></td><td>{fmtDate(p.created_at)}</td><td>{fmtDate(p.executed_at)}</td>
                  <td className="muted">{Object.entries(p.summary ?? {}).filter(([k, n]) => typeof n === "number" && n > 0 && !k.includes("bytes")).map(([k, n]) => `${n} ${k}`).join(", ")}</td>
                  <td>{p.undoable && <button className="btn sm" disabled={undoM.isPending} onClick={() => setUndo(p)}>Undo</button>}</td></tr>))}
            </tbody></table>
          <h3>Quarantine</h3>
          <div className="faint">Files removed from the archive wait here. Nothing in quarantine has been deleted.</div>
          <table className="t"><thead><tr><th>File</th><th className="num">Size</th><th>Plan</th><th>When</th><th></th></tr></thead>
            <tbody>
              {h.quarantine.length === 0 && <tr><td colSpan={5} className="faint">Quarantine is empty.</td></tr>}
              {h.quarantine.map((e, i) => {
                const id = e.entry_id;
                return (
                  <tr key={id ?? i}><td className="pathcell">{e.rel_path}</td><td className="num">{fmtBytes(e.size)}</td><td>{e.plan_id != null ? `#${e.plan_id}` : "-"}</td><td>{fmtDate(e.quarantined_at)}</td>
                    <td><button className="btn sm" disabled={id == null || restoreM.isPending} onClick={() => id != null && restoreM.mutate(id)}>Restore</button></td></tr>);
              })}
            </tbody></table>
          <div className="muted">{fmtNum(h.quarantine.length)} files in quarantine</div>
        </>}
      </div>
      {undo && (
        <ConfirmDialog title={`Undo plan #${undo.id}`} confirmLabel="Undo this plan" danger onConfirm={() => undoM.mutate(undo.id)} onClose={() => setUndo(null)}>
          <p>Moves, renames and quarantines from this plan are reversed. Files that the plan copied are moved to quarantine, never deleted. Files changed outside ImageVault since then are left alone.</p>
        </ConfirmDialog>)}
    </div>
  );
}
