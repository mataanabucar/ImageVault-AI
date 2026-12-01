import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ShieldCheck, Undo2 } from "lucide-react";
import { api } from "../api/client";
import type { BulkReviewPreview, DerivativeClass } from "../api/types";
import { Badge, Dialog, errMsg, fmtBytes, fmtDate, fmtDims, fmtNum, useToast } from "./common";

export const CLASS_LABEL: Record<DerivativeClass, string> = {
  archival_master: "Archival master",
  compressed_derivative: "Compressed derivative",
  web_optimized_derivative: "Web-optimized derivative",
  resized_derivative: "Resized derivative",
  upscaled_derivative: "Upscaled derivative",
  exact_duplicate: "Exact duplicate",
  equivalent_quality_duplicate: "Equivalent-quality duplicate",
  meaningful_variant: "Meaningful variant",
  uncertain_match: "Uncertain match",
};
export const CLASS_KIND: Record<DerivativeClass, "ok" | "warn" | "info" | "accent" | undefined> = {
  archival_master: "ok", meaningful_variant: "info", uncertain_match: "warn",
  compressed_derivative: undefined, web_optimized_derivative: undefined, resized_derivative: undefined,
  upscaled_derivative: undefined, exact_duplicate: undefined, equivalent_quality_duplicate: undefined,
};
const REDUNDANT: DerivativeClass[] = ["compressed_derivative", "web_optimized_derivative", "resized_derivative", "upscaled_derivative", "exact_duplicate", "equivalent_quality_duplicate"];

/** Settings saved before the equivalent-quality class existed hold exactly the five older classes. */
function withEquivalent(s: Set<string>): Set<string> {
  const legacy = REDUNDANT.filter((c) => c !== "equivalent_quality_duplicate");
  if (s.size === legacy.length && legacy.every((c) => s.has(c))) s.add("equivalent_quality_duplicate");
  return s;
}

/** Bulk review of high-confidence redundant derivatives: preview -> explicit confirmation -> apply (undoable).
 *  Only records archive-exclusion decisions; never removes or modifies source files. */
export default function BulkReview({ onClose }: { onClose: () => void }) {
  const qc = useQueryClient();
  const toast = useToast();
  const settings = useQuery({ queryKey: ["settings"], queryFn: api.settings, retry: false });
  const prefs = (settings.data as { prefs?: Record<string, unknown> } | undefined)?.prefs ?? {};
  const [minConf, setMinConf] = useState<number | null>(null);
  const [classes, setClasses] = useState<Set<string> | null>(null);
  const [incProt, setIncProt] = useState<boolean | null>(null);
  const effMin = minConf ?? Number(prefs.bulk_review_min_confidence ?? 0.9);
  const effClasses = classes ?? withEquivalent(new Set(String(prefs.bulk_review_classes ?? REDUNDANT.join(",")).split(",").filter(Boolean)));
  const effProt = incProt ?? Boolean(prefs.bulk_review_include_protected ?? true);
  const [preview, setPreview] = useState<BulkReviewPreview | null>(null);
  const [ack, setAck] = useState(false);
  const [typed, setTyped] = useState("");
  const batches = useQuery({ queryKey: ["bulkbatches"], queryFn: api.bulkBatches, retry: false });

  const req = useMemo(() => ({ min_confidence: effMin, classes: [...effClasses], include_protected: effProt }), [effMin, effClasses, effProt]);
  const doPreview = useMutation({
    mutationFn: () => api.bulkPreview(req),
    onSuccess: (p) => { setPreview(p); setAck(false); setTyped(""); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const refresh = () => {
    for (const k of ["dupsummary", "dupgroups", "dupgroup", "bulkbatches", "stats"]) qc.invalidateQueries({ queryKey: [k] });
  };
  const apply = useMutation({
    mutationFn: () => api.bulkApply({ ...req, token: preview!.token, confirm: true }),
    onSuccess: (r) => { toast("ok", `${fmtNum(r.items_excluded)} derivatives excluded from the archive in ${fmtNum(r.groups_updated)} groups (batch ${r.batch_id})`); setPreview(null); refresh(); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const undo = useMutation({
    mutationFn: (id: string) => api.bulkUndo(id),
    onSuccess: (r) => { toast("ok", `Undo: ${r.restored} groups restored${r.skipped_changed ? `, ${r.skipped_changed} skipped (changed manually since)` : ""}`); refresh(); },
    onError: (e) => toast("err", errMsg(e)),
  });
  const changed = () => setPreview(null);
  const n = preview?.total_items ?? 0;
  const canApply = !!preview && n > 0 && ack && typed.trim() === String(n) && !apply.isPending;

  return (
    <Dialog title="Bulk review: exclude redundant derivatives from the archive" onClose={onClose} wide footer={
      <>
        <span className="faint grow">Source files are never removed, moved or modified. Excluded copies are simply not copied into the consolidated archive. Undo is available below.</span>
        <button className="btn" onClick={onClose}>Close</button>
        <button className="btn" disabled={doPreview.isPending} onClick={() => doPreview.mutate()}>{preview ? "Refresh preview" : "Preview"}</button>
        <button className="btn danger solid" disabled={!canApply} onClick={() => apply.mutate()}>Exclude {fmtNum(n)} from archive</button>
      </>}>
      <div className="col" style={{ gap: 8 }}>
        <div className="row" style={{ flexWrap: "wrap", gap: 12 }}>
          <label className="field" style={{ minWidth: 260 }}>Minimum confidence (heuristic): {effMin.toFixed(2)}
            <input type="range" min={0.5} max={1} step={0.01} value={effMin} onChange={(e) => { setMinConf(Number(e.target.value)); changed(); }} />
          </label>
          <label className="chk" title="Protected = inside an active website/project. Protected assets are never planned for removal; excluding them from the archive does not touch them.">
            <input type="checkbox" checked={effProt} onChange={(e) => { setIncProt(e.target.checked); changed(); }} /> Include protected project/website assets in archive exclusion
          </label>
        </div>
        <div className="row" style={{ flexWrap: "wrap", gap: 10 }}>
          <span className="muted">Classes:</span>
          {REDUNDANT.map((c) => (
            <label key={c} className="chk"><input type="checkbox" checked={effClasses.has(c)} onChange={(e) => {
              const s = new Set(effClasses); e.target.checked ? s.add(c) : s.delete(c); setClasses(s); changed();
            }} />{CLASS_LABEL[c]}</label>))}
        </div>
        <div className="faint">Covers verified exact, recompressed, format-converted, resized and equivalent-quality duplicates. Never included: archival masters, meaningful variants (edits, crops, bursts, RAW/JPEG pairs), uncertain matches and uncertain groups. Close contenders with a quality trade-off stay below the default confidence threshold. Defaults are configurable in Settings (bulk_review_*).</div>

        {preview && (
          <>
            <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
              <Badge kind="accent">{fmtNum(preview.total_items)} derivatives</Badge>
              <Badge>{fmtNum(preview.total_groups)} groups</Badge>
              <Badge kind="ok">{fmtBytes(preview.total_bytes)} not copied to archive</Badge>
              {preview.skipped_low_confidence > 0 && <Badge kind="warn">{fmtNum(preview.skipped_low_confidence)} below confidence</Badge>}
              {preview.skipped_protected > 0 && <Badge kind="info">{fmtNum(preview.skipped_protected)} protected skipped</Badge>}
              {preview.skipped_uncertain_groups > 0 && <Badge kind="warn">{fmtNum(preview.skipped_uncertain_groups)} uncertain groups need manual review</Badge>}
              {(preview.skipped_stale_groups ?? 0) > 0 && <Badge kind="warn">{fmtNum(preview.skipped_stale_groups ?? 0)} groups from an older analysis: Re-analyze duplicates first</Badge>}
            </div>
            <div style={{ maxHeight: 340, overflow: "auto", border: "1px solid var(--line)" }}>
              <table className="t">
                <thead><tr><th>Group</th><th>Archival master (kept)</th><th>Excluded from archive</th><th className="num">Bytes</th></tr></thead>
                <tbody>
                  {preview.groups.map((g) => (
                    <tr key={g.group_id}>
                      <td>#{g.group_id}</td>
                      <td><div className="row" style={{ gap: 6 }}><img src={g.master_thumb_url} alt="" width={48} height={48} style={{ objectFit: "cover" }} /><span className="pathcell">{g.master_path}</span></div></td>
                      <td>{g.exclude.map((e) => (
                        <div key={e.content_id} className="row" style={{ gap: 6, marginBottom: 2 }}>
                          <img src={e.thumb_url} alt="" width={40} height={40} style={{ objectFit: "cover" }} />
                          <div className="col" style={{ gap: 1 }}>
                            <div className="row" style={{ gap: 4 }}>
                              <Badge>{CLASS_LABEL[e.classification]}</Badge>
                              <span className="muted" title="Heuristic confidence, uncalibrated">{e.confidence.toFixed(2)}</span>
                              <span className="muted">{e.format} {fmtDims(e.width, e.height)} {fmtBytes(e.size)}</span>
                              {e.protected && <Badge kind="info"><ShieldCheck size={10} /> protected</Badge>}
                            </div>
                            <span className="pathcell faint">{e.path}</span>
                          </div>
                        </div>))}</td>
                      <td className="num">{fmtBytes(g.bytes)}</td>
                    </tr>))}
                  {preview.groups.length === 0 && <tr><td colSpan={4} className="empty">Nothing qualifies with these settings.</td></tr>}
                </tbody>
              </table>
            </div>
            {n > 0 && (
              <div className="notice" style={{ borderLeftColor: "var(--warn)" }}>
                <label className="chk"><input type="checkbox" checked={ack} onChange={(e) => setAck(e.target.checked)} /> I reviewed this preview. These {fmtNum(n)} copies will be excluded from the consolidated archive. Their source files stay exactly where they are.</label>
                <label className="field" style={{ marginTop: 6 }}>Type {n} to confirm<input value={typed} onChange={(e) => setTyped(e.target.value)} /></label>
              </div>)}
          </>)}

        {batches.data && batches.data.length > 0 && (
          <div className="col" style={{ gap: 4 }}>
            <b>Previous bulk reviews</b>
            {batches.data.map((b) => (
              <div key={b.batch_id} className="row" style={{ gap: 8 }}>
                <span className="muted">{fmtDate(b.created_at)}</span><span>{fmtNum(b.items)} items in {fmtNum(b.groups)} groups, {fmtBytes(b.bytes)}</span>
                <span className="faint">{b.min_confidence == null ? "one-click auto-decide" : `min ${b.min_confidence.toFixed(2)}`}</span>
                <button className="btn sm" disabled={undo.isPending} onClick={() => undo.mutate(b.batch_id)}><Undo2 size={11} /> Undo</button>
              </div>))}
          </div>)}
      </div>
    </Dialog>
  );
}
