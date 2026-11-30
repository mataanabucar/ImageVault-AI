import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useNavigate } from "react-router-dom";
import { RotateCcw, ShieldCheck } from "lucide-react";
import { api } from "../api/client";
import { Badge, Dialog, errMsg, fmtBytes, fmtNum, useToast } from "./common";

/** Danger zone: clear all library data and start from scratch. Source photos, exported archives and
 *  AI models are never touched; the database is backed up first by default. */
export default function ResetPanel() {
  const [open, setOpen] = useState(false);
  return (
    <div className="panel" style={{ borderColor: "var(--err)" }}>
      <div className="ph"><h3 style={{ color: "var(--err)" }}>Danger zone</h3></div>
      <div className="pb row" style={{ flexWrap: "wrap", gap: 10 }}>
        <div className="grow">
          <b>Reset all data</b>
          <div className="muted">Forget every source, scan result, duplicate decision, category, person, plan and job, and delete the thumbnails, so you can start from scratch. Your photos, exported archives and downloaded AI models are not touched.</div>
        </div>
        <button className="btn danger" onClick={() => setOpen(true)}><RotateCcw size={12} /> Reset all data...</button>
      </div>
      {open && <ResetDialog onClose={() => setOpen(false)} />}
    </div>
  );
}

function ResetDialog({ onClose }: { onClose: () => void }) {
  const qc = useQueryClient();
  const toast = useToast();
  const nav = useNavigate();
  const pv = useQuery({ queryKey: ["resetpreview"], queryFn: api.resetPreview, retry: false });
  const [backup, setBackup] = useState(true);
  const [keepSettings, setKeepSettings] = useState(true);
  const [keepManifests, setKeepManifests] = useState(true);
  const [keepExports, setKeepExports] = useState(true);
  const [typed, setTyped] = useState("");
  const reset = useMutation({
    mutationFn: () => api.resetAll({ confirm: typed.trim(), backup, keep_settings: keepSettings, keep_manifests: keepManifests, keep_export_folders: keepExports }),
    onSuccess: (r) => {
      qc.clear();
      toast("ok", `All data cleared${r.backup_path ? `. Backup saved: ${r.backup_path}` : ""}. Add folders to start again.`);
      onClose();
      nav("/sources");
    },
    onError: (e) => toast("err", errMsg(e)),
  });
  const p = pv.data;
  const busy = (p?.active_jobs ?? 0) > 0;
  return (
    <Dialog title="Reset all data and start from scratch" onClose={onClose} wide footer={
      <>
        <span className="faint grow">Your photos are never deleted, moved or modified.</span>
        <button className="btn" onClick={onClose}>Cancel</button>
        <button className="btn danger solid" disabled={typed.trim() !== "RESET" || busy || reset.isPending || !p} onClick={() => reset.mutate()}>
          {reset.isPending ? "Resetting..." : "Reset everything"}</button>
      </>}>
      <div className="col" style={{ gap: 10 }}>
        {pv.isError && <div className="notice err">{errMsg(pv.error)}</div>}
        {busy && <div className="notice err">A job is running. Cancel or wait for it to finish (top bar) before resetting.</div>}
        {p && (
          <div className="grid2">
            <div className="notice err">
              <b>Deleted</b>
              <ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>
                <li>{fmtNum(p.sources)} sources, {fmtNum(p.files)} indexed files ({fmtNum(p.images)} unique images)</li>
                <li>{fmtNum(p.duplicate_groups)} duplicate groups, including {fmtNum(p.reviewed_groups)} you reviewed</li>
                <li>AI categories and tags{p.categories_custom ? `, ${fmtNum(p.categories_custom)} custom categories` : ""}; face groups{p.people_named ? ` and ${fmtNum(p.people_named)} named people` : ""}</li>
                <li>Exclusion overrides and custom rules (built-in rules are restored)</li>
                <li>{fmtNum(p.exports)} consolidation plan{p.exports === 1 ? "" : "s"}, {fmtNum(p.jobs)} job record{p.jobs === 1 ? "" : "s"} and the activity log</li>
                <li>{fmtNum(p.thumbnails)} thumbnails ({fmtBytes(p.thumbnail_bytes)})</li>
                {!keepManifests && <li>{fmtNum(p.manifests)} export manifests ({fmtBytes(p.manifest_bytes)})</li>}
                {!keepSettings && <li>Your settings (back to defaults)</li>}
              </ul>
            </div>
            <div className="notice" style={{ borderLeftColor: "var(--ok)" }}>
              <b><ShieldCheck size={12} /> Not touched</b>
              <ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>
                <li>Your photos and every file in your source folders</li>
                <li>Consolidated archives already copied</li>
                <li>Downloaded AI models (no re-download)</li>
                {keepSettings && <li>Your settings</li>}
                {keepManifests && <li>{fmtNum(p.manifests)} export manifests (copy logs)</li>}
              </ul>
            </div>
          </div>)}
        <div className="col" style={{ gap: 4 }}>
          <label className="chk"><input type="checkbox" checked={backup} onChange={(e) => setBackup(e.target.checked)} /> Back up the database first{p ? ` (${fmtBytes(p.database_bytes)}, saved in data\\backups)` : ""}</label>
          <label className="chk"><input type="checkbox" checked={keepSettings} onChange={(e) => setKeepSettings(e.target.checked)} /> Keep my settings (resource limits, detection profile, preferences)</label>
          <label className="chk"><input type="checkbox" checked={keepManifests} onChange={(e) => setKeepManifests(e.target.checked)} /> Keep export manifests (logs of copies already made)</label>
          <label className="chk" title="Prevents a later scan from indexing your consolidated copies as new images">
            <input type="checkbox" checked={keepExports} onChange={(e) => setKeepExports(e.target.checked)} /> Keep excluding past export folders from scans
            {p && p.export_folders.length > 0 && <Badge>{p.export_folders.length} folder{p.export_folders.length > 1 ? "s" : ""}</Badge>}</label>
        </div>
        <label className="field">Type RESET to confirm<input value={typed} onChange={(e) => setTyped(e.target.value)} autoFocus /></label>
      </div>
    </Dialog>
  );
}
