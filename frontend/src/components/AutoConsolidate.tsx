import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Sparkles } from "lucide-react";
import { api } from "../api/client";
import type { AutoDecideRequest, ExportLayout } from "../api/types";
import { Dialog, FolderPicker, errMsg, fmtBytes, fmtNum, useToast } from "./common";
import { DEFAULT_NAMING } from "./NamingPanel";

const MODES: { id: AutoDecideRequest["mode"]; label: string; text: string }[] = [
  { id: "recommended", label: "Best version + real variants (recommended)", text: "Keeps the best copy of each image. Edits, crops and anything the AI is not sure is a copy are kept too." },
  { id: "one_per_group", label: "Only the single best version", text: "Keeps exactly one image per duplicate group: the best one. Smallest archive." },
];

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/** One-click consolidation: AI picks the best version in every duplicate group, then plans and copies. */
export default function AutoConsolidate({ onPlan }: { onPlan: (id: number) => void }) {
  const toast = useToast();
  const qc = useQueryClient();
  const [dest, setDest] = useState("");
  const [mode, setMode] = useState<AutoDecideRequest["mode"]>("recommended");
  const [replace, setReplace] = useState(false);
  const [layout, setLayout] = useState<ExportLayout>("category");
  const [aiNames, setAiNames] = useState(false);
  const [pick, setPick] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const [ack, setAck] = useState(false);
  const [step, setStep] = useState<string | null>(null);
  const req = { mode, replace_decisions: replace };
  const pv = useQuery({ queryKey: ["auto-decide", mode, replace], queryFn: () => api.autoDecidePreview(req), retry: false });
  const p = pv.data;

  const run = async () => {
    setConfirm(false);
    try {
      if (p && (p.total_groups > 0 || p.exact_groups_reset > 0)) {
        setStep("Choosing the best version in each group...");
        const fresh = await api.autoDecidePreview(req);
        await api.autoDecideApply({ ...req, token: fresh.token, confirm: true });
      }
      setStep("Planning the copy...");
      const naming = aiNames ? { ...DEFAULT_NAMING, enabled: true } : DEFAULT_NAMING;
      const e = await api.planExport({ dest_root: dest.trim(), layout, template: null, filter: {}, include_uncertain_duplicates: true, dry_run: false, naming });
      onPlan(e.id);
      if (aiNames) {
        setStep("Generating filenames...");
        await api.generateNames(e.id, {});
        for (;;) {
          await sleep(1500);
          const x = await api.exportById(e.id);
          if (!["queued", "running"].includes(x.naming_stats?.state ?? "")) break;
        }
      }
      setStep("Copying and verifying...");
      await api.executeExport(e.id);
      toast("ok", `Consolidation started: ${fmtNum(e.files_planned)} files into ${e.dest_root}`);
      setStep(null);
    } catch (er) {
      toast("err", errMsg(er));
      setStep(null);
    }
    qc.invalidateQueries();
  };

  return (
    <div className="panel" data-testid="auto-consolidate">
      <div className="ph"><h3><Sparkles size={13} /> One-click consolidation</h3></div>
      <div className="pb col">
        <div className="faint">The AI picks the best version of every duplicate image and copies one clean set into a new folder. Your original files are never changed, moved or deleted.</div>
        <div className="row">
          <input className="grow" placeholder="New, empty destination folder, e.g. G:\Archive" value={dest} onChange={(e) => setDest(e.target.value)} />
          <button className="btn" onClick={() => setPick(true)}>Browse...</button>
        </div>
        <div className="col" style={{ gap: 4 }}>
          {MODES.map((m) => (
            <label key={m.id} className="chk" title={m.text}>
              <input type="radio" name="auto-mode" checked={mode === m.id} onChange={() => setMode(m.id)} /> <b>{m.label}</b> <span className="faint">{m.text}</span>
            </label>))}
        </div>
        <div className="row" style={{ flexWrap: "wrap", gap: 14 }}>
          <label className="field">Folders
            <select value={layout} onChange={(e) => setLayout(e.target.value as ExportLayout)}>
              <option value="category">By category</option><option value="date">By date (year/month)</option><option value="person">By person</option><option value="original">Original structure</option>
            </select></label>
          <label className="chk"><input type="checkbox" checked={aiNames} onChange={(e) => setAiNames(e.target.checked)} /> Descriptive AI filenames</label>
        </div>
        {p && p.decided_groups > 0 && (
          <label className="chk notice warn">
            <input type="checkbox" checked={replace} onChange={(e) => setReplace(e.target.checked)} />
            Let the AI re-decide the {fmtNum(p.decided_groups)} groups you already decided by hand (including any marked "Not duplicates"). Leave unticked to keep your decisions.
          </label>)}
        {pv.isError && <div className="notice warn">{errMsg(pv.error)}</div>}
        {p && (
          <div className="col" style={{ gap: 6 }}>
            <div><b>{fmtNum(p.total_groups)}</b> duplicate groups get their best version chosen automatically; <b>{fmtNum(p.total_items)}</b> extra copies ({fmtBytes(p.total_bytes)}) are left out of the new archive.
              {p.skipped_decided_groups > 0 && <span className="faint"> {fmtNum(p.skipped_decided_groups)} groups you decided are kept as you left them.</span>}</div>
            {p.groups.filter((g) => g.exclude.length > 0).slice(0, 6).map((g) => (
              <div key={g.group_id} className="row" style={{ gap: 6, alignItems: "center" }}>
                <img src={g.master_thumb_url} alt="" title={"Kept: " + (g.master_path ?? "")} style={{ width: 52, height: 52, objectFit: "cover", outline: "2px solid var(--ok)" }} />
                <span className="faint">keeps</span>
                {g.exclude.slice(0, 6).map((x) => <img key={x.content_id} src={x.thumb_url} alt="" title={"Left out: " + x.path} style={{ width: 40, height: 40, objectFit: "cover", opacity: 0.45 }} />)}
                <span className="faint">left out</span>
              </div>))}
          </div>)}
        <div className="row">
          <button className="btn primary" disabled={!dest.trim() || !p || !!step} onClick={() => { setAck(false); setConfirm(true); }}><Sparkles size={12} /> Consolidate now</button>
          {step && <span className="muted">{step}</span>}
        </div>
      </div>
      {confirm && p && (
        <Dialog title="Consolidate now" onClose={() => setConfirm(false)} footer={<>
          <button className="btn" onClick={() => setConfirm(false)}>Cancel</button>
          <button className="btn primary" disabled={!ack} onClick={run}>Consolidate</button></>}>
          <p>Copy one clean set of your images into <b className="mono">{dest.trim()}</b>.</p>
          <ul>
            <li>The AI picks the best version in {fmtNum(p.total_groups)} groups and leaves out {fmtNum(p.total_items)} extra copies. You can undo this under Duplicates → Bulk review → Previous bulk reviews.</li>
            <li>Every copy is checked byte for byte. Existing files in the folder are never overwritten.</li>
          </ul>
          <label className="chk"><input type="checkbox" checked={ack} onChange={(e) => setAck(e.target.checked)} /> Copy into this folder. My original files stay exactly where they are.</label>
        </Dialog>)}
      {pick && <FolderPicker title="Choose destination folder" onClose={() => setPick(false)} onPick={(x) => { setDest(x); setPick(false); }} />}
    </div>
  );
}
