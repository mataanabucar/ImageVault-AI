import { useMemo, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Sparkles } from "lucide-react";
import { ApiError, api } from "../api/client";
import type { AutoDecideRequest, ExportLayout, Scope } from "../api/types";
import { Dialog, FolderPicker, errMsg, fmtBytes, fmtNum, useToast } from "./common";
import { DEFAULT_NAMING } from "./NamingPanel";
import { useGalleryState } from "./selection";

const MODES: { id: AutoDecideRequest["mode"]; label: string; text: string }[] = [
  { id: "recommended", label: "Best version + real variants (recommended)", text: "Keeps the best copy of each image. Edits, crops and anything the AI is not sure is a copy are kept too." },
  { id: "one_per_group", label: "Only the single best version", text: "Keeps exactly one image per duplicate group: the best one. Smallest archive." },
];

type ScopeKind = "all" | "selected" | "categories" | "sources" | "filtered";
const SCOPES: { id: ScopeKind; label: string }[] = [
  { id: "all", label: "Entire library" }, { id: "selected", label: "Selected images" }, { id: "categories", label: "Categories" },
  { id: "sources", label: "Sources" }, { id: "filtered", label: "Current filtered results" },
];
const STALE_MSG = "Data changed since preview \u2014 review the updated preview";

const SUPERSEDED_MSG = "A newer preview replaced this one - review the updated preview";

class ChainError extends Error {}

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
  const [failure, setFailure] = useState<string | null>(null);
  const [scopeKind, setScopeKind] = useState<ScopeKind>("all");
  const [catIds, setCatIds] = useState<number[]>([]);
  const [srcIds, setSrcIds] = useState<number[]>([]);
  const gal = useGalleryState();
  const cats = useQuery({ queryKey: ["categories"], queryFn: api.categories, retry: false, enabled: scopeKind === "categories" });
  const srcs = useQuery({ queryKey: ["sources"], queryFn: api.sources, retry: false, enabled: scopeKind === "sources" });
  const scope: Scope | null = useMemo(() => {
    switch (scopeKind) {
      case "selected": return { content_ids: gal.ids };
      case "categories": return { category_ids: catIds };
      case "sources": return { source_ids: srcIds };
      case "filtered": return { filter: gal.filter ?? {} };
      default: return null;
    }
  }, [scopeKind, gal.ids, gal.filter, catIds, srcIds]);
  const scopeEmpty = (scopeKind === "selected" && gal.ids.length === 0) || (scopeKind === "categories" && catIds.length === 0) || (scopeKind === "sources" && srcIds.length === 0);
  const scopeKey = JSON.stringify(scope);
  const req: AutoDecideRequest = { mode, replace_decisions: replace, replace_manual: replace, scope };
  // The displayed preview IS the plan that gets applied: never refetch it behind the user's back.
  const pv = useQuery({
    queryKey: ["auto-decide", mode, replace, scopeKey], queryFn: () => api.autoDecidePreview(req), retry: false,
    enabled: !scopeEmpty, staleTime: Infinity, gcTime: 0, refetchOnWindowFocus: false, refetchOnReconnect: false,
  });
  const p = scopeEmpty ? undefined : pv.data;
  const toggle = (arr: number[], set: (a: number[]) => void, id: number) => set(arr.includes(id) ? arr.filter((x) => x !== id) : [...arr, id]);

  const run = async () => {
    setConfirm(false);
    setFailure(null);
    const fail = (m: string) => { throw new ChainError(m); };
    try {
      if (p && (p.total_groups > 0 || p.exact_groups_reset > 0)) {
        setStep("Choosing the best version in each group...");
        if (p.plan_id == null) fail("The backend did not return a plan id for this preview, so it cannot be applied exactly. Update the backend and refresh the preview.");
        try {
          await api.autoDecideApply({ plan_id: p.plan_id, token: p.token, confirm: true });
        } catch (er) {
          if (er instanceof ApiError && er.status === 409 && (er.code === "plan_stale" || er.code === "plan_superseded")) {
            const m = er.code === "plan_superseded" ? SUPERSEDED_MSG : STALE_MSG;
            setFailure(m); toast("err", m); setStep(null);
            await pv.refetch();
            return;
          }
          if (er instanceof ApiError && er.status === 409 && er.code === "plan_applied") {
            const m = "This preview was already applied, so nothing more was done. Refresh the preview to see what is left.";
            setFailure(m); toast("err", m); setStep(null);
            await pv.refetch();
            return;
          }
          if (er instanceof ApiError && er.status === 409 && er.code === "plan_token_mismatch") {
            setFailure("The preview token did not match. Refresh the preview and try again."); setStep(null);
            await pv.refetch();
            return;
          }
          fail(`Step 1 of 3 (choosing best versions) failed: ${errMsg(er)}. Nothing was copied.`);
        }
      }
      setStep("Planning the copy...");
      const naming = aiNames ? { ...DEFAULT_NAMING, enabled: true } : DEFAULT_NAMING;
      let e;
      try {
        e = await api.planExport({ dest_root: dest.trim(), layout, template: null, filter: {}, include_uncertain_duplicates: true, dry_run: false, naming, scope });
      } catch (er) { return fail(`Planning the copy failed: ${errMsg(er)}. Check the destination folder (it must be new or empty). Nothing was copied.`); }
      if (e.plan_error) fail(`Planning the copy failed (${e.plan_error.stage}): ${e.plan_error.message}. Nothing was copied.`);
      if (e.error || e.state === "failed") fail(`Planning the copy failed: ${e.error ?? e.message ?? "unknown error"}. Nothing was copied.`);
      onPlan(e.id);
      if (aiNames) {
        setStep("Generating filenames...");
        try { await api.generateNames(e.id, {}); } catch (er) { fail(`Could not start filename generation: ${errMsg(er)}. Nothing was copied; untick "Descriptive AI filenames" to copy with original names.`); }
        for (;;) {
          await sleep(1500);
          const x = await api.exportById(e.id);
          if (x.plan_error) fail(`Planning failed (${x.plan_error.stage}): ${x.plan_error.message}. Nothing was copied; untick "Descriptive AI filenames" to copy with original names.`);
          const st = x.naming_stats?.state ?? "";
          if (st === "failed" || x.naming_stats?.error || x.naming_stats?.model_error) {
            fail(`Filename generation failed: ${x.naming_stats?.error ?? x.naming_stats?.model_error ?? "unknown error"}. Nothing was copied; untick "Descriptive AI filenames" to copy with original names, or install/select a caption model in Settings.`);
          }
          if (!["queued", "running"].includes(st)) break;
        }
      }
      setStep("Copying and verifying...");
      try { await api.executeExport(e.id); } catch (er) { fail(`Starting the copy failed: ${errMsg(er)}`); }
      toast("ok", `Consolidation started: ${fmtNum(e.files_planned)} files into ${e.dest_root}`);
      setStep(null);
    } catch (er) {
      const m = errMsg(er);
      setFailure(m);
      toast("err", m);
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
        <div className="col" style={{ gap: 4 }} data-testid="consolidate-scope">
          <div className="row" style={{ gap: 8, flexWrap: "wrap" }}>
            <label className="field">Which images
              <select value={scopeKind} onChange={(e) => setScopeKind(e.target.value as ScopeKind)}>
                {SCOPES.map((x) => <option key={x.id} value={x.id}>{x.label}</option>)}</select></label>
            {scopeKind === "selected" && <span className="muted">{gal.ids.length ? `${fmtNum(gal.ids.length)} images selected in the Library` : "Nothing selected. Select images in the Library first."}</span>}
            {scopeKind === "filtered" && <span className="muted">{gal.filter ? "Uses the filters currently set in the Library." : "No Library filter set yet; this means everything."}</span>}
          </div>
          {scopeKind === "categories" && <div className="chips">{(cats.data ?? []).map((c) => <span key={c.id} className={`chip ${catIds.includes(c.id) ? "on" : ""}`} onClick={() => toggle(catIds, setCatIds, c.id)}>{c.name}</span>)}</div>}
          {scopeKind === "sources" && <div className="chips">{(srcs.data ?? []).map((x) => <span key={x.id} className={`chip ${srcIds.includes(x.id) ? "on" : ""}`} title={x.path} onClick={() => toggle(srcIds, setSrcIds, x.id)}>{x.label || x.path}</span>)}</div>}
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
              <option value="category">By category</option><option value="date">By date (year/month)</option><option value="person">By person</option><option value="original">Original structure</option><option value="organized">Organized (primary category → folder)</option>
            </select></label>
          <label className="chk"><input type="checkbox" checked={aiNames} onChange={(e) => setAiNames(e.target.checked)} /> Descriptive AI filenames</label>
        </div>
        {p && p.decided_groups > 0 && (
          <label className="chk notice warn">
            <input type="checkbox" checked={replace} onChange={(e) => setReplace(e.target.checked)} />
            Let the AI re-decide the {fmtNum(p.decided_groups)} groups you already decided by hand (including any marked "Not duplicates"). Leave unticked to keep your decisions.
          </label>)}
        {pv.isError && !scopeEmpty && <div className="notice warn">{errMsg(pv.error)}</div>}
        {failure && <div className="notice err" data-testid="consolidate-error">{failure}</div>}
        {p && <div className="row"><span className="faint">Preview plan #{String(p.plan_id ?? "-")}. Exactly this plan is applied when you confirm.</span><button className="btn sm" disabled={!!step || pv.isFetching} onClick={() => { setFailure(null); pv.refetch(); }}>Refresh preview</button></div>}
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
          <button className="btn primary" disabled={!dest.trim() || !p || !!step || scopeEmpty || pv.isFetching} onClick={() => { setAck(false); setConfirm(true); }}><Sparkles size={12} /> Consolidate now</button>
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
