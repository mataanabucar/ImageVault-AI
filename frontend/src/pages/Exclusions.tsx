import { useCallback, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Trash2 } from "lucide-react";
import { api } from "../api/client";
import type { RuleAction, RuleKind, RuleTestResult } from "../api/types";
import Gallery from "../components/Gallery";
import DetailsPanel from "../components/DetailsPanel";
import { BulkBar, useImageBrowser } from "../components/bulk";
import { Badge, FolderPicker, NotReady, PageHead, Q, errMsg, fmtBytes, fmtDate, fmtNum, useToast } from "../components/common";

const KINDS: RuleKind[] = ["dir_name", "path_glob", "path_regex", "name_regex", "ext", "min_dimension"];
const ACTIONS: RuleAction[] = ["prune", "exclude", "uncertain", "include", "boost", "penalize"];

function Dirs() {
  const q = useQuery({ queryKey: ["exdirs"], queryFn: () => api.excludedDirs(0, 500), retry: false });
  return (
    <Q q={q} empty={(d) => d.items.length === 0}>{(d) => (
      <>
        <div className="muted" style={{ padding: 4 }}>{fmtNum(d.total)} excluded folders (showing {d.items.length})</div>
        <table className="t"><thead><tr><th>Path</th><th>Rule</th><th>Reason</th><th>When</th></tr></thead>
          <tbody>{d.items.map((x) => <tr key={x.id}><td className="pathcell">{x.path}</td><td><Badge>{x.rule_id}</Badge></td><td>{x.reason}</td><td>{fmtDate(x.created_at)}</td></tr>)}</tbody></table>
      </>)}
    </Q>
  );
}

function Files() {
  const [off, setOff] = useState(0);
  const q = useQuery({ queryKey: ["exfiles", off], queryFn: () => api.excludedFiles(off, 200), retry: false });
  return (
    <Q q={q} empty={(d) => d.items.length === 0}>{(d) => (
      <>
        <div className="row" style={{ padding: 4 }}>
          <span className="muted">{fmtNum(d.total)} excluded files</span>
          <button className="btn sm" disabled={off === 0} onClick={() => setOff(Math.max(0, off - 200))}>Prev</button>
          <button className="btn sm" disabled={off + 200 >= d.total} onClick={() => setOff(off + 200)}>Next</button>
          <span className="faint">{off + 1}-{off + d.items.length}</span>
        </div>
        <table className="t"><thead><tr><th /><th>Name</th><th>Path</th><th className="num">Size</th><th>Format</th></tr></thead>
          <tbody>{d.items.map((x) => <tr key={x.content_id + ":" + x.file_id}><td><img src={x.thumb_url} alt="" width={32} height={32} style={{ objectFit: "cover" }} loading="lazy" /></td><td>{x.name}</td><td className="pathcell">{x.path}</td><td className="num">{fmtBytes(x.size)}</td><td>{x.format}</td></tr>)}</tbody></table>
      </>)}
    </Q>
  );
}

function Rules() {
  const qc = useQueryClient();
  const toast = useToast();
  const rules = useQuery({ queryKey: ["rules"], queryFn: api.rules, retry: false });
  const inv = () => qc.invalidateQueries({ queryKey: ["rules"] });
  const patch = useMutation({ mutationFn: ({ id, enabled }: { id: string; enabled: boolean }) => api.patchRule(id, { enabled }), onSuccess: inv, onError: (e) => toast("err", errMsg(e)) });
  const del = useMutation({ mutationFn: (id: string) => api.deleteRule(id), onSuccess: inv, onError: (e) => toast("err", errMsg(e)) });
  const [f, setF] = useState({ kind: "dir_name" as RuleKind, pattern: "", action: "exclude" as RuleAction, weight: 0, description: "" });
  const add = useMutation({ mutationFn: () => api.addRule({ ...f, description: f.description || f.pattern }), onSuccess: () => { inv(); setF({ ...f, pattern: "", description: "" }); toast("ok", "Rule added"); }, onError: (e) => toast("err", errMsg(e)) });
  const [tp, setTp] = useState("");
  const [res, setRes] = useState<RuleTestResult | null>(null);
  const [pick, setPick] = useState(false);
  const test = useMutation({ mutationFn: () => api.testRule(tp.trim()), onSuccess: setRes, onError: (e) => toast("err", errMsg(e)) });
  return (
    <div className="col" style={{ gap: 10 }}>
      <div className="panel">
        <div className="ph"><h3>Test a path</h3></div>
        <div className="pb col">
          <div className="row">
            <input className="grow" placeholder="Path to evaluate, e.g. C:\Users\me\AppData\Local\Cache\img.png" value={tp} onChange={(e) => setTp(e.target.value)} onKeyDown={(e) => e.key === "Enter" && tp.trim() && test.mutate()} />
            <button className="btn" onClick={() => setPick(true)}>Browse...</button>
            <button className="btn primary" disabled={!tp.trim()} onClick={() => test.mutate()}>Test</button>
          </div>
          {res && (
            <div>
              <div className="row"><Badge kind={res.excluded ? "err" : "ok"}>{res.excluded ? "excluded" : "included"}</Badge>{res.pruned && <Badge kind="warn">folder pruned</Badge>}
                <Badge kind={res.origin === "user" ? "ok" : res.origin === "system" ? "err" : "warn"}>origin: {res.origin}</Badge><span className="muted">heuristic score {res.origin_score.toFixed(2)} (uncalibrated)</span></div>
              <ul>{res.reasons.map((r, i) => <li key={i}>{Object.entries(r).map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : String(v)}`).join(", ")}</li>)}</ul>
              {res.reasons.length === 0 && <div className="faint">No rule matched.</div>}
            </div>)}
        </div>
      </div>
      <div className="panel">
        <div className="ph"><h3>Add custom rule</h3></div>
        <div className="pb row" style={{ flexWrap: "wrap" }}>
          <select value={f.kind} onChange={(e) => setF({ ...f, kind: e.target.value as RuleKind })}>{KINDS.map((k) => <option key={k}>{k}</option>)}</select>
          <input placeholder="pattern" value={f.pattern} onChange={(e) => setF({ ...f, pattern: e.target.value })} />
          <select value={f.action} onChange={(e) => setF({ ...f, action: e.target.value as RuleAction })}>{ACTIONS.map((k) => <option key={k}>{k}</option>)}</select>
          <input type="number" step="0.1" style={{ width: 70 }} title="weight" value={f.weight} onChange={(e) => setF({ ...f, weight: Number(e.target.value) })} />
          <input className="grow" placeholder="description" value={f.description} onChange={(e) => setF({ ...f, description: e.target.value })} />
          <button className="btn primary" disabled={!f.pattern.trim()} onClick={() => add.mutate()}>Add</button>
        </div>
      </div>
      <div className="panel">
        <Q q={rules} empty={(d) => d.length === 0}>{(list) => (
          <table className="t"><thead><tr><th>On</th><th>Kind</th><th>Pattern</th><th>Action</th><th className="num">Weight</th><th>Description</th><th /></tr></thead>
            <tbody>{list.map((r) => (
              <tr key={r.id}>
                <td><input type="checkbox" checked={r.enabled} onChange={(e) => patch.mutate({ id: r.id, enabled: e.target.checked })} /></td>
                <td>{r.kind}</td><td className="pathcell">{r.pattern}</td><td><Badge kind={r.action === "include" || r.action === "boost" ? "ok" : r.action === "uncertain" ? "warn" : "err"}>{r.action}</Badge></td>
                <td className="num">{r.weight}</td><td>{r.description} {r.builtin && <Badge>built-in</Badge>}</td>
                <td>{!r.builtin && <button className="btn sm danger" onClick={() => del.mutate(r.id)}><Trash2 size={11} /></button>}</td>
              </tr>))}</tbody></table>)}
        </Q>
      </div>
      {pick && <FolderPicker title="Pick a folder to test" onClose={() => setPick(false)} onPick={(p) => { setTp(p); setPick(false); }} />}
    </div>
  );
}

function Overrides() {
  const qc = useQueryClient();
  const toast = useToast();
  const q = useQuery({ queryKey: ["overrides"], queryFn: api.overrides, retry: false });
  const [path, setPath] = useState("");
  const [action, setAction] = useState<"include" | "exclude">("include");
  const [note, setNote] = useState("");
  const [pick, setPick] = useState(false);
  const inv = () => qc.invalidateQueries({ queryKey: ["overrides"] });
  const add = useMutation({ mutationFn: () => api.addOverride({ path: path.trim(), action, note: note || null }), onSuccess: () => { inv(); setPath(""); setNote(""); toast("ok", "Override saved (applies on next scan)"); }, onError: (e) => toast("err", errMsg(e)) });
  const del = useMutation({ mutationFn: (id: number) => api.deleteOverride(id), onSuccess: inv, onError: (e) => toast("err", errMsg(e)) });
  return (
    <div className="col" style={{ gap: 10 }}>
      <div className="panel"><div className="pb row">
        <input className="grow" placeholder="Folder path" value={path} onChange={(e) => setPath(e.target.value)} />
        <button className="btn" onClick={() => setPick(true)}>Browse...</button>
        <select value={action} onChange={(e) => setAction(e.target.value as "include" | "exclude")}><option value="include">Always include</option><option value="exclude">Always exclude</option></select>
        <input placeholder="note" value={note} onChange={(e) => setNote(e.target.value)} />
        <button className="btn primary" disabled={!path.trim()} onClick={() => add.mutate()}>Add override</button>
      </div></div>
      <div className="panel"><Q q={q} empty={(d) => d.length === 0}>{(list) => (
        <table className="t"><thead><tr><th>Path</th><th>Action</th><th>Note</th><th>Created</th><th /></tr></thead>
          <tbody>{list.map((o) => <tr key={o.id}><td className="pathcell">{o.path}</td><td><Badge kind={o.action === "include" ? "ok" : "err"}>{o.action}</Badge></td><td>{o.note}</td><td>{fmtDate(o.created_at)}</td><td><button className="btn sm danger" onClick={() => del.mutate(o.id)}><Trash2 size={11} /></button></td></tr>)}</tbody></table>)}
      </Q></div>
      {pick && <FolderPicker onClose={() => setPick(false)} onPick={(p) => { setPath(p); setPick(false); }} />}
    </div>
  );
}

function Uncertain() {
  const [selected, setSelected] = useState<Set<number>>(new Set());
  const [cursor, setCursor] = useState<number | null>(null);
  const { q, items, total } = useImageBrowser({ origin: ["uncertain"], sort: "added_desc" });
  const more = useCallback(() => { if (q.hasNextPage && !q.isFetchingNextPage) q.fetchNextPage(); }, [q]);
  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 300px", height: "100%", minHeight: 0 }}>
      <div className="gallery-wrap">
        <div className="notice" style={{ margin: 6 }}>Images whose origin could not be determined confidently. Include the ones that are yours (kept in the library and exports); exclude the rest. {fmtNum(total)} in queue.</div>
        <BulkBar items={items} selected={selected} showCategories={false} labels={{ include: "Include (mine)", exclude: "Exclude" }} clear={() => setSelected(new Set())} />
        {q.isError ? <NotReady error={q.error} /> : <Gallery items={items} total={total} loading={q.isLoading} onNeedMore={more} selected={selected} onSelectedChange={setSelected} cursor={cursor} onCursorChange={setCursor} />}
      </div>
      <DetailsPanel contentId={cursor} />
    </div>
  );
}

const TABS = ["Uncertain origin", "Rules", "Folder overrides", "Excluded folders", "Excluded files"] as const;
export default function Exclusions() {
  const [tab, setTab] = useState<(typeof TABS)[number]>("Uncertain origin");
  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100%" }}>
      <div style={{ padding: "10px 12px 0" }}><PageHead title="Exclusions" /></div>
      <div className="tabs" style={{ margin: "6px 12px 0" }}>
        {TABS.map((t) => <button key={t} className={tab === t ? "on" : ""} onClick={() => setTab(t)}>{t}</button>)}
      </div>
      <div style={{ flex: 1, minHeight: 0, overflow: tab === "Uncertain origin" ? "hidden" : "auto", padding: tab === "Uncertain origin" ? 0 : 12 }}>
        {tab === "Uncertain origin" && <Uncertain />}
        {tab === "Rules" && <Rules />}
        {tab === "Folder overrides" && <Overrides />}
        {tab === "Excluded folders" && <Dirs />}
        {tab === "Excluded files" && <Files />}
      </div>
    </div>
  );
}
