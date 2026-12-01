import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { api, storageCsvUrl } from "../api/client";
import type { StorageTarget } from "../api/types";
import { ConfirmDialog, PageHead, Q, errMsg, fmtBytes, fmtNum, useToast } from "../components/common";

const CLEAR: { target: StorageTarget; label: string; help: string }[] = [
  { target: "thumbs", label: "Thumbnails", help: "Regenerated automatically the next time they are needed." },
  { target: "orphan_thumbs", label: "Orphan thumbnails", help: "Thumbnails of images that are no longer in the library." },
  { target: "auto_backups", label: "Automatic backups", help: "Manual and pre-restore backups are kept." },
  { target: "search_index", label: "Search index", help: "Text search index; rebuilt by the workflow (search_index job)." },
  { target: "captions", label: "Captions", help: "Generated captions; recreated by detailed analysis." },
];
const LIB_LABEL: Record<string, string> = { db: "Database", thumbs: "Thumbnails", manifests: "Manifests", logs: "Logs", backups: "Backups", wal: "Database journal" };

export default function StoragePage() {
  const toast = useToast();
  const qc = useQueryClient();
  const sum = useQuery({ queryKey: ["storage"], queryFn: api.storageSummary, retry: false });
  const [off, setOff] = useState(0);
  const recs = useQuery({ queryKey: ["storagerecs", off], queryFn: () => api.storageRecs(off, 100), retry: false });
  const [confirm, setConfirm] = useState<(typeof CLEAR)[number] | null>(null);
  const clear = useMutation({
    mutationFn: (t: StorageTarget) => api.storageClear(t),
    onSuccess: (r) => { toast("ok", `Freed ${fmtBytes(r.freed_bytes)}`); qc.invalidateQueries({ queryKey: ["storage"] }); },
    onError: (e) => toast("err", errMsg(e)),
  });
  return (
    <div className="page">
      <PageHead title="Storage" />
      <div className="panel">
        <div className="ph"><h3>Where the space goes</h3></div>
        <div className="pb col">
          <Q q={sum}>{(s) => (
            <>
              <div className="tiles">
                {Object.entries(s.library).map(([k, v]) => <div key={k} className="tile"><div className="l">{LIB_LABEL[k] ?? k}</div><div className="v">{fmtBytes(v)}</div></div>)}
                <div className="tile"><div className="l">AI models (shared)</div><div className="v">{fmtBytes(s.models_bytes)}</div></div>
                <div className="tile"><div className="l">Recoverable by dedup</div><div className="v">{fmtBytes(s.duplicates.recoverable_bytes)}</div><div className="s">{fmtNum(s.duplicates.redundant_files)} redundant files (report only)</div></div>
                <div className="tile"><div className="l">Protected assets</div><div className="v">{fmtNum(s.protected_assets)}</div><div className="s">never listed for removal</div></div>
              </div>
              {s.sources.length > 0 && (
                <table className="t"><thead><tr><th>Source</th><th className="num">Files</th><th className="num">Size</th></tr></thead>
                  <tbody>{s.sources.map((x) => <tr key={x.id}><td className="pathcell">{x.path}</td><td className="num">{fmtNum(x.files)}</td><td className="num">{fmtBytes(x.bytes)}</td></tr>)}</tbody></table>)}
            </>)}
          </Q>
        </div>
      </div>

      <div className="panel">
        <div className="ph"><h3>Clean up app data</h3><span className="muted">only files the app created itself; your photos are never touched</span></div>
        <div className="pb">
          <div className="form-grid">
            {CLEAR.map((c) => (
              <div key={c.target} className="tile">
                <b>{c.label}</b><div className="s" style={{ minHeight: 28 }}>{c.help}</div>
                <button className="btn sm danger" data-clear={c.target} disabled={clear.isPending} onClick={() => setConfirm(c)}>Clear...</button>
              </div>))}
          </div>
        </div>
      </div>

      <div className="panel">
        <div className="ph"><h3>Space recommendations</h3>
          {recs.data && <span className="muted">{fmtNum(recs.data.total)} files, {fmtBytes(recs.data.recoverable_bytes)} could be reclaimed</span>}
          <div className="grow" />
          <a className="btn sm" href={storageCsvUrl()} download>Download CSV</a>
          <button className="btn sm" disabled={off === 0} onClick={() => setOff(Math.max(0, off - 100))}>Prev</button>
          <button className="btn sm" disabled={!recs.data || off + 100 >= recs.data.total} onClick={() => setOff(off + 100)}>Next</button>
        </div>
        <div className="pb col">
          <div className="notice">This is a <b>report only</b>. The app never deletes, moves or renames your files. Use the list to decide what to remove yourself, after reviewing duplicates.</div>
          <Q q={recs} empty={(d) => d.items.length === 0}>{(d) => (
            <div style={{ maxHeight: 420, overflow: "auto" }}>
              <table className="t"><thead><tr><th>File</th><th className="num">Size</th><th>Why</th><th>Keep this copy instead</th></tr></thead>
                <tbody>{d.items.map((i) => <tr key={i.file_id}><td className="pathcell">{i.path}</td><td className="num">{fmtBytes(i.size)}</td><td>{i.reason}</td><td className="pathcell">{i.keep_path ?? "-"}</td></tr>)}</tbody></table>
            </div>)}
          </Q>
        </div>
      </div>
      {confirm && <ConfirmDialog title={`Clear ${confirm.label.toLowerCase()}`} confirmLabel="Clear" danger onConfirm={() => clear.mutate(confirm.target)} onClose={() => setConfirm(null)}>
        <p>Clear <b>{confirm.label.toLowerCase()}</b> of the active library? {confirm.help}</p></ConfirmDialog>}
    </div>
  );
}
