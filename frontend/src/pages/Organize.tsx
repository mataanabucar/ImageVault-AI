import { useEffect, useState } from "react";
import { useInfiniteQuery, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ChevronDown, ChevronRight } from "lucide-react";
import { externalApi } from "../api/external";
import type { ExtItem, ExtSummary, RegenResult } from "../api/external";
import { Badge, NotReady, PageHead, errMsg, fmtBytes, fmtNum } from "../components/common";

const LIMIT = 200;
type Sel = { kind: "folder" | "group"; value: string } | null;

/** Mutation that refetches summary + items on success. */
function useExtMutation<V>(fn: (v: V) => Promise<unknown>, onDone?: () => void) {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: fn,
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["ext-summary"] });
      qc.invalidateQueries({ queryKey: ["ext-items"] });
      onDone?.();
    },
  });
}

function Err({ m }: { m: { isError: boolean; error: unknown } }) {
  return m.isError ? <div className="notice err" style={{ fontSize: 12 }}>{errMsg(m.error)}</div> : null;
}

function FolderList({ s }: { s: ExtSummary }) {
  return <datalist id="ext-folders">{s.tree.map((n) => <option key={n.path} value={n.path} />)}</datalist>;
}

function Stat({ label, children }: { label: string; children: React.ReactNode }) {
  return <div className="panel" style={{ padding: "6px 10px", minWidth: 120 }}><div className="muted" style={{ fontSize: 11 }}>{label}</div><div><b>{children}</b></div></div>;
}

function Header({ s }: { s: ExtSummary }) {
  const [dest, setDest] = useState("");
  const [res, setRes] = useState<RegenResult | null>(null);
  const regen = useExtMutation((d: string) => externalApi.regenerate(d.trim() || null).then(setRes));
  const oe = s.owner_edits;
  const a = s.analysis ?? {};
  const st = s.statuses ?? {};
  const u = s.usage ?? {};
  return (
    <div className="row" style={{ flexWrap: "wrap", alignItems: "stretch" }}>
      <Stat label="Analysed">{fmtNum(a.done ?? 0)}{a.pending ? <span className="muted"> ({fmtNum(a.pending)} pending)</span> : null}</Stat>
      <Stat label="Assigned">{fmtNum(st.assigned ?? 0)}</Stat>
      <Stat label="Unresolved">{fmtNum(st.unresolved ?? 0)}</Stat>
      <Stat label="Not analysed">{fmtNum(st.not_analysed ?? 0)}</Stat>
      <Stat label="Taxonomy">{s.taxonomy ? s.taxonomy.version : "none yet"}</Stat>
      <Stat label="AI usage">{fmtNum(u.tokens ?? 0)} tokens<span className="muted"> ({fmtNum(Math.round(u.tokens_per_image ?? 0))}/image)</span></Stat>
      <div className="panel" style={{ padding: "6px 10px", flex: 1, minWidth: 260 }}>
        <div className="muted" style={{ fontSize: 11 }}>Copy plan</div>
        {s.plan ? (
          <div>
            <b>{fmtNum(s.plan.files_planned)} files, {fmtBytes(s.plan.bytes_planned)}</b>, {fmtNum(s.plan.conflicts)} conflicts, to <span className="mono">{s.plan.dest_root}</span>
            <div className="muted">Plan id {s.plan.id} ({s.plan.state}) — review and execute it from the existing export/consolidation screen after approval.</div>
          </div>
        ) : <b>No copy plan yet</b>}
        <div className="row" style={{ marginTop: 6, flexWrap: "wrap" }}>
          <input placeholder={s.plan?.dest_root ?? "Destination folder (optional)"} value={dest} onChange={(e) => setDest(e.target.value)} style={{ flex: 1, minWidth: 180 }} />
          <button className="btn" disabled={regen.isPending} onClick={() => regen.mutate(dest)}>{regen.isPending ? "Working..." : "Regenerate preview & copy plan"}</button>
        </div>
        <Err m={regen} />
        {res && (
          <div style={{ marginTop: 4 }}>
            {res.plan ? <span>New plan id <b>{res.plan.id}</b>: {fmtNum(res.plan.files_planned)} files, {fmtBytes(res.plan.bytes_planned)}, {fmtNum(res.plan.conflicts)} conflicts, to <span className="mono">{res.plan.dest_root}</span>.</span> : <span>No plan was created.</span>}
            <div className="muted">Dry run — nothing is copied until you approve and execute the plan</div>
          </div>
        )}
        {oe && (oe.moved > 0 || oe.renamed_files > 0 || oe.folder_renames.length > 0) && (
          <div style={{ marginTop: 4, fontSize: 12 }}>
            <span className="muted">Your edits:</span> {fmtNum(oe.moved)} moved, {fmtNum(oe.renamed_files)} renamed files, {fmtNum(oe.folder_renames.length)} folder renames
            {oe.folder_renames.map((r, i) => <div key={i} className="muted mono">{r.from_path} → {r.to_path}</div>)}
          </div>
        )}
      </div>
    </div>
  );
}

function Tree({ s, sel, onSel }: { s: ExtSummary; sel: Sel; onSel: (x: Sel) => void }) {
  const [closed, setClosed] = useState<Record<string, boolean>>({});
  const [editing, setEditing] = useState<string | null>(null);
  const [val, setVal] = useState("");
  const ren = useExtMutation((v: { from: string; to: string }) => externalApi.renameFolder(v.from, v.to), () => setEditing(null));
  const submit = (from: string) => { const to = val.trim(); if (!to || to === from) { setEditing(null); return; } ren.mutate({ from, to }); };
  const hasKids = (i: number) => s.tree[i + 1] !== undefined && s.tree[i + 1].depth > s.tree[i].depth;
  const rows: { i: number }[] = [];
  let hideBelow: number | null = null;
  s.tree.forEach((n, i) => {
    if (hideBelow !== null) { if (n.depth > hideBelow) return; hideBelow = null; }
    rows.push({ i });
    if (closed[n.path] && hasKids(i)) hideBelow = n.depth;
  });
  return (
    <div>
      {rows.map(({ i }) => {
        const n = s.tree[i];
        const kids = hasKids(i);
        const on = sel?.kind === "folder" && sel.value === n.path;
        if (editing === n.path) {
          return (
            <div key={n.path} style={{ paddingLeft: n.depth * 14, marginBottom: 4 }}>
              <input autoFocus value={val} onChange={(e) => setVal(e.target.value)} style={{ width: "100%" }}
                onKeyDown={(e) => { if (e.key === "Enter") submit(n.path); else if (e.key === "Escape") setEditing(null); }} />
              <div className="row" style={{ gap: 4, marginTop: 2 }}>
                <button className="btn sm" disabled={ren.isPending} onClick={() => submit(n.path)}>Save</button>
                <button className="btn ghost sm" onClick={() => setEditing(null)}>Cancel</button>
              </div>
              <Err m={ren} />
            </div>
          );
        }
        return (
          <div key={n.path} className="row" style={{ paddingLeft: n.depth * 14, background: on ? "var(--accent-bg)" : undefined, cursor: "pointer", gap: 2 }}>
            <span style={{ width: 14 }} onClick={() => kids && setClosed({ ...closed, [n.path]: !closed[n.path] })}>
              {kids ? (closed[n.path] ? <ChevronRight size={12} /> : <ChevronDown size={12} />) : null}
            </span>
            <span style={{ flex: 1, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={n.path} onClick={() => onSel({ kind: "folder", value: n.path })}>
              {n.path.split("/").pop()}
            </span>
            <span className="muted" onClick={() => onSel({ kind: "folder", value: n.path })}>{fmtNum(n.count)}</span>
            <button className="btn ghost sm" style={{ padding: "0 4px", fontSize: 11 }} onClick={() => { ren.reset(); setVal(n.path); setEditing(n.path); }}>Rename</button>
          </div>
        );
      })}
    </div>
  );
}

function Details({ it }: { it: ExtItem }) {
  const [stem, setStem] = useState(it.file_stem ?? "");
  const [dest, setDest] = useState("");
  const [fallback, setFallback] = useState(false);
  useEffect(() => { setStem(it.file_stem ?? ""); setDest(""); setFallback(false); }, [it.content_id, it.file_stem]);
  const name = useExtMutation((v: string | null) => externalApi.setName(it.content_id, v));
  const mv = useExtMutation((v: string | null) => externalApi.setDestination([it.content_id], v), () => setDest(""));
  const F = ({ k, v }: { k: string; v?: React.ReactNode }) => (v === undefined || v === null || v === "" ? null : <div style={{ marginBottom: 4 }}><div className="muted" style={{ fontSize: 11 }}>{k}</div><div>{v}</div></div>);
  const chips = (a?: string[]) => (a && a.length ? <div className="chips">{a.map((t) => <span key={t} className="chip">{t}</span>)}</div> : undefined);
  return (
    <div style={{ padding: 8, overflow: "auto", height: "100%" }}>
      <img key={it.content_id + (fallback ? "t" : "p")} src={fallback ? it.thumb_url : `/api/contents/${it.content_id}/preview?max=1600`} alt="" loading="lazy" onError={() => setFallback(true)} style={{ width: "100%", maxHeight: 320, objectFit: "contain", background: "var(--bg3)" }} />
      {it.edited && <div className="notice" style={{ marginTop: 4, fontSize: 12 }}>Edited by you{it.edited.folder ? ` — folder: ${it.edited.folder}` : ""}{it.edited.file_stem ? ` — name: ${it.edited.file_stem}` : ""}</div>}
      <div style={{ margin: "6px 0" }}>
        <div className="muted" style={{ fontSize: 11 }}>Filename (without extension)</div>
        <div className="row" style={{ gap: 4, flexWrap: "wrap" }}>
          <input value={stem} onChange={(e) => setStem(e.target.value)} style={{ flex: 1, minWidth: 120 }} />
          <button className="btn sm" disabled={name.isPending || !stem.trim() || stem.trim() === (it.file_stem ?? "")} onClick={() => name.mutate(stem.trim())}>Save</button>
          <button className="btn ghost sm" disabled={name.isPending || !it.edited?.file_stem} onClick={() => name.mutate(null)}>Restore AI name</button>
        </div>
        <Err m={name} />
        <div className="muted" style={{ fontSize: 11, marginTop: 6 }}>Move to folder</div>
        <div className="row" style={{ gap: 4, flexWrap: "wrap" }}>
          <input list="ext-folders" placeholder="e.g. Maker Projects/LED Lighting" value={dest} onChange={(e) => setDest(e.target.value)} style={{ flex: 1, minWidth: 120 }} />
          <button className="btn sm" disabled={mv.isPending || !dest.trim()} onClick={() => mv.mutate(dest.trim())}>Move</button>
          <button className="btn ghost sm" disabled={mv.isPending || !it.edited?.folder} onClick={() => mv.mutate(null)}>Restore AI proposal</button>
        </div>
        <Err m={mv} />
      </div>
      <F k="Proposed folder" v={it.folder ?? "(unassigned)"} />
      <F k="Proposed filename" v={it.file_name} />
      <F k="Original name" v={it.original_name} />
      <F k="Description" v={it.description} />
      <F k="Primary subject" v={it.primary_subject} />
      <F k="Image type" v={it.image_type} />
      <F k="Category / subcategory (AI-suggested)" v={it.category || it.subcategory ? `${it.category ?? ""} / ${it.subcategory ?? ""}` : undefined} />
      <F k="Tags" v={chips(it.tags)} />
      <F k="Objects" v={chips(it.objects)} />
      <F k="Context" v={it.context} />
      <F k="Alternatives" v={it.alternatives && it.alternatives.length ? it.alternatives.map((a, i) => <div key={i}>{a.category} / {a.subcategory}<span className="muted"> — {a.reason}</span></div>) : undefined} />
      <F k="Uncertainty" v={it.uncertainty ? `${it.uncertainty}${it.uncertainty_note ? ` — ${it.uncertainty_note}` : ""}` : undefined} />
      <F k="Sensitivity" v={it.sensitivity} />
      <F k="Duplicates" v={it.duplicates.length ? it.duplicates.map((d) => <div key={d.group_id}>group {d.group_id}: {d.role} ({d.kind}, {d.status})</div>) : undefined} />
      <F k="Reason" v={it.reason} />
      <div className="faint" style={{ marginTop: 8, fontSize: 11 }}>
        AI-generated by {it.provider ?? "?"}/{it.model ?? "?"}, prompt {it.prompt_version ?? "?"} — not human-verified
      </div>
    </div>
  );
}

export default function Organize() {
  const sum = useQuery({ queryKey: ["ext-summary"], queryFn: externalApi.summary, retry: false });
  const [sel, setSel] = useState<Sel>(null);
  const [text, setText] = useState("");
  const [q, setQ] = useState("");
  const [open, setOpen] = useState<ExtItem | null>(null);
  const [picked, setPicked] = useState<Set<number>>(new Set());
  const [moveTo, setMoveTo] = useState("");
  const bulk = useExtMutation((v: string | null) => externalApi.setDestination([...picked], v), () => { setPicked(new Set()); setMoveTo(""); });
  useEffect(() => { const t = setTimeout(() => setQ(text.trim()), 300); return () => clearTimeout(t); }, [text]);
  const s = sum.data;
  useEffect(() => {
    if (!s || sel) return;
    if (s.exceptions.length) setSel({ kind: "group", value: s.exceptions[0].group });
    else if (s.tree.length) setSel({ kind: "folder", value: s.tree[0].path });
  }, [s, sel]);
  const items = useInfiniteQuery({
    queryKey: ["ext-items", sel, q],
    enabled: !!sel,
    initialPageParam: 0,
    queryFn: ({ pageParam }) => externalApi.items({ [sel!.kind]: sel!.value, q: q || undefined, offset: pageParam, limit: LIMIT }),
    getNextPageParam: (last, all) => { const n = all.reduce((a, p) => a + p.items.length, 0); return n < last.total && last.items.length > 0 ? n : undefined; },
    retry: false,
  });
  const all = items.data?.pages.flatMap((p) => p.items) ?? [];
  const total = items.data?.pages[0]?.total ?? 0;
  const selectSet = (x: Sel) => { setSel(x); setOpen(null); setPicked(new Set()); };
  const openIt = open ? all.find((i) => i.content_id === open.content_id) ?? open : null;
  const toggle = (id: number) => setPicked((p) => { const n = new Set(p); if (n.has(id)) n.delete(id); else n.add(id); return n; });

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8, height: "100%", minHeight: 0 }}>
      <PageHead title="AI Organization" />
      <div className="notice warn"><b>Proposal only — edits here change the plan, never your original photos. Nothing is copied until you approve and execute the plan.</b></div>
      {sum.isLoading && <div className="empty">Loading...</div>}
      {sum.isError && <NotReady error={sum.error} />}
      {s && <Header s={s} />}
      {s && <FolderList s={s} />}
      {s && !s.taxonomy && <div className="notice">No folder taxonomy has been proposed yet. Analysis is in progress ({fmtNum(s.analysis?.done ?? 0)} done, {fmtNum(s.analysis?.pending ?? 0)} pending, {fmtNum(s.analysis?.retry ?? 0)} to retry).</div>}
      {s && s.taxonomy && (
        <div style={{ display: "grid", gridTemplateColumns: `240px 1fr ${openIt ? "340px" : ""}`, gap: 8, flex: 1, minHeight: 0 }}>
          <div className="panel" style={{ overflow: "auto", padding: 6 }}>
            <div className="muted" style={{ fontSize: 11, marginBottom: 4 }}>Proposed folders</div>
            {s.tree.length === 0 ? <div className="faint">No folders yet.</div> : <Tree s={s} sel={sel} onSel={selectSet} />}
            <div className="muted" style={{ fontSize: 11, margin: "10px 0 4px" }}>Exceptions</div>
            {s.exceptions.length === 0 && <div className="faint">None.</div>}
            {s.exceptions.map((e) => {
              const on = sel?.kind === "group" && sel.value === e.group;
              return (
                <div key={e.group} className="row" style={{ cursor: "pointer", background: on ? "var(--accent-bg)" : undefined, paddingLeft: 14 }} onClick={() => selectSet({ kind: "group", value: e.group })}>
                  <span style={{ flex: 1 }}>{e.group}</span><span className="muted">{fmtNum(e.count)}</span>
                </div>
              );
            })}
          </div>
          <div className="panel" style={{ display: "flex", flexDirection: "column", minHeight: 0 }}>
            <div className="ph">
              <input placeholder="Search description, tags, names" value={text} onChange={(e) => setText(e.target.value)} style={{ flex: 1 }} />
              <span className="muted">{sel ? `${sel.value} — ` : ""}{fmtNum(total)} images</span>
            </div>
            <div className="row" style={{ padding: "4px 8px", gap: 6, flexWrap: "wrap" }}>
              <button className="btn ghost sm" onClick={() => setPicked(new Set(all.map((i) => i.content_id)))}>Select all on page</button>
              <button className="btn ghost sm" disabled={picked.size === 0} onClick={() => setPicked(new Set())}>Clear</button>
              {picked.size > 0 && (
                <>
                  <b>{fmtNum(picked.size)} selected</b>
                  <input list="ext-folders" placeholder="Move to…" value={moveTo} onChange={(e) => setMoveTo(e.target.value)} style={{ minWidth: 200 }} />
                  <button className="btn sm" disabled={bulk.isPending || !moveTo.trim()} onClick={() => bulk.mutate(moveTo.trim())}>Move to…</button>
                  <button className="btn ghost sm" disabled={bulk.isPending} onClick={() => bulk.mutate(null)}>Restore AI proposal</button>
                </>
              )}
              <Err m={bulk} />
            </div>
            <div style={{ overflow: "auto", padding: 8, flex: 1 }}>
              {items.isError && <NotReady error={items.error} />}
              {items.isLoading && sel && <div className="empty">Loading...</div>}
              {items.data && all.length === 0 && <div className="empty">No images match.</div>}
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(160px, 1fr))", gap: 8 }}>
                {all.map((it) => (
                  <div key={it.content_id} onClick={() => setOpen(it)} style={{ cursor: "pointer", position: "relative", border: `1px solid ${open?.content_id === it.content_id ? "var(--accent)" : "var(--line)"}`, borderRadius: 4, padding: 4, background: "var(--bg2)" }}>
                    <input type="checkbox" checked={picked.has(it.content_id)} onClick={(e) => e.stopPropagation()} onChange={() => toggle(it.content_id)} style={{ position: "absolute", top: 8, left: 8, zIndex: 1 }} />
                    <img src={it.thumb_url} alt="" loading="lazy" style={{ width: "100%", height: 140, objectFit: "cover", display: "block", background: "var(--bg3)" }} />
                    <div style={{ fontSize: 11, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", marginTop: 3 }} title={it.file_name ?? it.original_name ?? ""}>{it.file_name ?? it.original_name ?? `#${it.content_id}`}</div>
                    <div className="row" style={{ gap: 3, flexWrap: "wrap" }}>
                      {it.edited && <Badge kind="accent">edited</Badge>}
                      {it.sensitivity && it.sensitivity !== "none" && it.sensitivity !== "normal" && <Badge kind="warn">{it.sensitivity}</Badge>}
                      {it.duplicates.length > 0 && <Badge kind="info">duplicate</Badge>}
                      {it.uncertainty && it.uncertainty !== "low" && <Badge kind="err">{it.uncertainty} uncertainty</Badge>}
                    </div>
                  </div>
                ))}
              </div>
              {items.hasNextPage && (
                <div style={{ textAlign: "center", padding: 10 }}>
                  <button className="btn" disabled={items.isFetchingNextPage} onClick={() => items.fetchNextPage()}>{items.isFetchingNextPage ? "Loading..." : `Load more (${fmtNum(all.length)} of ${fmtNum(total)})`}</button>
                </div>
              )}
            </div>
          </div>
          {openIt && (
            <div className="panel" style={{ minHeight: 0, overflow: "hidden" }}>
              <div className="ph"><b style={{ flex: 1 }}>Details</b><button className="btn ghost sm" onClick={() => setOpen(null)}>Close</button></div>
              <div style={{ height: "calc(100% - 30px)" }}><Details it={openIt} /></div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
