import { useEffect, useState } from "react";
import { useInfiniteQuery, useQuery } from "@tanstack/react-query";
import { ChevronDown, ChevronRight } from "lucide-react";
import { externalApi } from "../api/external";
import type { ExtItem, ExtSummary } from "../api/external";
import { Badge, NotReady, PageHead, fmtBytes, fmtNum } from "../components/common";

const LIMIT = 200;
type Sel = { kind: "folder" | "group"; value: string } | null;

function Stat({ label, children }: { label: string; children: React.ReactNode }) {
  return <div className="panel" style={{ padding: "6px 10px", minWidth: 120 }}><div className="muted" style={{ fontSize: 11 }}>{label}</div><div><b>{children}</b></div></div>;
}

function Header({ s }: { s: ExtSummary }) {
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
      </div>
    </div>
  );
}

function Tree({ s, sel, onSel }: { s: ExtSummary; sel: Sel; onSel: (x: Sel) => void }) {
  const [closed, setClosed] = useState<Record<string, boolean>>({});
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
        return (
          <div key={n.path} className="row" style={{ paddingLeft: n.depth * 14, background: on ? "var(--accent-bg)" : undefined, cursor: "pointer", gap: 2 }}>
            <span style={{ width: 14 }} onClick={() => kids && setClosed({ ...closed, [n.path]: !closed[n.path] })}>
              {kids ? (closed[n.path] ? <ChevronRight size={12} /> : <ChevronDown size={12} />) : null}
            </span>
            <span style={{ flex: 1, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={n.path} onClick={() => onSel({ kind: "folder", value: n.path })}>
              {n.path.split("/").pop()}
            </span>
            <span className="muted" onClick={() => onSel({ kind: "folder", value: n.path })}>{fmtNum(n.count)}</span>
          </div>
        );
      })}
    </div>
  );
}

function Details({ it }: { it: ExtItem }) {
  const F = ({ k, v }: { k: string; v?: React.ReactNode }) => (v === undefined || v === null || v === "" ? null : <div style={{ marginBottom: 4 }}><div className="muted" style={{ fontSize: 11 }}>{k}</div><div>{v}</div></div>);
  const chips = (a?: string[]) => (a && a.length ? <div className="chips">{a.map((t) => <span key={t} className="chip">{t}</span>)}</div> : undefined);
  return (
    <div style={{ padding: 8, overflow: "auto", height: "100%" }}>
      <img src={it.thumb_url} alt="" style={{ width: "100%", maxHeight: 320, objectFit: "contain", background: "var(--bg3)" }} />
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
  const selectSet = (x: Sel) => { setSel(x); setOpen(null); };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8, height: "100%", minHeight: 0 }}>
      <PageHead title="AI Organization" />
      <div className="notice warn"><b>Proposal only — nothing has been copied, renamed or moved. The copy-only plan runs only after you approve it.</b></div>
      {sum.isLoading && <div className="empty">Loading...</div>}
      {sum.isError && <NotReady error={sum.error} />}
      {s && <Header s={s} />}
      {s && !s.taxonomy && <div className="notice">No folder taxonomy has been proposed yet. Analysis is in progress ({fmtNum(s.analysis?.done ?? 0)} done, {fmtNum(s.analysis?.pending ?? 0)} pending, {fmtNum(s.analysis?.retry ?? 0)} to retry).</div>}
      {s && s.taxonomy && (
        <div style={{ display: "grid", gridTemplateColumns: `240px 1fr ${open ? "340px" : ""}`, gap: 8, flex: 1, minHeight: 0 }}>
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
            <div style={{ overflow: "auto", padding: 8, flex: 1 }}>
              {items.isError && <NotReady error={items.error} />}
              {items.isLoading && sel && <div className="empty">Loading...</div>}
              {items.data && all.length === 0 && <div className="empty">No images match.</div>}
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(160px, 1fr))", gap: 8 }}>
                {all.map((it) => (
                  <div key={it.content_id} onClick={() => setOpen(it)} style={{ cursor: "pointer", border: `1px solid ${open?.content_id === it.content_id ? "var(--accent)" : "var(--line)"}`, borderRadius: 4, padding: 4, background: "var(--bg2)" }}>
                    <img src={it.thumb_url} alt="" loading="lazy" style={{ width: "100%", height: 140, objectFit: "cover", display: "block", background: "var(--bg3)" }} />
                    <div style={{ fontSize: 11, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap", marginTop: 3 }} title={it.file_name ?? it.original_name ?? ""}>{it.file_name ?? it.original_name ?? `#${it.content_id}`}</div>
                    <div className="row" style={{ gap: 3, flexWrap: "wrap" }}>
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
          {open && (
            <div className="panel" style={{ minHeight: 0, overflow: "hidden" }}>
              <div className="ph"><b style={{ flex: 1 }}>Details</b><button className="btn ghost sm" onClick={() => setOpen(null)}>Close</button></div>
              <div style={{ height: "calc(100% - 30px)" }}><Details it={open} /></div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
