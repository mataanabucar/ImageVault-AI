import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import type { ImageItem } from "../api/types";
import { thumbUrl } from "../api/client";

export interface GalleryProps {
  items: ImageItem[];
  total: number;
  loading?: boolean;
  onNeedMore?: () => void;
  selected: Set<number>;
  onSelectedChange: (s: Set<number>) => void;
  cursor: number | null;               // content_id
  onCursorChange: (id: number | null) => void;
  onOpen?: (item: ImageItem) => void;
  onEscape?: () => void;
  size?: number;
  showScore?: boolean;
}

const GAP = 6;

export default function Gallery(p: GalleryProps) {
  const { items, total, onNeedMore, selected, onSelectedChange, cursor, onCursorChange } = p;
  const size = p.size ?? 150;
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(800);
  const anchor = useRef<number | null>(null);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setWidth(el.clientWidth));
    ro.observe(el);
    setWidth(el.clientWidth);
    return () => ro.disconnect();
  }, []);

  const cols = Math.max(1, Math.floor((width - GAP) / (size + GAP)));
  const cell = Math.floor((width - GAP * (cols + 1) - 2) / cols);
  const rowH = cell + GAP;
  const rows = Math.ceil(items.length / cols);
  const virt = useVirtualizer({ count: rows, getScrollElement: () => ref.current, estimateSize: () => rowH, overscan: 4 });
  useEffect(() => { virt.measure(); }, [rowH, virt]);

  const vItems = virt.getVirtualItems();
  const lastRow = vItems.length ? vItems[vItems.length - 1].index : 0;
  useEffect(() => {
    if (onNeedMore && items.length < total && lastRow >= rows - 3) onNeedMore();
  }, [lastRow, rows, items.length, total, onNeedMore]);

  const idxOf = useMemo(() => {
    const m = new Map<number, number>();
    items.forEach((it, i) => m.set(it.content_id, i));
    return m;
  }, [items]);

  const scrollToIdx = useCallback((i: number) => virt.scrollToIndex(Math.floor(i / cols), { align: "auto" }), [virt, cols]);

  const click = (e: React.MouseEvent, it: ImageItem, i: number) => {
    ref.current?.focus();
    onCursorChange(it.content_id);
    if (e.shiftKey && anchor.current != null) {
      const [a, b] = [Math.min(anchor.current, i), Math.max(anchor.current, i)];
      const s = e.ctrlKey || e.metaKey ? new Set(selected) : new Set<number>();
      for (let k = a; k <= b; k++) s.add(items[k].content_id);
      onSelectedChange(s);
    } else if (e.ctrlKey || e.metaKey) {
      const s = new Set(selected);
      s.has(it.content_id) ? s.delete(it.content_id) : s.add(it.content_id);
      onSelectedChange(s);
      anchor.current = i;
    } else {
      onSelectedChange(new Set([it.content_id]));
      anchor.current = i;
    }
  };

  const onKey = (e: React.KeyboardEvent) => {
    if (!items.length) return;
    const cur = cursor != null ? idxOf.get(cursor) ?? 0 : -1;
    let next = cur;
    switch (e.key) {
      case "ArrowRight": next = Math.min(items.length - 1, cur + 1); break;
      case "ArrowLeft": next = Math.max(0, cur - 1); break;
      case "ArrowDown": next = Math.min(items.length - 1, cur + cols); break;
      case "ArrowUp": next = Math.max(0, cur - cols); break;
      case "Home": next = 0; break;
      case "End": next = items.length - 1; break;
      case " ": {
        e.preventDefault();
        if (cur >= 0) {
          const s = new Set(selected);
          const id = items[cur].content_id;
          s.has(id) ? s.delete(id) : s.add(id);
          onSelectedChange(s);
          anchor.current = cur;
        }
        return;
      }
      case "Enter": if (cur >= 0) { e.preventDefault(); p.onOpen?.(items[cur]); } return;
      case "Escape": if (selected.size) onSelectedChange(new Set()); else p.onEscape?.(); return;
      case "a": case "A":
        if (e.ctrlKey || e.metaKey) { e.preventDefault(); onSelectedChange(new Set(items.map((x) => x.content_id))); }
        return;
      default: return;
    }
    e.preventDefault();
    if (next < 0) next = 0;
    onCursorChange(items[next].content_id);
    if (e.shiftKey) {
      const a = anchor.current ?? cur;
      anchor.current = a;
      const s = new Set<number>();
      for (let k = Math.min(a, next); k <= Math.max(a, next); k++) s.add(items[k].content_id);
      onSelectedChange(s);
    } else {
      anchor.current = next;
      onSelectedChange(new Set([items[next].content_id]));
    }
    scrollToIdx(next);
  };

  return (
    <div className="gallery" ref={ref} tabIndex={0} onKeyDown={onKey}>
      {items.length === 0 && !p.loading && <div className="empty">No images match the current filters.</div>}
      {p.loading && items.length === 0 && <div className="empty">Loading...</div>}
      <div style={{ height: virt.getTotalSize(), position: "relative" }}>
        {vItems.map((vr) => {
          const start = vr.index * cols;
          const slice = items.slice(start, start + cols);
          return (
            <div key={vr.key} className="gal-row" style={{ top: vr.start, height: rowH, paddingTop: GAP }}>
              {slice.map((it, k) => {
                const i = start + k;
                const sel = selected.has(it.content_id);
                return (
                  <div key={it.content_id}
                    className={`cell ${sel ? "sel" : ""} ${cursor === it.content_id ? "cur" : ""} ${it.excluded ? "excl" : ""}`}
                    style={{ width: cell, height: cell }}
                    title={`${it.name}\n${it.path}`}
                    onClick={(e) => click(e, it, i)}
                    onDoubleClick={() => p.onOpen?.(it)}>
                    <img src={it.thumb_url || thumbUrl(it.content_id)} loading="lazy" alt={it.name} draggable={false} />
                    <div className="nm">{it.name}</div>
                    <div className="tag">
                      {it.file_count > 1 && <span className="badge">x{it.file_count}</span>}
                      {it.dup_group_id != null && <span className="badge warn">dup</span>}
                      {it.origin === "uncertain" && <span className="badge">?</span>}
                      {it.excluded && <span className="badge">excl</span>}
                      {p.showScore && it.semantic_score != null && <span className="badge" title="Cosine similarity, not a probability">sim {it.semantic_score.toFixed(3)}</span>}
                    </div>
                  </div>
                );
              })}
            </div>
          );
        })}
      </div>
    </div>
  );
}
