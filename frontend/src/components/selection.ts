import { useSyncExternalStore } from "react";
import type { ImageQuery } from "../api/types";

/** Session-wide "what the user last selected / filtered in the gallery". Lets other pages scope actions to it. */
interface State { ids: number[]; filter: ImageQuery | null }
let state: State = { ids: [], filter: null };
const subs = new Set<() => void>();
const emit = () => subs.forEach((f) => f());

export function setGallerySelection(ids: Iterable<number>) {
  const arr = Array.from(ids);
  if (arr.length === state.ids.length && arr.every((v, i) => v === state.ids[i])) return;
  state = { ...state, ids: arr };
  emit();
}
export function setGalleryFilter(filter: ImageQuery | null) {
  if (JSON.stringify(filter) === JSON.stringify(state.filter)) return;
  state = { ...state, filter };
  emit();
}
export const useGalleryState = () =>
  useSyncExternalStore((cb) => { subs.add(cb); return () => { subs.delete(cb); }; }, () => state);

/** Filter without paging/sort fields, for use as a scope filter. */
export const scopeFilter = (q: ImageQuery): ImageQuery => ({ ...q, sort: undefined, offset: undefined, limit: undefined });
