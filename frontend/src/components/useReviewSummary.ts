import { useQuery } from "@tanstack/react-query";
import { projectsApi } from "../api/projects";

/** Review summary (GET /review/summary, falling back to the legacy review queue). */
export function useReviewSummary(sourceIds?: number[], enabled = true) {
  return useQuery({ queryKey: ["review-summary", sourceIds ?? null], queryFn: () => projectsApi.reviewSummary(sourceIds), retry: false, refetchInterval: 15000, enabled });
}
export const reviewTotal = (kinds?: { count: number; informational?: boolean }[]) => (kinds ?? []).reduce((a, k) => a + (k.informational ? 0 : k.count || 0), 0);
export const reviewLink = (kind: string, projectId?: number) => `/review?kind=${encodeURIComponent(kind)}${projectId ? `&project=${projectId}` : ""}`;
