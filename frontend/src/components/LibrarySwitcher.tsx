import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link, useNavigate } from "react-router-dom";
import { Library as LibIcon } from "lucide-react";
import { ApiError, api } from "../api/client";
import { errMsg, fmtNum, useToast } from "./common";

/** Header library switcher. Hidden when the backend has no /libraries endpoint (404). */
export default function LibrarySwitcher() {
  const qc = useQueryClient();
  const toast = useToast();
  const navigate = useNavigate();
  const q = useQuery({ queryKey: ["libraries"], queryFn: api.libraries, retry: false, refetchInterval: 15000 });
  const act = useMutation({
    mutationFn: (id: string) => api.activateLibrary(id),
    onSuccess: () => {
      navigate("/overview", { replace: true });
      qc.invalidateQueries();
      toast("ok", "Library switched");
    },
    onError: (e) => toast("err", errMsg(e)),
  });
  if (q.isError && q.error instanceof ApiError && q.error.missing) return null;
  if (!q.data) return null;
  const { active, libraries } = q.data;
  return (
    <div className="row" style={{ gap: 4 }} data-testid="library-switcher">
      <LibIcon size={13} />
      <select aria-label="Active library" value={active} disabled={act.isPending}
        onChange={(e) => e.target.value !== active && act.mutate(e.target.value)} style={{ maxWidth: 200 }}>
        {libraries.map((l) => <option key={l.id} value={l.id}>{l.name}{l.images != null ? ` (${fmtNum(l.images)})` : ""}</option>)}
      </select>
      <Link className="btn ghost sm" to="/libraries" title="Manage libraries, backups and cross-library duplicates">Manage</Link>
    </div>
  );
}
