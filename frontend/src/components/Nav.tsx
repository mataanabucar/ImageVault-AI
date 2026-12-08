import { useEffect, useState } from "react";
import { NavLink, useLocation } from "react-router-dom";
import { Activity, Archive, ChevronDown, ChevronRight, ClipboardCheck, Copy, Cpu, Crosshair, Database, FlaskConical, FolderKanban, FolderTree, GalleryVerticalEnd, HardDrive, LayoutDashboard, Library as LibIcon, PackageCheck, Search, Settings as Cog, ShieldCheck, ShieldOff, Tags, Users } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { useReviewSummary, reviewTotal } from "./useReviewSummary";

interface Item { experimental?: boolean; to: string; label: string; icon: LucideIcon; badge?: boolean; end?: boolean }
interface Group { id: string; label: string; items: Item[] }

export const NAV_GROUPS: Group[] = [
  { id: "workspace", label: "Workspace", items: [
    { to: "/overview", label: "Overview", icon: LayoutDashboard },
    { to: "/projects", label: "Organization projects", icon: FolderKanban },
    { to: "/organize", label: "AI Organization", icon: FolderTree },
    { to: "/dashboard", label: "Processing activity", icon: Activity },
  ] },
  { id: "explore", label: "Explore", items: [
    { to: "/library", label: "Library", icon: GalleryVerticalEnd },
    { to: "/search", label: "Search", icon: Search },
    { to: "/categories", label: "Categories", icon: Tags },
    { to: "/people", label: "People", icon: Users },
  ] },
  { id: "review", label: "Review", items: [
    { to: "/review", label: "Review center", icon: ClipboardCheck, badge: true },
    { to: "/calibration", label: "Classification calibration", icon: Crosshair },
    { to: "/learning", label: "Learning Center", icon: FlaskConical, experimental: true },
    { to: "/duplicates", label: "Duplicates", icon: Copy },
    { to: "/exclusions", label: "Exclusions", icon: ShieldOff },
  ] },
  { id: "archive", label: "Archive", items: [
    { to: "/consolidation", label: "Create archive", icon: PackageCheck },
    { to: "/archives", label: "Managed archives & sync", icon: Archive },
    { to: "/verify", label: "Archive verification", icon: ShieldCheck },
    { to: "/storage", label: "Storage", icon: Database },
  ] },
  { id: "manage", label: "Manage", items: [
    { to: "/sources", label: "Sources", icon: HardDrive },
    { to: "/libraries", label: "Libraries", icon: LibIcon },
    { to: "/models", label: "AI models", icon: Cpu },
    { to: "/settings", label: "Settings", icon: Cog },
  ] },
];

const KEY = "iv.nav.collapsed";
const load = (): Record<string, boolean> => { try { return JSON.parse(localStorage.getItem(KEY) ?? "{}"); } catch { return {}; } };

export default function Nav() {
  const [collapsed, setCollapsed] = useState<Record<string, boolean>>(load);
  const loc = useLocation();
  const summary = useReviewSummary();
  const total = reviewTotal(summary.data);
  useEffect(() => { try { localStorage.setItem(KEY, JSON.stringify(collapsed)); } catch { /* ignore */ } }, [collapsed]);
  // Never hide the group that holds the current page.
  useEffect(() => {
    const g = NAV_GROUPS.find((x) => x.items.some((i) => loc.pathname === i.to || loc.pathname.startsWith(i.to + "/")));
    if (g) setCollapsed((c) => (c[g.id] ? { ...c, [g.id]: false } : c));
  }, [loc.pathname]);
  return (
    <nav className="rail" aria-label="Main navigation">
      {NAV_GROUPS.map((g) => {
        const open = !collapsed[g.id];
        const groupTotal = g.items.some((i) => i.badge) ? total : 0;
        return (
          <div className="nav-group" key={g.id}>
            <button className="nav-head" aria-expanded={open} aria-controls={`nav-${g.id}`} onClick={() => setCollapsed({ ...collapsed, [g.id]: open })}>
              {open ? <ChevronDown size={11} /> : <ChevronRight size={11} />}<span>{g.label}</span>
              {!open && groupTotal > 0 && <span className="nav-badge" aria-label={`${groupTotal} items to review`}>{groupTotal > 999 ? "999+" : groupTotal}</span>}
            </button>
            {open && (
              <div id={`nav-${g.id}`}>
                {g.items.map((n) => (
                  <NavLink key={n.to} to={n.to} end={n.end} className={({ isActive }) => (isActive ? "active" : "")}>
                    <n.icon size={15} /><span className="nav-label">{n.label}</span>
                    {n.experimental && <span className="badge warn" style={{ marginLeft: "auto" }}>Experimental</span>}
                    {n.badge && total > 0 && <span className="nav-badge" title="Items waiting for your review" aria-label={`${total} items to review`}>{total > 999 ? "999+" : total}</span>}
                  </NavLink>
                ))}
              </div>
            )}
          </div>
        );
      })}
    </nav>
  );
}
