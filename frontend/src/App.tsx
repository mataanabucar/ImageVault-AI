import { NavLink, Navigate, Route, Routes } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { Activity, Archive, Copy, Database, Library as LibIcon, GalleryVerticalEnd, HardDrive, LayoutDashboard, PackageCheck, Search, Settings as Cog, ShieldOff, Tags, Users, Sun, Moon, Vault } from "lucide-react";
import { api } from "./api/client";
import { Badge, JOB_STATE_KIND, useTheme } from "./components/common";
import { JobControls, activeJobOf, useJobs } from "./components/jobs";
import { Bar } from "./components/common";
import Dashboard from "./pages/Dashboard";
import Sources from "./pages/Sources";
import Library from "./pages/Library";
import Duplicates from "./pages/Duplicates";
import Categories from "./pages/Categories";
import People from "./pages/People";
import SearchPage from "./pages/Search";
import Exclusions from "./pages/Exclusions";
import Consolidation from "./pages/Consolidation";
import Archives from "./pages/Archives";
import SettingsPage from "./pages/Settings";
import LibrariesPage from "./pages/Libraries";
import StoragePage from "./pages/Storage";
import LibrarySwitcher from "./components/LibrarySwitcher";

const NAV = [
  { to: "/dashboard", label: "Dashboard", icon: LayoutDashboard },
  { to: "/sources", label: "Sources", icon: HardDrive },
  { to: "/library", label: "Library", icon: GalleryVerticalEnd },
  { to: "/duplicates", label: "Duplicates", icon: Copy },
  { to: "/categories", label: "Categories", icon: Tags },
  { to: "/people", label: "People", icon: Users },
  { to: "/search", label: "Search", icon: Search },
  { to: "/exclusions", label: "Exclusions", icon: ShieldOff },
  { to: "/consolidation", label: "Consolidation", icon: PackageCheck },
  { to: "/archives", label: "Archives", icon: Archive },
  { to: "/storage", label: "Storage", icon: Database },
  { to: "/libraries", label: "Libraries", icon: LibIcon },
  { to: "/settings", label: "Settings & Activity", icon: Cog },
];

function TopJob() {
  const jobs = useJobs();
  const job = activeJobOf(jobs.data);
  if (!job) return <div className="muted">{jobs.isError ? "Backend offline" : "No active job"}</div>;
  return (
    <div className="job-mini">
      <b>#{job.id} {job.kind}</b>
      <Badge kind={JOB_STATE_KIND[job.state]}>{job.state}</Badge>
      <span className="muted">{job.stage ?? ""}</span>
      <div style={{ flex: 1, minWidth: 80 }}><Bar done={job.progress_done} total={job.progress_total} /></div>
      <span className="muted">{job.progress_done.toLocaleString()}{job.progress_total ? `/${job.progress_total.toLocaleString()}` : ""}</span>
      <JobControls job={job} small />
    </div>
  );
}

export default function App() {
  const [theme, setTheme] = useTheme();
  const health = useQuery({ queryKey: ["health"], queryFn: api.health, refetchInterval: 10000, retry: false });
  return (
    <div className="shell">
      <div className="topbar">
        <div className="brand"><Vault size={16} /> ImageVault AI</div>
        <LibrarySwitcher />
        <TopJob />
        <div className="grow" />
        <button className="btn ghost sm" title="Toggle theme" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>
          {theme === "dark" ? <Sun size={14} /> : <Moon size={14} />}
        </button>
      </div>
      <nav className="rail">
        {NAV.map((n) => (
          <NavLink key={n.to} to={n.to} className={({ isActive }) => (isActive ? "active" : "")}>
            <n.icon size={15} /> {n.label}
          </NavLink>
        ))}
      </nav>
      <main className="main">
        <Routes>
          <Route path="/" element={<Navigate to="/dashboard" replace />} />
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/sources" element={<Sources />} />
          <Route path="/library" element={<Library />} />
          <Route path="/duplicates" element={<Duplicates />} />
          <Route path="/categories" element={<Categories />} />
          <Route path="/people" element={<People />} />
          <Route path="/search" element={<SearchPage />} />
          <Route path="/exclusions" element={<Exclusions />} />
          <Route path="/consolidation" element={<Consolidation />} />
          <Route path="/archives" element={<Archives />} />
          <Route path="/storage" element={<StoragePage />} />
          <Route path="/libraries" element={<LibrariesPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="*" element={<Navigate to="/dashboard" replace />} />
        </Routes>
      </main>
      <div className="statusbar">
        <Activity size={11} />
        {health.data ? <span className="ok">Backend v{health.data.version}</span> : <span className="err">{health.isLoading ? "Connecting..." : "Backend offline"}</span>}
        {health.data && <span className="mono">{health.data.data_dir}</span>}
        <span className="grow" />
        <span>Sources are read-only. Nothing is deleted, moved or modified.</span>
      </div>
    </div>
  );
}
