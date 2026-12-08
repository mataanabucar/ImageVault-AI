import { Suspense, lazy } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import { Activity, Moon, Sun, Vault } from "lucide-react";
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
import Nav from "./components/Nav";
import Overview from "./pages/Overview";
import Organize from "./pages/Organize";
import Projects from "./pages/Projects";
import ProjectWizard from "./pages/ProjectWizard";
import { AiModelsPage, VerifyPage } from "./pages/Tools";

const ReviewCenter = lazy(() => import("./pages/ReviewCenter"));
const Calibration = lazy(() => import("./pages/Calibration"));
const LearningCenter = lazy(() => import("./pages/LearningCenter"));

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
      <Nav />
      <main className="main">
        <Routes>
          <Route path="/" element={<Navigate to="/overview" replace />} />
          <Route path="/overview" element={<Overview />} />
          <Route path="/organize" element={<Organize />} />
          <Route path="/projects" element={<Projects />} />
          <Route path="/projects/:id" element={<ProjectWizard />} />
          <Route path="/review" element={<Suspense fallback={<div className="empty">Loading...</div>}><ReviewCenter /></Suspense>} />
          <Route path="/calibration" element={<Suspense fallback={<div className="empty">Loading...</div>}><Calibration /></Suspense>} />
          <Route path="/learning" element={<Suspense fallback={<div className="empty">Loading...</div>}><LearningCenter /></Suspense>} />
          <Route path="/verify" element={<VerifyPage />} />
          <Route path="/models" element={<AiModelsPage />} />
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
          <Route path="*" element={<Navigate to="/overview" replace />} />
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
