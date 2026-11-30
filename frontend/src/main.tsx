import React from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter } from "react-router-dom";
import App from "./App";
import { ToastProvider } from "./components/common";
import "./styles.css";

// Images without a thumbnail/preview (corrupt, unsupported, offline source) get a labelled placeholder.
const NO_PREVIEW = "data:image/svg+xml;utf8," + encodeURIComponent(
  '<svg xmlns="http://www.w3.org/2000/svg" width="160" height="120" viewBox="0 0 160 120">' +
  '<rect width="160" height="120" fill="#2a2d33"/><path d="M58 78l16-20 12 14 8-9 14 15z" fill="#555b66"/>' +
  '<circle cx="98" cy="46" r="7" fill="#555b66"/><text x="80" y="104" font-family="Segoe UI,sans-serif" font-size="11" ' +
  'fill="#8a909c" text-anchor="middle">No preview</text></svg>');
window.addEventListener("error", (e) => {
  const el = e.target as HTMLImageElement | null;
  if (el && el.tagName === "IMG" && el.src !== NO_PREVIEW) { el.src = NO_PREVIEW; }
}, true);

const qc = new QueryClient({ defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: false, staleTime: 5000 } } });

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <QueryClientProvider client={qc}>
      <ToastProvider>
        <BrowserRouter>
          <App />
        </BrowserRouter>
      </ToastProvider>
    </QueryClientProvider>
  </React.StrictMode>,
);
