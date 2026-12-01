import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

declare const process: { env: Record<string, string | undefined> };

// Backend proxy target. Production default is 8765; the v0.3.0 dev backend runs on 8775:
//   IMAGEVAULT_API_PORT=8775 npm run dev   (or IMAGEVAULT_API_URL=http://127.0.0.1:8775)
const target = process.env.IMAGEVAULT_API_URL ?? `http://127.0.0.1:${process.env.IMAGEVAULT_API_PORT ?? "8765"}`;

export default defineConfig({
  plugins: [react()],
  server: {
    port: Number(process.env.IMAGEVAULT_UI_PORT ?? 5173),
    proxy: { "/api": { target, changeOrigin: true } },
  },
  build: { outDir: "dist", sourcemap: false },
});
