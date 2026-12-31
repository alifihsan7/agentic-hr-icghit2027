import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Saat mengembangkan: `npm run dev` meneruskan /api ke server `python -m agentic_ds.web` (port 8000).
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, host: "127.0.0.1", proxy: { "/api": "http://127.0.0.1:8000" } },
});
