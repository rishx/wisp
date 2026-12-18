import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Port 15173 avoids Windows Hyper-V/WSL2 reserved ranges; host: true enables phone access on LAN
export default defineConfig({
  plugins: [react()],
  base: "/console/",
  server: {
    host: true,
    port: 15173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/demo": "http://127.0.0.1:8000",
    },
  },
});
