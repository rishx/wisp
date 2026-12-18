import { defineConfig } from "vite";

// Build a single self-contained IIFE bundle (dist/widget.iife.js) for 1-line client embeds
export default defineConfig({
  build: {
    lib: {
      entry: "src/widget.ts",
      name: "WispWidget",
      formats: ["iife"],
      fileName: () => "widget.iife.js",
    },
    minify: "esbuild",
    sourcemap: false,
  },
});
