import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// https://vite.dev/config/
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const base = mode === "pages" ? "/microscientist-ai/" : env.VITE_BASE_PATH || "/";
  return {
    base,
    define: { "import.meta.env.VITE_DEMO_MODE": JSON.stringify(mode === "pages" ? "true" : env.VITE_DEMO_MODE || "false"), "import.meta.env.VITE_API_BASE": JSON.stringify(mode === "pages" ? "" : env.VITE_API_BASE || "") },
    plugins: [react(), tailwindcss()],
    server: {
      port: 5173,
      // Local FastAPI only — remote VITE_API_BASE is used by the browser directly
      proxy: {
        "/api": "http://127.0.0.1:8000",
      },
    },
    preview: {
      port: 4173,
    },
    build: {
      outDir: "dist",
      sourcemap: false,
      chunkSizeWarningLimit: 1200,
    },
    optimizeDeps: {
      exclude: ["onnxruntime-web"],
    },
    assetsInclude: ["**/*.onnx", "**/*.wasm"],
  };
});
