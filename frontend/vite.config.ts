import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/health": "http://127.0.0.1:8000",
      "/synthesize": "http://127.0.0.1:8000",
      "/jobs": "http://127.0.0.1:8000",
      "/history": "http://127.0.0.1:8000",
      "/experiments": "http://127.0.0.1:8000",
    },
  },
});
