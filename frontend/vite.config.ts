import { defineConfig, loadEnv } from "vite";
import fs from "node:fs";
import react from "@vitejs/plugin-react";
import tailwind from "tailwindcss";
const env = loadEnv("development", process.cwd(), "");
export default defineConfig({
  plugins: [react()],
  css: {
    postcss: {
      plugins: [
        tailwind({ content: ["frontend/index.html", "frontend/src/**/*.tsx"] }),
      ],
    },
  },
  server: {
    host: env.LAN_HOST || "localhost",
    https: env.HTTPS_CERT
      ? {
          cert: fs.readFileSync(env.HTTPS_CERT),
          key: fs.readFileSync(env.HTTPS_KEY),
        }
      : undefined,
    proxy: { "/api": { target: "http://127.0.0.1:8000", xfwd: true } },
  },
});
