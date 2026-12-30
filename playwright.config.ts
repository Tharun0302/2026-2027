import { defineConfig } from "@playwright/test";
import { resolve } from "node:path";
import { mkdirSync } from "node:fs";
mkdirSync("data", { recursive: true });
export default defineConfig({
  testDir: "tests",
  workers: 1,
  timeout: 120000,
  expect: { timeout: 15000 },
  use: {
    baseURL: "http://127.0.0.1:8109",
    launchOptions: {
      args: [
        "--use-fake-ui-for-media-stream",
        "--use-fake-device-for-media-stream",
        "--use-file-for-fake-audio-capture=" + resolve("data/synthetic.wav"),
      ],
    },
    screenshot: "only-on-failure",
  },
  webServer: {
    command: ".venv\\Scripts\\python.exe -m tests.browser_server",
    url: "http://127.0.0.1:8109/api/v1/health",
    timeout: 60000,
    stdout: "ignore",
    stderr: "ignore",
  },
});
