import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "e2e",
  testMatch: ["**/views.ts", "**/live.ts"],
  webServer: {
    command:
      "pnpm exec vite preview --outDir ../src/neuratrace/web_dist --port 5173 --strictPort",
    url: "http://localhost:5173",
  },
  use: {
    launchOptions: {
      executablePath: (globalThis as any).process.env.NEURATRACE_BROWSER,
    },
    baseURL: "http://localhost:5173",
  },
});
