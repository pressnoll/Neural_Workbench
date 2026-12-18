import {defineConfig} from "@playwright/test";
export default defineConfig({testDir:"e2e",testMatch:"**/views.ts",webServer:{command:"pnpm dev",url:"http://localhost:5173"},use:{launchOptions:{executablePath:(globalThis as any).process.env.NWB_BROWSER},baseURL:"http://localhost:5173"}});
