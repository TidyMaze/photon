import { defineConfig } from '@playwright/test';

// A random port, so agents and a running dev server never collide.
process.env.E2E_PORT ??= String(20_000 + Math.floor(Math.random() * 40_000));
const port = process.env.E2E_PORT;

export default defineConfig({
  testDir: 'e2e',
  reporter: [['list']],
  // One worker: the pages share the one GPU of the machine.
  workers: 1,
  timeout: 60_000,
  use: {
    baseURL: `http://localhost:${port}`,
    // The installed Chrome in its headless mode: the real Tint compiler and the real Metal adapter.
    channel: 'chrome',
    viewport: { width: 1280, height: 720 },
  },
  webServer: {
    // Runs beside a dev server that is already open on this project.
    command: `bunx vite --port ${port} --strictPort --bypass-lock`,
    url: `http://localhost:${port}`,
    reuseExistingServer: false,
  },
});
