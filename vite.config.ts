import { defineConfig } from 'vitest/config';

export default defineConfig({
  // Relative, so that the build also runs from a sub-folder, as on GitHub Pages.
  base: './',
  // Two servers must not rewrite the same dependency cache.
  cacheDir: process.env.E2E_PORT ? 'node_modules/.vite-e2e' : 'node_modules/.vite',
  build: { target: 'esnext' },
  worker: { format: 'es' },
  test: {
    include: ['test/**/*.test.ts'],
    // Dawn is a native addon: one process per file, and few at once since they share the GPU.
    pool: 'forks',
    maxWorkers: 2,
    testTimeout: 60_000,
  },
});
