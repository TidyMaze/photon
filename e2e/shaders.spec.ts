import { readdirSync } from 'node:fs';
import { expect, test } from '@playwright/test';

const modules = readdirSync(new URL('../src/shaders', import.meta.url))
  .filter((file) => file.endsWith('.wgsl'))
  .map((file) => file.replace('.wgsl', ''));

test('Chrome exposes a hardware WebGPU adapter', async ({ page }) => {
  await page.goto('/');
  const adapter = await page.evaluate(async () => {
    const found = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    return found && { vendor: found.info.vendor, fallback: found.info.isFallbackAdapter, features: [...found.features] };
  });
  expect(adapter).toMatchObject({ vendor: 'apple', fallback: false });
  expect(adapter!.features).toEqual(expect.arrayContaining(['timestamp-query', 'float32-filterable']));
});

for (const name of modules) {
  test(`Chrome compiles ${name}.wgsl`, async ({ page }) => {
    await page.goto('/');
    const errors = await page.evaluate(async (module) => {
      const { shader } = (await import('/src/shaders/compose.ts' as string)) as typeof import('../src/shaders/compose');
      const adapter = await navigator.gpu.requestAdapter();
      const device = await adapter!.requestDevice({ requiredFeatures: ['subgroups', 'shader-f16'] });
      const info = await device.createShaderModule({ code: shader(module) }).getCompilationInfo();
      return info.messages.filter((message) => message.type === 'error').map((e) => `${e.lineNum}: ${e.message}`);
    }, name);
    expect(errors).toEqual([]);
  });
}
