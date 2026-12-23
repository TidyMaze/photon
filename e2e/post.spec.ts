import { mkdirSync } from 'node:fs';
import { expect, test } from '@playwright/test';

test('Chrome denoises and displays a noisy HDR image', async ({ page }) => {
  test.setTimeout(180_000);
  const errors: string[] = [];
  page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
  page.on('pageerror', (error) => errors.push(error.message));
  const requests: string[] = [];
  page.on('request', (request) => requests.push(request.url()));
  // A page of our own on the dev server, without the application running behind.
  await page.route('**/post-harness', (route) => route.fulfill({ body: '<body style="margin:0"><canvas></canvas>', contentType: 'text/html' }));
  await page.goto('/post-harness');
  await page.evaluate(async () => {
    const { startHarness } = (await import('/e2e/post-harness.ts' as string)) as typeof import('./post-harness');
    Object.assign(window, { post: await startHarness(1280, 720) });
  });
  type Harness = Awaited<ReturnType<typeof import('./post-harness').startHarness>>;
  const call = <K extends keyof Harness>(name: K) =>
    page.evaluate<unknown, keyof Harness>((key) => (window as unknown as { post: Harness }).post[key](), name) as Promise<
      Awaited<ReturnType<Harness[K]>>
    >;

  mkdirSync('test-results', { recursive: true });
  const canvas = page.locator('canvas');
  await call('showNoisy');
  await canvas.screenshot({ path: 'test-results/post-noisy.png' });
  const realtime = await call('showDenoised');
  await canvas.screenshot({ path: 'test-results/post-denoiser.png' });
  // Nothing of the network is fetched before its first use.
  expect(requests.filter((url) => /oidn/i.test(url) && !url.includes('/src/post/'))).toEqual([]);
  const oidn = await call('showOidn');
  await canvas.screenshot({ path: 'test-results/post-oidn.png' });
  console.log(`OIDN 1280x720: ${oidn.coldMs} ms cold, ${oidn.warmMs} ms warm; RMSE ${oidn.noisyError.toFixed(4)} -> ${oidn.error.toFixed(4)}`);
  expect(oidn.error).toBeLessThan(0.3 * oidn.noisyError);
  await call('showExact');
  await canvas.screenshot({ path: 'test-results/post-exact.png' });
  console.log(`1280x720, ms: ${JSON.stringify(realtime.timings)}`);
  console.log(`linear RMSE: noisy ${realtime.noisyError.toFixed(4)}, denoised ${realtime.error.toFixed(4)}`);
  expect(realtime.error).toBeLessThan(0.3 * realtime.noisyError);
  expect(await call('validationError')).toBeNull();
  expect(errors).toEqual([]);
});
