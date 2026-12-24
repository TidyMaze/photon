import { expect, test, type CDPSession, type Page } from '@playwright/test';
import { PNG } from 'pngjs';
import { blueSky, brightness, DEMOS, difference, drop, open, picture, samples, SLOW, slide, tetrahedron, waitForSamples, watchErrors } from './helpers';

// The WebGL2 viewer, as a phone without WebGPU gets it.
test.describe.configure({ timeout: 240_000 });
test.use({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true });

const noWebGpu = (page: Page) => page.addInitScript(() => delete (Navigator.prototype as { gpu?: unknown }).gpu);

async function openGl(page: Page, scene = 'cornell'): Promise<void> {
  await noWebGpu(page);
  await open(page, scene);
  await expect(page.locator('#engine')).toHaveText('WebGL2');
}

const openPanel = (page: Page) => page.getByRole('button', { name: /Réglages/ }).tap();

/** The picture once the camera has eased to its place and settled. */
async function settled(page: Page, atLeast = 16): Promise<PNG> {
  await page.waitForTimeout(1500);
  return picture(page, atLeast);
}

type Point = [number, number];

/** Fingers that go from `from` to `to` together. */
async function fingers(session: CDPSession, from: Point[], to: Point[]): Promise<void> {
  const at = (share: number) =>
    from.map(([x, y], id) => ({ id, x: x + (to[id]![0] - x) * share, y: y + (to[id]![1] - y) * share }));
  await session.send('Input.dispatchTouchEvent', { type: 'touchStart', touchPoints: at(0) });
  for (let step = 1; step <= 8; step++) await session.send('Input.dispatchTouchEvent', { type: 'touchMove', touchPoints: at(step / 8) });
  await session.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] });
}

const size = async (page: Page) =>
  (await page.locator('#resolution').textContent())!.split('×').map((part) => Number(part.replace(/\D/g, ''))) as Point;

for (const id of DEMOS) {
  test(`${id} opens with WebGL2, accumulates, and is as bright as with WebGPU`, async ({ page, context }) => {
    const errors = watchErrors(page);
    await openGl(page, id);
    const first = await samples(page);
    await waitForSamples(page, first + 4);
    const gl = brightness(await picture(page, 96));
    const other = await context.newPage();
    await open(other, id);
    await expect(other.locator('#engine')).toHaveText('WebGPU');
    await other.bringToFront();
    const gpu = brightness(await picture(other, 96));
    console.log(`${id}: brightness WebGL2 ${gl.toFixed(2)}, WebGPU ${gpu.toFixed(2)}`);
    expect(Math.abs(gl / gpu - 1)).toBeLessThan(0.03);
    expect(errors).toEqual([]);
  });
}

test('the panel starts closed on a touch screen, and its button names no key', async ({ page }) => {
  await openGl(page);
  await expect(page.locator('#panel')).toBeHidden();
  await expect(page.getByRole('button', { name: /Réglages/ })).toHaveText('Réglages', { useInnerText: true });
  await openPanel(page);
  await expect(page.locator('#panel')).toBeVisible();
});

test('one finger turns, two pinch and pan, a double tap focuses', async ({ page }) => {
  const errors = watchErrors(page);
  await openGl(page);
  const session = await page.context().newCDPSession(page);
  const start = await settled(page);
  await fingers(session, [[120, 420]], [[260, 440]]);
  const turned = await settled(page);
  expect(difference(start, turned)).toBeGreaterThan(2);
  await fingers(session, [[150, 420], [240, 420]], [[60, 420], [330, 420]]);
  const near = await settled(page);
  expect(difference(turned, near)).toBeGreaterThan(2);
  await fingers(session, [[150, 380], [240, 380]], [[150, 500], [240, 500]]);
  expect(difference(near, await settled(page))).toBeGreaterThan(2);

  await openPanel(page);
  await slide(page, 'aperture', 8);
  const focus = await page.locator('#focus').inputValue();
  await page.getByRole('button', { name: /Réglages/ }).tap();
  await page.waitForTimeout(1000);
  await page.touchscreen.tap(195, 300);
  await page.touchscreen.tap(195, 300);
  await expect.poll(() => page.locator('#focus').inputValue(), SLOW).not.toBe(focus);
  expect(errors).toEqual([]);
});

test('the sun, the exposure and the lens change the picture', async ({ page }) => {
  const errors = watchErrors(page);
  await openGl(page, 'exterieur');
  await openPanel(page);
  let last = await settled(page);
  const changes = async (id: string, value: number) => {
    await slide(page, id, value);
    const next = await settled(page);
    const moved = difference(last, next);
    console.log(`${id}: ${moved.toFixed(2)}`);
    expect(moved, id).toBeGreaterThan(0.5);
    last = next;
  };
  for (const [id, value] of [['sun-height', 70], ['sun-direction', 100], ['exposure', 1.5]] as const) await changes(id, value);
  // Noise counts in the difference too: the lens is judged where its blur is far above it, on sharp edges close by.
  await openGl(page, 'nature-morte');
  await openPanel(page);
  await slide(page, 'focus', -0.5);
  last = await settled(page);
  await changes('aperture', 8);
  await changes('focus', 1);
  await page.locator('#denoise').uncheck();
  await waitForSamples(page, 8);
  expect(errors).toEqual([]);
});

test('a dropped .glb is framed and a dropped .hdr lights it', async ({ page }) => {
  const errors = watchErrors(page);
  await openGl(page);
  await drop(page, 'pyramide.glb', await tetrahedron());
  await expect.poll(async () => (await page.locator('#triangles').textContent())!.trim(), SLOW).toBe('4');
  await expect(page.locator('#message')).toBeHidden(SLOW);
  const framed = await settled(page);
  await drop(page, 'bleu.hdr', blueSky());
  await expect.poll(async () => difference(framed, await picture(page, 4)), SLOW).toBeGreaterThan(10);
  expect(errors).toEqual([]);
});

test('the saved PNG is not empty', async ({ page }) => {
  await openGl(page);
  await waitForSamples(page, 8);
  await openPanel(page);
  const [download] = await Promise.all([page.waitForEvent('download'), page.locator('#save').tap()]);
  const chunks: Buffer[] = [];
  for await (const chunk of await download.createReadStream()) chunks.push(chunk as Buffer);
  const png = PNG.sync.read(Buffer.concat(chunks));
  expect([png.width, png.height]).toEqual([1170, 2532]);
  expect(brightness(png)).toBeGreaterThan(20);
});

test('a hidden tab stops tracing', async ({ page }) => {
  await openGl(page);
  await page.evaluate(() => Object.defineProperty(document, 'hidden', { configurable: true, get: () => true }));
  await page.waitForTimeout(500);
  const stopped = await samples(page);
  await page.waitForTimeout(2000);
  expect(await samples(page)).toBe(stopped);
});

test('a lost WebGL context comes back with the same view; a second one asks for a reload', async ({ page }) => {
  await page.addInitScript(() => {
    const state = window as unknown as { gl: WebGL2RenderingContext };
    const real = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = function (this: HTMLCanvasElement, type: string, ...rest: unknown[]) {
      const context = (real as (...all: unknown[]) => unknown).call(this, type, ...rest);
      if (type === 'webgl2') state.gl = context as WebGL2RenderingContext;
      return context;
    } as typeof real;
  });
  const lose = () =>
    page.evaluate(() => (window as unknown as { gl: WebGL2RenderingContext }).gl.getExtension('WEBGL_lose_context')!.loseContext());
  const errors = watchErrors(page);
  await openGl(page);
  const session = await page.context().newCDPSession(page);
  const untouched = await settled(page, 32);
  await fingers(session, [[120, 420]], [[300, 440]]);
  const before = await settled(page, 48);
  await lose();
  await page.waitForTimeout(500);
  await expect(page.locator('#message')).toBeHidden(SLOW);
  const after = await settled(page, 48);
  expect(difference(before, after)).toBeLessThan(difference(before, untouched) / 3);
  // The new canvas takes the gestures.
  await fingers(session, [[300, 420]], [[120, 440]]);
  expect(difference(after, await settled(page))).toBeGreaterThan(2);
  expect(errors).toEqual([]);
  await lose();
  await expect(page.locator('#message-text')).toContainText('perdue', SLOW);
  await expect(page.getByRole('button', { name: 'Recharger la page' })).toBeVisible();
});

test('five scene changes leave no texture behind', async ({ page }) => {
  await page.addInitScript(() => {
    const state = window as unknown as { textures: number };
    state.textures = 0;
    const gl = WebGL2RenderingContext.prototype;
    const { createTexture, deleteTexture } = gl;
    gl.createTexture = function () {
      state.textures++;
      return createTexture.call(this);
    };
    gl.deleteTexture = function (texture) {
      if (texture) state.textures--;
      deleteTexture.call(this, texture);
    };
  });
  await openGl(page);
  await openPanel(page);
  const textures = () => page.evaluate(() => (window as unknown as { textures: number }).textures);
  const show = async (scene: string) => {
    await page.locator('#scene').selectOption(scene);
    await expect(page.locator('#message')).toBeHidden(SLOW);
    await waitForSamples(page, 2);
    // Long enough for the preview levels and the denoiser to have built what they need.
    await page.waitForTimeout(1500);
  };
  await show('materiaux');
  await show('cornell');
  const before = await textures();
  for (const scene of ['materiaux', 'nature-morte', 'exterieur', 'materiaux', 'cornell']) await show(scene);
  // The preview may have settled on another size than the first time round.
  expect(Math.abs((await textures()) - before)).toBeLessThanOrEqual(8);
});

test('still samples start in thin bands, and no more than two submits wait for the GPU', async ({ page }) => {
  await page.addInitScript(() => {
    const state = window as unknown as { bands: number[]; waiting: number; most: number };
    Object.assign(state, { bands: [], waiting: 0, most: 0 });
    const gl = WebGL2RenderingContext.prototype;
    const { scissor, fenceSync, deleteSync } = gl;
    gl.scissor = function (x, y, width, height) {
      state.bands.push(height);
      scissor.call(this, x, y, width, height);
    };
    gl.fenceSync = function (condition, flags) {
      state.most = Math.max(state.most, ++state.waiting);
      return fenceSync.call(this, condition, flags);
    };
    gl.deleteSync = function (sync) {
      state.waiting--;
      deleteSync.call(this, sync);
    };
  });
  await openGl(page, 'materiaux');
  await waitForSamples(page, 32);
  const { bands, most } = await page.evaluate(() => {
    const { bands, most } = window as unknown as { bands: number[]; most: number };
    return { bands, most };
  });
  const [, height] = await size(page);
  expect(bands.length).toBeGreaterThan(0);
  expect(bands[0]!).toBeLessThanOrEqual(Math.ceil(height / 32));
  expect(most).toBeLessThanOrEqual(2);
  const ms = Number((await page.locator('#time').textContent())!.replace(',', '.').replace(/[^\d.]/g, ''));
  console.log(`still: ${ms} ms per submit, bands of ${Math.max(...bands)} rows at most of ${height}`);
  expect(ms).toBeLessThan(40);
  // Fences are read once per frame: no submit can be seen to take less than a good part of one.
  const times = await page.evaluate(async () => {
    const seen: number[] = [];
    for (let i = 0; i < 60; i++) {
      await new Promise(requestAnimationFrame);
      seen.push(Number(document.getElementById('time')!.textContent!.replace(',', '.').replace(/[^\d.]/g, '')));
    }
    return seen;
  });
  expect(Math.min(...times)).toBeGreaterThan(3);
});

test.describe('a small picture', () => {
  // Small enough for a fast GPU to hold several whole samples in one submit.
  test.use({ viewport: { width: 200, height: 200 }, deviceScaleFactor: 1 });

  test('takes several samples per draw, and counts each of them once', async ({ page }) => {
    await page.addInitScript(() => {
      const state = window as unknown as { most: number; end: number; holes: number };
      Object.assign(state, { most: 0, end: 0, holes: 0 });
      const gl = WebGL2RenderingContext.prototype;
      const { getUniformLocation, uniform1uiv } = gl;
      const names = new WeakMap<WebGLUniformLocation, string>();
      gl.getUniformLocation = function (program, name) {
        const location = getUniformLocation.call(this, program, name);
        if (location) names.set(location, name);
        return location;
      };
      let first = 0;
      gl.uniform1uiv = function (this: WebGL2RenderingContext, location: WebGLUniformLocation | null, value: Uint32List) {
        const name = location && names.get(location);
        const number = (value as number[])[0]!;
        if (name === 'frame_sample') first = number;
        if (name === 'frame_samples') {
          // Each image starts where the last one ended.
          if (first !== state.end && first + number !== state.end) state.holes++;
          state.most = Math.max(state.most, number);
          state.end = first + number;
        }
        uniform1uiv.call(this, location, value as number[]);
      };
    });
    await openGl(page, 'cornell');
    await page.waitForTimeout(1500);
    await waitForSamples(page, 512);
    const seen = await page.evaluate(() => {
      const { most, end, holes } = window as unknown as { most: number; end: number; holes: number };
      return { most, end, holes, shown: Number(document.getElementById('samples')!.textContent) };
    });
    console.log(`small picture: up to ${seen.most} samples per draw, ${seen.shown} shown, ${seen.end} traced`);
    expect(seen.most).toBeGreaterThan(1);
    // Nothing but the preview and the first still image restarts the sequence.
    expect(seen.holes).toBeLessThanOrEqual(1);
    // At most the images not yet shown are ahead.
    expect(seen.end).toBeGreaterThanOrEqual(seen.shown);
    expect(seen.end - seen.shown).toBeLessThanOrEqual(16);
  });
});

test('a device refused by requestDevice gives way to WebGL2', async ({ page }) => {
  await page.addInitScript(() => {
    GPUAdapter.prototype.requestDevice = () => Promise.reject(new TypeError('limit not supported'));
  });
  const errors = watchErrors(page);
  await open(page);
  await expect(page.locator('#engine')).toHaveText('WebGL2');
  expect(errors).toEqual([]);
});

for (const engine of ['WebGPU', 'WebGL2']) {
  test(`${engine} traces at most 700 000 pixels on a phone, shown at the density of the screen`, async ({ page }) => {
    const loaded: string[] = [];
    page.on('request', (request) => loaded.push(new URL(request.url()).pathname));
    if (engine === 'WebGL2') await noWebGpu(page);
    await open(page);
    await waitForSamples(page, 2);
    const [width, height] = await size(page);
    expect(width * height).toBeLessThanOrEqual(700_000);
    expect(width * height).toBeGreaterThan(650_000);
    expect(await page.locator('#view').evaluate((node: HTMLCanvasElement) => [node.width, node.height])).toEqual([1170, 2532]);
    // Each engine is downloaded only when it is the one that runs.
    const unwanted = engine === 'WebGPU' ? /\/src\/gl\// : /\/src\/(ui\/viewer\.ts|render\/path-tracer|post\/)/;
    expect(loaded.filter((path) => unwanted.test(path))).toEqual([]);
  });
}

test('?moteur=webgl forces WebGL2', async ({ page }) => {
  await open(page, 'cornell', '&moteur=webgl');
  await expect(page.locator('#engine')).toHaveText('WebGL2');
});
