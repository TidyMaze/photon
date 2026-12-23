import { Document, WebIO } from '@gltf-transform/core';
import { expect, test, type Page } from '@playwright/test';
import { PNG } from 'pngjs';

// The first load compiles the shaders, and the GPU is shared with whatever else runs.
test.describe.configure({ timeout: 240_000 });
const SLOW = { timeout: 150_000 };

const DEMOS = ['nature-morte', 'materiaux', 'cornell', 'exterieur'];

function watchErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
  page.on('pageerror', (error) => errors.push(error.message));
  return errors;
}

const samples = async (page: Page) => Number(await page.locator('#samples').textContent());
const waitForSamples = (page: Page, atLeast: number) =>
  expect.poll(() => samples(page), SLOW).toBeGreaterThanOrEqual(atLeast);

async function open(page: Page, scene = 'cornell'): Promise<void> {
  await page.goto(`/?scene=${scene}`);
  await expect(page.locator('#message')).toBeHidden(SLOW);
  await waitForSamples(page, 1);
}

/** The picture without the panel, once it has `atLeast` samples. */
async function picture(page: Page, atLeast = 48): Promise<PNG> {
  await waitForSamples(page, atLeast);
  await page.locator('#panel, #toggle').evaluateAll((all) => all.forEach((one) => (one.style.opacity = '0')));
  const shot = PNG.sync.read(await page.screenshot());
  await page.locator('#panel, #toggle').evaluateAll((all) => all.forEach((one) => (one.style.opacity = '')));
  return shot;
}

/** Mean absolute difference of the colour channels, in 8-bit steps. */
function difference(a: PNG, b: PNG): number {
  expect([b.width, b.height]).toEqual([a.width, a.height]);
  let sum = 0;
  for (let i = 0; i < a.data.length; i++) if (i % 4 !== 3) sum += Math.abs(a.data[i]! - b.data[i]!);
  return sum / (a.width * a.height * 3);
}

const brightness = (shot: PNG) => shot.data.reduce((sum, value, i) => (i % 4 === 3 ? sum : sum + value), 0) / (shot.width * shot.height * 3);

async function slide(page: Page, id: string, value: number): Promise<void> {
  await page.locator(`#${id}`).fill(String(value));
}

async function drop(page: Page, name: string, bytes: Uint8Array): Promise<void> {
  const transfer = await page.evaluateHandle(
    ([fileName, content]) => {
      const data = new DataTransfer();
      data.items.add(new File([Uint8Array.from(atob(content), (c) => c.charCodeAt(0))], fileName));
      return data;
    },
    [name, Buffer.from(bytes).toString('base64')] as const,
  );
  await page.dispatchEvent('body', 'drop', { dataTransfer: transfer });
}

/** A red tetrahedron: 4 triangles. */
async function tetrahedron(): Promise<Uint8Array> {
  const document = new Document();
  const buffer = document.createBuffer();
  const attribute = (type: 'VEC3' | 'SCALAR', array: Float32Array<ArrayBuffer> | Uint16Array<ArrayBuffer>) =>
    document.createAccessor().setType(type).setArray(array).setBuffer(buffer);
  const primitive = document
    .createPrimitive()
    .setAttribute('POSITION', attribute('VEC3', new Float32Array([1, 1, 1, -1, -1, 1, -1, 1, -1, 1, -1, -1])))
    .setIndices(attribute('SCALAR', new Uint16Array([0, 1, 3, 0, 2, 1, 0, 3, 2, 1, 2, 3])))
    .setMaterial(document.createMaterial().setBaseColorFactor([0.8, 0.05, 0.05, 1]).setMetallicFactor(0));
  const node = document.createNode().setMesh(document.createMesh().addPrimitive(primitive));
  document.createScene().addChild(node);
  return new WebIO().writeBinary(document);
}

/** A uniform blue sky, with flat scanlines. */
function blueSky(): Uint8Array {
  const [width, height] = [16, 8];
  const header = Buffer.from(`#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`);
  return Buffer.concat([header, Buffer.from(Array.from({ length: width * height }, () => [20, 40, 220, 129]).flat())]);
}

for (const id of DEMOS) {
  test(`${id} opens without error and accumulates`, async ({ page }) => {
    const errors = watchErrors(page);
    await open(page, id);
    await expect(page.locator('#scene')).toHaveValue(id);
    const first = await samples(page);
    await waitForSamples(page, first + 4);
    expect(errors).toEqual([]);
  });
}

test('the message stays until the first picture, at start and on a scene change', async ({ page }) => {
  await page.addInitScript(() => {
    const state = window as unknown as { blind: number; said: string[]; old: string };
    state.blind = 0;
    state.said = [];
    state.old = '';
    document.addEventListener('DOMContentLoaded', () => {
      const [message, text, samples, triangles] = ['message', 'message-text', 'samples', 'triangles'].map((id) => document.getElementById(id)!);
      // Blind: nothing says why there is no picture of the scene asked for.
      const check = () => {
        state.said.push(message!.hidden ? '' : text!.textContent!);
        if (message!.hidden && (samples!.textContent === '0' || triangles!.textContent === state.old)) state.blind++;
      };
      check();
      new MutationObserver(check).observe(message!, { attributes: true, childList: true, subtree: true });
    });
  });
  const seen = () => page.evaluate(() => {
    const { blind, said } = window as unknown as { blind: number; said: string[] };
    return { blind, said };
  });
  await open(page, 'cornell');
  expect((await seen()).blind).toBe(0);
  expect((await seen()).said).toContain('Préparation du rendu…');
  await page.evaluate(() => {
    const state = window as unknown as { said: string[]; old: string };
    state.said = [];
    state.old = document.getElementById('triangles')!.textContent!;
  });
  await page.locator('#scene').selectOption('materiaux');
  await expect.poll(async () => (await seen()).said.at(-1), SLOW).toBe('');
  expect((await seen()).blind).toBe(0);
  expect((await seen()).said).toContain('Préparation du rendu…');
});

test('the default scene, from the denoised frame to the OIDN result, keeps its brightness', async ({ page }) => {
  const errors = watchErrors(page);
  await page.goto('/');
  await expect(page.locator('#picture')).toHaveText(/aperçu|affinage/, SLOW);
  await expect(page.locator('#scene')).toHaveValue('nature-morte');
  const early = brightness(await picture(page, 4));
  await expect(page.locator('#picture')).toHaveText(/débruitée|terminée/, SLOW);
  await waitForSamples(page, 256);
  const late = brightness(await picture(page, 256));
  await page.screenshot({ path: 'test-results/nature-morte.png' });
  expect(Math.abs(late - early) / late).toBeLessThan(0.08);
  expect(errors).toEqual([]);
});

test.describe('at the full traced size', () => {
  test.use({ viewport: { width: 1211, height: 908 }, deviceScaleFactor: 2 });
  test('still frames stay short once the OIDN result is displayed', async ({ page }) => {
    await page.addInitScript(() => {
      // Wall time of each submit that draws, with the sample count it was made at.
      const frames: [number, number][] = [];
      const state = window as unknown as { frames: [number, number][]; draws: boolean };
      state.frames = frames;
      const current = GPUCanvasContext.prototype.getCurrentTexture;
      GPUCanvasContext.prototype.getCurrentTexture = function () {
        state.draws = true;
        return current.call(this);
      };
      let last = 0;
      const submit = GPUQueue.prototype.submit;
      GPUQueue.prototype.submit = function (commands) {
        const sent = performance.now();
        const draws = state.draws;
        state.draws = false;
        submit.call(this, commands);
        void this.onSubmittedWorkDone().then(() => {
          const now = performance.now();
          const samples = Number(document.getElementById('samples')!.textContent);
          if (draws) frames.push([samples, now - Math.max(sent, last)]);
          last = now;
        });
      };
    });
    await open(page, 'nature-morte');
    await waitForSamples(page, 320);
    const frames = await page.evaluate(() => (window as unknown as { frames: [number, number][] }).frames);
    const sorted = (from: number, to: number) =>
      frames.filter(([samples]) => samples > from && samples <= to).map(([, ms]) => ms).sort((a, b) => a - b);
    // Before the first OIDN result at 64 samples, and well after it.
    const before = sorted(0, 64);
    const after = sorted(96, 320);
    expect(after.at(-1)!).toBeLessThan(8 * before[before.length >> 1]!);
  });
});

test('a drag, the arrows and the wheel move the camera and restart the accumulation', async ({ page }) => {
  await open(page);
  let before = await picture(page);
  const moves = [
    async () => {
      await page.mouse.move(400, 360);
      await page.mouse.down();
      await page.mouse.move(520, 390, { steps: 5 });
      await page.mouse.up();
    },
    async () => {
      await page.mouse.move(400, 360);
      await page.mouse.down({ button: 'right' });
      await page.mouse.move(500, 360, { steps: 5 });
      await page.mouse.up({ button: 'right' });
    },
    async () => {
      await page.locator('#view').focus();
      for (let i = 0; i < 3; i++) await page.keyboard.press('ArrowLeft');
    },
    async () => {
      await page.mouse.move(400, 360);
      await page.mouse.wheel(0, -300);
    },
  ];
  for (const move of moves) {
    const reached = await samples(page);
    // Records the lowest count shown, which can last a single frame.
    await page.evaluate(() => {
      const node = document.getElementById('samples')!;
      node.dataset.lowest = node.textContent!;
      new MutationObserver(() => {
        node.dataset.lowest = String(Math.min(Number(node.dataset.lowest), Number(node.textContent)));
      }).observe(node, { childList: true });
    });
    await move();
    await expect.poll(async () => Number(await page.locator('#samples').getAttribute('data-lowest')), SLOW).toBeLessThan(reached);
    const after = await picture(page);
    expect(difference(before, after)).toBeGreaterThan(2);
    before = after;
  }
});

test('each lens and exposure control changes the picture', async ({ page }) => {
  await open(page, 'nature-morte');
  let before = await picture(page);
  for (const [id, value] of [['exposure', 1.5], ['aperture', 0], ['aperture', 8], ['focus', 0.3]] as const) {
    await slide(page, id, value);
    // The change is taken into account at the next frame.
    await page.waitForTimeout(500);
    const after = await picture(page);
    expect(difference(before, after), `${id} = ${value}`).toBeGreaterThan(1);
    before = after;
  }
  await expect(page.locator('#aperture-value')).toHaveText('f/1,4');
  await expect(page.locator('#focus-value')).toHaveText('2,00 m');
});

test('the sun moves in the outdoor scene, and only there', async ({ page }) => {
  const errors = watchErrors(page);
  await open(page, 'cornell');
  await expect(page.locator('#sun')).toBeHidden();
  await open(page, 'exterieur');
  await expect(page.locator('#sun')).toBeVisible();
  let before = await picture(page, 24);
  for (const [id, value] of [['sun-height', 60], ['sun-direction', 40]] as const) {
    await slide(page, id, value);
    await page.waitForTimeout(3000);
    const after = await picture(page, 24);
    expect(difference(before, after), id).toBeGreaterThan(3);
    before = after;
  }
  expect(errors).toEqual([]);
});

test('turning the denoiser off shows the raw mean', async ({ page }) => {
  await open(page);
  await page.locator('#denoise').uncheck();
  await waitForSamples(page, 16);
  await expect(page.locator('#picture')).toHaveText('affinage');
});

test('a double click focuses on the point clicked', async ({ page }) => {
  await open(page, 'nature-morte');
  await waitForSamples(page, 16);
  const focusDistance = async () => parseFloat((await page.locator('#focus-value').textContent())!.replace(',', '.'));
  // The backdrop is the environment map: nothing to focus on.
  await page.mouse.dblclick(120, 120);
  await page.waitForTimeout(500);
  expect(await focusDistance()).toBe(0.6);
  // The far side of the table.
  await page.mouse.dblclick(60, 330);
  await expect.poll(focusDistance, SLOW).toBeGreaterThan(0.75);
});

test('changing the scene five times frees what the previous ones held', async ({ page }) => {
  await page.addInitScript(() => {
    const live = new Set<object>();
    (window as unknown as { live: Set<object> }).live = live;
    for (const [create, kind] of [['createBuffer', GPUBuffer], ['createTexture', GPUTexture]] as const) {
      const made = GPUDevice.prototype[create] as (this: GPUDevice, d: never) => GPUBuffer | GPUTexture;
      Object.assign(GPUDevice.prototype, {
        [create](this: GPUDevice, descriptor: never) {
          const resource = made.call(this, descriptor);
          live.add(resource);
          return resource;
        },
      });
      const destroy = kind.prototype.destroy;
      kind.prototype.destroy = function (this: GPUBuffer & GPUTexture) {
        live.delete(this);
        destroy.call(this);
      };
    }
  });
  const count = () => page.evaluate(() => (window as unknown as { live: Set<object> }).live.size);
  const choose = async (id: string) => {
    await page.locator('#scene').selectOption(id);
    await expect(page.locator('#message')).toBeHidden(SLOW);
    await waitForSamples(page, 8);
  };
  const errors = watchErrors(page);
  await open(page, 'cornell');
  await choose('materiaux');
  await choose('cornell');
  const first = await count();
  for (const id of ['materiaux', 'cornell', 'materiaux', 'cornell', 'materiaux', 'cornell']) await choose(id);
  // Slack for the render scales built on demand: at most four tracers of five resources.
  expect(await count()).toBeLessThanOrEqual(first + 20);
  expect(errors).toEqual([]);
});

test('a dropped .glb is framed and a dropped .hdr lights it', async ({ page }) => {
  const errors = watchErrors(page);
  await open(page);
  await drop(page, 'tetra.glb', await tetrahedron());
  await expect(page.locator('#triangles')).toHaveText('4', SLOW);
  await expect(page.locator('#scene')).toHaveValue('');
  const grey = await picture(page);
  const at = (shot: PNG, x: number, y: number) => [...shot.data.subarray((y * shot.width + x) * 4, (y * shot.width + x) * 4 + 3)];
  const centre = at(grey, 640, 360);
  expect(centre[0]!).toBeGreaterThan(2 * centre[1]!);
  const corner = at(grey, 20, 20);
  expect(Math.abs(corner[0]! - corner[2]!)).toBeLessThan(8);

  await drop(page, 'bleu.hdr', blueSky());
  await page.waitForTimeout(1000);
  await expect.poll(async () => {
    const [red, , blue] = at(await picture(page), 20, 20);
    return blue! - red!;
  }, SLOW).toBeGreaterThan(40);
  expect(errors).toEqual([]);
});

test('a broken file shows a message and leaves the picture', async ({ page }) => {
  await open(page);
  for (const [name, bytes] of [
    ['casse.glb', new Uint8Array([1, 2, 3, 4])],
    ['casse.hdr', new Uint8Array([1, 2, 3, 4])],
    ['notes.txt', new Uint8Array([1])],
  ] as const) {
    await drop(page, name, bytes);
    await expect(page.locator('#message-text')).toContainText(name, SLOW);
    await expect(page.locator('#message-text')).not.toContainText('Chargement', SLOW);
    await page.locator('#message-action').click();
    await expect(page.locator('#message')).toBeHidden();
  }
  await expect(page.locator('#triangles')).not.toHaveText('');
});

test('the panel works with the keyboard alone', async ({ page }) => {
  await open(page);
  const focused = () => page.evaluate(() => document.activeElement?.id);
  const tabTo = async (id: string) => {
    for (let i = 0; i < 20 && (await focused()) !== id; i++) await page.keyboard.press('Tab');
    expect(await focused()).toBe(id);
  };
  await tabTo('toggle');
  await page.keyboard.press('Enter');
  await expect(page.locator('#panel')).toBeHidden();
  await page.keyboard.press('h');
  await expect(page.locator('#panel')).toBeVisible();
  await tabTo('exposure');
  const outline = await page.locator('#exposure').evaluate((node) => getComputedStyle(node).outlineStyle);
  expect(outline).toBe('solid');
  await page.keyboard.press('ArrowRight');
  await expect(page.locator('#exposure-value')).toHaveText('1,1');
  await tabTo('denoise');
  await page.keyboard.press('Space');
  await expect(page.locator('#denoise')).not.toBeChecked();
  await tabTo('save');
  for (const name of ['Scène', 'Exposition (IL)', 'Ouverture', 'Mise au point', 'Débruitage']) {
    // The canvas label also says "scène".
    await expect(page.getByLabel(name, { exact: name === 'Scène' })).toHaveCount(1);
  }
});

test('the picture is saved as a PNG that is not empty', async ({ page }) => {
  await open(page);
  await waitForSamples(page, 16);
  const [download] = await Promise.all([page.waitForEvent('download', SLOW), page.locator('#save').click()]);
  expect(download.suggestedFilename()).toBe('photon-cornell.png');
  const path = await download.path();
  const saved = PNG.sync.read((await import('node:fs')).readFileSync(path));
  expect([saved.width, saved.height]).toEqual([1280, 720]);
  expect(brightness(saved)).toBeGreaterThan(20);
});

test('a small window reaches 4096 samples, stops there, and ends on OIDN', async ({ page }) => {
  await page.setViewportSize({ width: 160, height: 120 });
  await page.goto('/?scene=cornell');
  await expect(page.locator('#picture')).toHaveText('terminée', { timeout: 220_000 });
  expect(await samples(page)).toBe(4096);
});

test.describe('on a large high density screen', () => {
  test.use({ viewport: { width: 1600, height: 1000 }, deviceScaleFactor: 2 });
  test('the traced pixels are capped', async ({ page }) => {
    await open(page);
    const [width, height] = (await page.locator('#resolution').textContent())!.split('×').map((part) => Number(part.replace(/\D/g, '')));
    expect(width! * height!).toBeLessThanOrEqual(2_100_000);
    expect(width! / height!).toBeCloseTo(1.6, 1);
    expect(await page.locator('#view').evaluate((node: HTMLCanvasElement) => node.width)).toBe(3200);
  });
});

test('a hidden tab stops tracing', async ({ page }) => {
  await open(page);
  await page.evaluate(() => Object.defineProperty(document, 'hidden', { configurable: true, get: () => true }));
  await page.waitForTimeout(500);
  const stopped = await samples(page);
  await page.waitForTimeout(2000);
  expect(await samples(page)).toBe(stopped);
});

/** Keeps the last device the page asked for, to lose it at will. */
async function catchDevice(page: Page): Promise<() => Promise<void>> {
  await page.addInitScript(() => {
    const state = window as unknown as { device: GPUDevice; devices: number };
    state.devices = 0;
    const request = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = async function (...args) {
      state.device = await request.apply(this, args);
      state.devices++;
      return state.device;
    };
  });
  return () => page.evaluate(() => (window as unknown as { device: GPUDevice }).device.destroy());
}

const devices = (page: Page) => page.evaluate(() => (window as unknown as { devices: number }).devices);

/** Waits for the picture drawn by the device that replaces a lost one. */
async function recovered(page: Page, count: number): Promise<void> {
  await expect.poll(() => devices(page), SLOW).toBe(count);
  await expect(page.locator('#message')).toBeHidden(SLOW);
}

const panelState = (page: Page) =>
  page.evaluate(() =>
    ['scene', 'exposure', 'aperture', 'focus', 'sun-height', 'sun-direction', 'denoise']
      .map((id) => {
        const control = document.getElementById(id) as HTMLInputElement;
        return `${id}=${control.type === 'checkbox' ? control.checked : control.value}`;
      })
      .join(' '),
  );

test('a lost device comes back with the same view and settings', async ({ page }) => {
  const lose = await catchDevice(page);
  const errors = watchErrors(page);
  await open(page, 'exterieur');
  const untouched = await picture(page, 32);
  for (const [id, value] of [['exposure', 0.5], ['aperture', 8], ['focus', 0.3], ['sun-height', 40], ['sun-direction', 20]] as const) {
    await slide(page, id, value);
  }
  await page.locator('#denoise').uncheck();
  await page.locator('#view').focus();
  for (let i = 0; i < 4; i++) await page.keyboard.press('ArrowLeft');
  // The sky is rebuilt and the camera eases to its place.
  await page.waitForTimeout(3000);
  const before = await picture(page, 96);
  const state = await panelState(page);
  await page.evaluate(() => ((window as unknown as { stayed: boolean }).stayed = true));

  await lose();
  await recovered(page, 2);
  const after = await picture(page, 96);
  expect(await panelState(page)).toBe(state);
  expect(await page.evaluate(() => (window as unknown as { stayed?: boolean }).stayed)).toBe(true);
  expect(brightness(after)).toBeGreaterThan(20);
  expect(difference(before, after)).toBeLessThan(difference(before, untouched) / 3);
  // Without the denoiser the picture never becomes the OIDN one.
  await expect(page.locator('#picture')).toHaveText('affinage');
  // The controls drive the new viewer.
  await page.locator('#view').focus();
  await page.keyboard.press('ArrowRight');
  await page.waitForTimeout(1500);
  expect(difference(after, await picture(page, 32))).toBeGreaterThan(2);
  expect(errors).toEqual([]);
});

test('a second loss right after offers to reload', async ({ page }) => {
  const lose = await catchDevice(page);
  await open(page);
  await lose();
  await recovered(page, 2);
  await lose();
  await expect(page.locator('#message-text')).toContainText('perdue', SLOW);
  await expect(page.getByRole('button', { name: 'Recharger la page' })).toBeVisible();
  expect(await devices(page)).toBe(2);
});

test('a loss while a scene is loading ends on that scene', async ({ page }) => {
  const lose = await catchDevice(page);
  const errors = watchErrors(page);
  await page.route('**/studio_small_08.hdr', async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 2000));
    await route.continue();
  });
  await open(page);
  await page.locator('#scene').selectOption('materiaux');
  await expect(page.locator('#message')).toBeVisible();
  await lose();
  await recovered(page, 2);
  await expect(page.locator('#scene')).toHaveValue('materiaux');
  await expect.poll(async () => (await page.locator('#triangles').textContent())!.replace(/\D/g, ''), SLOW).toBe('81218');
  expect(brightness(await picture(page, 8))).toBeGreaterThan(20);
  // The load that was overtaken says nothing afterwards.
  await page.waitForTimeout(3000);
  await expect(page.locator('#message')).toBeHidden();
  expect(errors).toEqual([]);
});

test('a dropped sky survives a loss', async ({ page }) => {
  const lose = await catchDevice(page);
  await open(page);
  const corner = async () => {
    const shot = await picture(page, 16);
    const at = (20 * shot.width + 20) * 4;
    return shot.data[at + 2]! - shot.data[at]!;
  };
  await drop(page, 'bleu.hdr', blueSky());
  await expect.poll(corner, SLOW).toBeGreaterThan(40);
  await lose();
  await recovered(page, 2);
  expect(await corner()).toBeGreaterThan(40);
});

test('without WebGPU the page says which browser to use', async ({ page }) => {
  await page.addInitScript(() => Object.defineProperty(Navigator.prototype, 'gpu', { get: () => undefined }));
  await page.goto('/');
  await expect(page.locator('#message-text')).toContainText('Google Chrome');
  await expect(page.locator('#panel')).toBeHidden();
});

test('on a phone the panel leaves most of the picture, with readable text and large enough targets', async ({ page }) => {
  await page.setViewportSize({ width: 375, height: 812 });
  await open(page);
  const panel = (await page.locator('#panel').boundingBox())!;
  expect(panel.height / 812).toBeLessThanOrEqual(0.45);
  expect(await page.locator('#panel').evaluate((node) => parseFloat(getComputedStyle(node).fontSize))).toBeGreaterThanOrEqual(16);
  for (const id of ['exposure', 'denoise', 'scene', 'save']) {
    expect((await page.locator(`#${id}`).boundingBox())!.height, id).toBeGreaterThanOrEqual(24);
  }
});

test('in a short window the arrows scroll the panel from its last control, and sliders say their value', async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 400 });
  await open(page);
  await expect(page.locator('#aperture')).toHaveAttribute('aria-valuetext', 'fermée');
  await expect(page.locator('#focus')).toHaveAttribute('aria-valuetext', /^\d,\d\d m$/);
  await page.locator('#save').focus();
  const top = () => page.locator('#panel').evaluate((node) => node.scrollTop);
  const before = await top();
  await page.keyboard.press('ArrowDown');
  await expect.poll(top).toBeGreaterThan(before);
});
