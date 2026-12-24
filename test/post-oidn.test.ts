import { readFileSync } from 'node:fs';
import { afterAll, beforeAll, describe, expect, test, vi } from 'vitest';
import { Oidn } from '../src/post/oidn';
import type { Vec3 } from '../src/types';
import { gpuDevice } from './gpu';
import { read, seeded, texture } from './post-gpu';

const weights = readFileSync(new URL('../public/assets/oidn/rt_hdr_calb_cnrm_large.tza', import.meta.url));
const requests: string[] = [];
const realFetch = globalThis.fetch;

beforeAll(() => {
  vi.stubGlobal('fetch', async (url: string) => {
    requests.push(String(url));
    return new Response(new Uint8Array(weights));
  });
});
afterAll(() => vi.stubGlobal('fetch', realFetch));

/** Facets of a bumpy surface: constant albedo patches, lighting that only the normals explain. */
function scene(width: number, height: number) {
  const clean = new Float32Array(width * height * 4).fill(1);
  const noisy = new Float32Array(width * height * 4).fill(1);
  const albedo = new Float32Array(width * height * 4).fill(1);
  const normal = new Float32Array(width * height * 4);
  const random = seeded(3);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const facet = (Math.floor(x / 12) + Math.floor(y / 12)) % 3;
      const n: Vec3 = facet === 0 ? [0, 0, 1] : facet === 1 ? [-0.8, 0, 0.6] : [0, -0.8, 0.6];
      const colour: Vec3 = x < width / 2 ? [0.8, 0.3, 0.2] : [0.3, 0.5, 0.8];
      const light = 2 * Math.max(0.6 * n[0] + 0.48 * n[1] + 0.64 * n[2], 0) + 0.2;
      // Mean of four exponential samples: what a few paths per pixel look like.
      const noise = -Math.log((1 - random()) * (1 - random()) * (1 - random()) * (1 - random())) / 4;
      for (let c = 0; c < 3; c++) {
        clean[i + c] = colour[c]! * light;
        noisy[i + c] = clean[i + c]! * noise;
        albedo[i + c] = colour[c]!;
        normal[i + c] = n[c]!;
      }
    }
  }
  return { width, height, clean, noisy, albedo, normal };
}

async function inputs({ width, height, noisy, albedo, normal }: ReturnType<typeof scene>) {
  return {
    width,
    height,
    color: await texture(width, height, noisy, 'rgba32float'),
    albedo: await texture(width, height, albedo),
    normal: await texture(width, height, normal),
  };
}

const rmse = (a: Float32Array, b: Float32Array) => {
  let sum = 0;
  for (let i = 0; i < a.length; i++) if (i % 4 !== 3) sum += (a[i]! - b[i]!) ** 2;
  return Math.sqrt(sum / ((a.length / 4) * 3));
};
const energy = (image: Float32Array) => image.reduce((sum, v, i) => (i % 4 === 3 ? sum : sum + v), 0);

describe('Oidn', () => {
  let oidn: Oidn;
  beforeAll(async () => {
    oidn = new Oidn(await gpuDevice());
  });

  test('nothing is fetched before the first call, the weights once', async () => {
    expect(requests).toEqual([]);
    const small = await inputs(scene(64, 48));
    await oidn.denoise(small).result;
    await oidn.denoise(small).result;
    expect(requests).toEqual(['/assets/oidn/rt_hdr_calb_cnrm_large.tza']);
  });

  test.each([
    [128, 96],
    // Neither a multiple of 16. Both leave the last facets nearly whole: a sliver a few pixels wide is
    // hard to denoise at any size.
    [107, 71],
  ])('at %i x %i divides the error by five and keeps the energy', async (width, height) => {
    const image = scene(width, height);
    const output = (await oidn.denoise(await inputs(image)).result)!;
    expect([output.width, output.height]).toEqual([width, height]);
    const out = await read(output);
    console.log(`rmse ${rmse(image.noisy, image.clean).toFixed(3)} -> ${rmse(out, image.clean).toFixed(3)}, energy ${(energy(out) / energy(image.noisy)).toFixed(3)}`);
    expect(rmse(out, image.clean)).toBeLessThan(rmse(image.noisy, image.clean) / 5);
    expect(Math.abs(energy(out) / energy(image.noisy) - 1)).toBeLessThan(0.02);
  });

  test('normals are remapped to [0, 1], which fits the model better than raw ones', async () => {
    const image = scene(128, 96);
    const error = async (normal: Float32Array<ArrayBuffer>) =>
      rmse(await read((await oidn.denoise(await inputs({ ...image, normal })).result)!), image.clean);
    // Oidn encodes n * 0.5 + 0.5, so passing 2n - 1 hands the raw normal to the network.
    const raw = image.normal.map((v, i) => (i % 4 === 3 ? v : 2 * v - 1));
    const [encoded, unencoded] = [await error(image.normal), await error(raw)];
    console.log(`normals encoded ${encoded.toFixed(4)}, raw ${unencoded.toFixed(4)}`);
    expect(encoded).toBeLessThan(unencoded);
  });

  test('the inputs are read at call time, so the caller may overwrite them right away', async () => {
    const device = await gpuDevice();
    const image = scene(128, 96);
    const given = await inputs(image);
    const running = oidn.denoise(given);
    const black = new Float32Array(128 * 96 * 4);
    device.queue.writeTexture({ texture: given.color }, black, { bytesPerRow: 128 * 16 }, [128, 96]);
    for (const guide of [given.albedo, given.normal]) {
      device.queue.writeTexture({ texture: guide }, new Uint16Array(128 * 96 * 4), { bytesPerRow: 128 * 8 }, [128, 96]);
    }
    const out = await read((await running.result)!);
    expect(rmse(out, image.clean)).toBeLessThan(rmse(image.noisy, image.clean) / 5);
  });

  test('tiles share 32 pixels of context, not the 112 of the default: a third less to compute for the same picture', async () => {
    await oidn.denoise(await inputs(scene(64, 48))).result;
    const network = await oidn['network'];
    expect(network!.getRuntimeInfo().lastExecution!.tileOverlap).toBe(32);
  });

  test('a picture of several tiles has no seam: along their borders it is the whole image pass', async () => {
    const [width, height] = [640, 640];
    const given = await inputs(scene(width, height));
    await oidn.denoise(given).result;
    const network = (await oidn['network'])!;
    const tiled = await read((await oidn.denoise(given).result)!);
    const { tileColumns, tileRows } = network.getRuntimeInfo().lastExecution!;
    expect(tileColumns).toBeGreaterThan(1);
    const [prepare, execute] = [network.prepareForImage.bind(network), network.tileExecute.bind(network)];
    network.prepareForImage = (w, h, options) => prepare(w, h, { ...options, wholeImage: true });
    network.tileExecute = (options) => execute({ ...options, wholeImage: true });
    const whole = await read((await oidn.denoise(given).result)!);
    Object.assign(network, { prepareForImage: prepare, tileExecute: execute });
    expect(network.getRuntimeInfo().lastExecution!.tileCount).toBe(1);
    const near = (at: number, size: number, tiles: number) =>
      Array.from({ length: tiles - 1 }, (_, i) => Math.round(((i + 1) * size) / tiles)).some((border) => Math.abs(at + 0.5 - border) < 4);
    const sum = [0, 0];
    const count = [0, 0];
    for (let i = 0; i < whole.length; i++) {
      if (i % 4 === 3) continue;
      const pixel = i >> 2;
      const at = near(pixel % width, width, tileColumns!) || near(Math.floor(pixel / width), height, tileRows!) ? 0 : 1;
      sum[at]! += (tiled[i]! - whole[i]!) ** 2;
      count[at]!++;
    }
    const [seam, elsewhere] = sum.map((value, i) => Math.sqrt(value / count[i]!));
    console.log(`${tileColumns} x ${tileRows} tiles: off the whole image pass by ${seam!.toFixed(4)} on the borders, ${elsewhere!.toFixed(4)} elsewhere`);
    // A visible seam: tiles without overlap are far above this, the context they share far below.
    expect(seam! - elsewhere!).toBeLessThan(0.005);
  });

  test('abort resolves to null and the next call is not disturbed', async () => {
    const device = await gpuDevice();
    const image = scene(128, 96);
    const given = await inputs(image);
    device.pushErrorScope('validation');
    const first = oidn.denoise(given);
    first.abort();
    expect(await first.result).toBeNull();
    const started = oidn.denoise(given);
    await new Promise((resolve) => setTimeout(resolve, 5));
    started.abort();
    expect(await started.result).toBeNull();
    const out = await read((await oidn.denoise(given).result)!);
    expect(rmse(out, image.clean)).toBeLessThan(rmse(image.noisy, image.clean) / 5);
    expect(await device.popErrorScope()).toBeNull();
  });
});
