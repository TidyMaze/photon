// Time to the same picture quality, the published mean of pixels (A) against the shared one (B), in headless Chrome.
// Both trace the same samples, so the time ratio is (samples B needs / samples A needs) x (cost of a sample B / A):
// the first is deterministic, the second is the median of frames of the two sides taken in turn.
//   bun scripts/bench-converge.ts --base <checkout for A> [--scenes cornell,exterieur] [--ranges 2]
//                                 [--reference ../reference] [--b <checkout for B>, this one if none] [--first 2]
//                                 [--oidn]: the error of the OIDN result instead, for B mixed with the shared mean: what the
//                                 viewer shows by default. The time of the denoiser itself is not counted.
import { existsSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { loadavg, tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { chromium } from '@playwright/test';
import { createServer } from 'vite';

const { values } = parseArgs({
  options: {
    base: { type: 'string' },
    scenes: { type: 'string', default: 'cornell,materiaux,nature-morte,exterieur' },
    ranges: { type: 'string', default: '2' },
    first: { type: 'string', default: '0' },
    b: { type: 'string' },
    oidn: { type: 'boolean', default: false },
    reference: { type: 'string', default: '../reference' },
  },
});
if (!values.base) throw new Error('--base <checkout of the published version> is needed');

const root = resolve(import.meta.dirname, '..');
const references = resolve(root, values.reference);
mkdirSync(references, { recursive: true });
const cacheDir = mkdtempSync(join(tmpdir(), 'photon-converge-'));
const server = await createServer({
  root,
  configFile: false,
  cacheDir,
  logLevel: 'error',
  build: { target: 'esnext' },
  worker: { format: 'es' },
  server: { port: 20_000 + Math.floor(Math.random() * 40_000), hmr: false, watch: null, fs: { strict: false } },
});
await server.listen();
const browser = await chromium.launch({ channel: 'chrome', args: ['--enable-webgpu-developer-features'] });
try {
  const page = await browser.newPage();
  page.on('pageerror', (error) => console.error(error.message));
  page.on('console', (message) => console.log(message.text()));
  await page.route('**/bench', (route) => route.fulfill({ contentType: 'text/html', body: '<title>bench</title>' }));
  await page.route('**/reference/*', (route) =>
    route.fulfill({ body: readFileSync(join(references, route.request().url().split('/').pop()!)) }),
  );
  await page.goto(`${server.resolvedUrls!.local[0]}bench`);
  const base = `/@fs${resolve(values.base)}`;
  for (const scene of values.scenes.split(',')) {
    const file = join(references, `${scene}.f32`);
    const result = await page.evaluate(measure, {
      scene,
      cached: existsSync(file),
      ranges: Number(values.ranges),
      first: Number(values.first),
      base,
      b: values.b ? `/@fs${resolve(values.b)}` : '',
      oidn: values.oidn,
    });
    if (result.reference) {
      writeFileSync(`${file}.tmp`, Buffer.from(result.reference, 'base64'));
      renameSync(`${file}.tmp`, file);
    }
    delete result.reference;
    console.log(JSON.stringify({ ...result, load: Math.round(loadavg()[0]!) }));
  }
} finally {
  await browser.close();
  await server.close();
  rmSync(cacheDir, { recursive: true, force: true });
}

type Request = { scene: string; cached: boolean; ranges: number; first: number; base: string; b: string; oidn: boolean };

async function measure({ scene: id, cached, ranges, first, base, b, oidn }: Request) {
  const load = (path: string) => import(path);
  const { demos } = (await load('/src/scene/demos.ts')) as typeof import('../src/scene/demos');
  const { cameraUniform } = (await load('/src/render/camera.ts')) as typeof import('../src/render/camera');
  const [width, height] = [640, 360];
  const pixels = width * height;
  const CHECKPOINTS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256];
  const LEVELS = [16, 64, 256];
  const REFERENCE_SAMPLES = 8192;
  const REFERENCE_START = 1 << 20;

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const limits = ['maxStorageBuffersPerShaderStage', 'maxStorageBufferBindingSize', 'maxBufferSize'] as const;
  const device = await adapter!.requestDevice({
    requiredFeatures: (['timestamp-query', 'subgroups', 'shader-f16'] as const).filter((f) => adapter!.features.has(f)),
    requiredLimits: Object.fromEntries(limits.map((name) => [name, adapter!.limits[name]])),
  });
  const errors: string[] = [];
  device.onuncapturederror = (event) => errors.push(event.error.message.slice(0, 600));
  const scene = await demos.find((demo) => demo.id === id)!.load();
  const camera = cameraUniform(scene.camera, width, height);
  const exposure = 2 ** scene.camera.exposure;

  const sides = [];
  for (const [index, source] of [base, b].entries()) {
    const { createSceneGpu } = (await load(`${source}/src/render/scene-gpu.ts`)) as typeof import('../src/render/scene-gpu');
    const { PathTracer } = (await load(`${source}/src/render/path-tracer.ts`)) as typeof import('../src/render/path-tracer');
    const { Accumulator } = (await load(`${source}/src/render/accumulator.ts`)) as typeof import('../src/render/accumulator');
    const { buildBvh } = (await load(`${source}/src/bvh/build.ts`)) as typeof import('../src/bvh/build');
    const gpu = await createSceneGpu(device, scene, buildBvh);
    const tracer = await PathTracer.create(device, gpu, width, height);
    const denoiser = oidn
      ? new ((await load(`${source}/src/post/oidn.ts`)) as typeof import('../src/post/oidn')).Oidn(device)
      : undefined;
    const unbias =
      oidn && index === 1
        ? new ((await load(`${source}/src/post/unbias.ts`)) as typeof import('../src/post/unbias')).Unbias(device)
        : undefined;
    sides.push({ tracer, accumulator: new Accumulator(device, width, height), shares: index === 1, denoiser, unbias });
  }
  type Side = (typeof sides)[number];

  const querySet = device.createQuerySet({ type: 'timestamp', count: 32 });
  const stamps = device.createBuffer({ size: 256, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const stampsRead = device.createBuffer({ size: 256, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  /** Runs what `encode` adds to an encoder and returns the GPU time of its passes, in milliseconds. */
  const timed = async (encode: (encoder: GPUCommandEncoder) => void) => {
    const encoder = device.createCommandEncoder();
    const begin = encoder.beginComputePass.bind(encoder);
    let used = 0;
    encoder.beginComputePass = () => {
      const writes = { querySet, beginningOfPassWriteIndex: used, endOfPassWriteIndex: used + 1 };
      used += 2;
      return begin({ timestampWrites: writes });
    };
    encode(encoder);
    encoder.resolveQuerySet(querySet, 0, used, stamps, 0);
    encoder.copyBufferToBuffer(stamps, 0, stampsRead, 0, used * 8);
    device.queue.submit([encoder.finish()]);
    await stampsRead.mapAsync(GPUMapMode.READ);
    const at = new BigUint64Array(stampsRead.getMappedRange(0, used * 8));
    let ms = 0;
    for (let i = 0; i < used; i += 2) ms += Number(at[i + 1]! - at[i]!) / 1e6;
    stampsRead.unmap();
    return ms;
  };
  /** One frame of a still image as the viewer does it: B adds each sample to the shared mean. Its GPU time. */
  const frame = async (side: Side, sample: number, samples = 1) =>
    (await timed((encoder) => side.tracer.encode(encoder, { camera, firstSample: sample, samples }))) +
    (await timed((encoder) => side.accumulator.encode(encoder, side.tracer, samples, side.shares ? sample : undefined)));

  const readBuffer = device.createBuffer({ size: pixels * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const read = async (texture: GPUTexture) => {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer: readBuffer, bytesPerRow: width * 16 }, [width, height]);
    device.queue.submit([encoder.finish()]);
    await readBuffer.mapAsync(GPUMapMode.READ);
    const rgba = new Float32Array(readBuffer.getMappedRange());
    const rgb = new Float32Array(pixels * 3);
    for (let i = 0; i < pixels; i++) rgb.set(rgba.subarray(4 * i, 4 * i + 3), 3 * i);
    readBuffer.unmap();
    return rgb;
  };

  let reference: Float32Array;
  let encoded: string | undefined;
  if (cached) {
    const data = new Float32Array(await (await fetch(`/reference/${id}.f32`)).arrayBuffer());
    reference = data.length === pixels * 4 ? data.filter((_, i) => i % 4 !== 3) : data;
    if (reference.length !== pixels * 3) throw new Error(`reference of ${id}: ${data.length} floats`);
  } else {
    const side = sides[0]!;
    for (let sample = 0; sample < REFERENCE_SAMPLES; sample += 8) {
      const encoder = device.createCommandEncoder();
      side.tracer.encode(encoder, { camera, firstSample: REFERENCE_START + sample, samples: 8 });
      side.accumulator.encode(encoder, side.tracer, 8);
      device.queue.submit([encoder.finish()]);
      if (sample % 64 === 56) await device.queue.onSubmittedWorkDone();
    }
    reference = await read(side.accumulator.radiance);
    const bytes = new Uint8Array(reference.buffer);
    let binary = '';
    for (let i = 0; i < bytes.length; i += 1 << 15) binary += String.fromCharCode(...bytes.subarray(i, i + (1 << 15)));
    encoded = btoa(binary);
  }

  const tone = (x: number) => (Math.max(x * exposure, 0) / (1 + Math.max(x * exposure, 0))) ** (1 / 2.2);
  const toned = reference.map(tone);
  // Gaussian of 1 pixel, as the eye blurs: what is left of noise that neighbours share.
  const kernel = Array.from({ length: 7 }, (_, i) => Math.exp(-((i - 3) ** 2) / 2));
  const total = kernel.reduce((sum, k) => sum + k);
  const blur = (source: Float32Array, step: number, along: number) => {
    const out = new Float32Array(source.length);
    for (let i = 0; i < source.length; i++) {
      const at = Math.floor(i / step) % along;
      let value = 0;
      for (let k = -3; k <= 3; k++) value += kernel[k + 3]! * source[i + (Math.min(along - 1, Math.max(0, at + k)) - at) * step]!;
      out[i] = value / total;
    }
    return out;
  };
  const columns = Math.ceil(width / 8);
  /** Mean squared error of the picture, per pixel, once blurred, and of its worst tile of 8 x 8 pixels. */
  const error = (image: Float32Array) => {
    const d = image.map((v, i) => tone(v) - toned[i]!);
    const tiles = new Float64Array(columns * Math.ceil(height / 8));
    let pixel = 0;
    let eye = 0;
    for (let i = 0; i < d.length; i++) {
      pixel += d[i]! ** 2;
      const p = (i / 3) | 0;
      tiles[((((p / width) | 0) / 8) | 0) * columns + (((p % width) / 8) | 0)]! += d[i]! ** 2 / 192;
    }
    for (const value of blur(blur(d, 3, width), 3 * width, height)) eye += value ** 2;
    return { pixel: pixel / d.length, eye: eye / d.length, worst: tiles.reduce((a, b) => Math.max(a, b)) };
  };
  /** The sample count at which the curve reaches `target`, both axes logarithmic. */
  const reach = (counts: number[], curve: number[], target: number) => {
    let i = 1;
    while (i < curve.length - 1 && curve[i]! > target) i++;
    const t = Math.log(target / curve[i - 1]!) / Math.log(curve[i]! / curve[i - 1]!);
    return counts[i - 1]! * (counts[i]! / counts[i - 1]!) ** t;
  };

  const both: Side[] = sides;
  const fromHalf = (h: number) => {
    const [e, m] = [(h >> 10) & 31, h & 1023];
    return (h & 0x8000 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -14 * (m / 1024));
  };
  const mixed = device.createTexture({
    size: [width, height],
    format: 'rgba16float',
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
  });
  /** The OIDN result of the accumulated mean of `side` after `samples`, with the inputs the viewer gives it. */
  const clean = async (side: Side, samples: number) => {
    const { radiance: color, albedo, normal } = side.accumulator;
    const output = (await side.denoiser!.denoise({ color, albedo, normal, width, height }).result)!;
    const encoder = device.createCommandEncoder();
    const texture = side.unbias?.encode(encoder, output, side.accumulator.picture, samples, mixed) ?? output;
    encoder.copyTextureToBuffer({ texture }, { buffer: readBuffer, bytesPerRow: width * 8 }, [width, height]);
    device.queue.submit([encoder.finish()]);
    await readBuffer.mapAsync(GPUMapMode.READ, 0, pixels * 8);
    const half = new Uint16Array(readBuffer.getMappedRange(0, pixels * 8));
    const rgb = Float32Array.from({ length: pixels * 3 }, (_, i) => fromHalf(half[i + ((i / 3) | 0)]!));
    readBuffer.unmap();
    return rgb;
  };
  async function denoised() {
    const points = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256];
    const curves = both.map(() => points.map(() => 0));
    const costs: number[] = [];
    for (let range = first; range < first + ranges; range++) {
      for (const side of both) side.accumulator.reset();
      for (let sample = 0; sample < 256; sample++) {
        const ms = [0, 0];
        for (const index of sample % 2 ? [1, 0] : [0, 1]) ms[index] = await frame(both[index]!, range * 4096 + sample);
        costs.push(ms[1]! / ms[0]!);
        const at = points.indexOf(sample + 1);
        if (at < 0) continue;
        for (const [index, side] of both.entries()) curves[index]![at]! += error(await clean(side, sample + 1)).pixel / ranges;
      }
    }
    costs.sort((x, y) => x - y);
    const cost = costs[costs.length >> 1]!;
    const [a, b] = curves as [number[], number[]];
    const levels = Object.fromEntries(
      [16, 64, 256].map((level) => {
        const target = a[points.indexOf(level)]!;
        // False: the ratio is an extrapolation, B stays above the target or is under it from its first point.
        const bracketed = b[0]! >= target && b.some((e) => e <= target);
        const samples = reach(points, b, target);
        return [`at${level}`, { mseA: +target.toExponential(3), mseB: +b[points.indexOf(level)]!.toExponential(3), time: +((samples / level) * cost).toFixed(3), bracketed }];
      }),
    );
    device.destroy();
    return {
      scene: id,
      ranges: [first, first + ranges - 1],
      costPerSample: +cost.toFixed(3),
      ...levels,
      samples: points,
      curveA: a.map((e) => +e.toExponential(2)),
      curveB: b.map((e) => +e.toExponential(2)),
      errors: errors.slice(0, 2),
      reference: encoded as string | undefined,
    };
  }

  for (let i = 0; i < 8; i++) for (const side of sides) await frame(side, i);
  if (oidn) return denoised();
  const mse = sides.map(() => CHECKPOINTS.map(() => ({ pixel: 0, eye: 0, worst: 0 })));
  const costs: number[] = [];
  const means = sides.map(() => 0);
  for (let range = first; range < first + ranges; range++) {
    for (const side of sides) side.accumulator.reset();
    for (let sample = 0; sample < 256; sample++) {
      const ms = [0, 0];
      // ABBA, so that whatever the first frame of a pair pays is shared.
      for (const index of sample % 2 ? [1, 0] : [0, 1]) ms[index] = await frame(sides[index]!, range * 4096 + sample);
      costs.push(ms[1]! / ms[0]!);
      const at = CHECKPOINTS.indexOf(sample + 1);
      if (at < 0) continue;
      for (const [index, side] of sides.entries()) {
        const image = await read(side.shares ? side.accumulator.picture : side.accumulator.radiance);
        const got = error(image);
        for (const key of ['pixel', 'eye', 'worst'] as const) mse[index]![at]![key] += got[key] / ranges;
        if (sample === 255) means[index]! += image.reduce((sum, v) => sum + v, 0);
      }
    }
  }
  costs.sort((a, b) => a - b);
  const cost = costs[costs.length >> 1]!;

  // A frame of four samples against four of one, on A: what tracing one sample at a time costs.
  const split: number[] = [];
  for (let i = 0; i < 60; i++) {
    let ones = 0;
    for (let k = 0; k < 4; k++) ones += await frame(sides[0]!, 4 * i + k);
    split.push(ones / (await frame(sides[0]!, 4 * i, 4)));
  }
  split.sort((a, b) => a - b);

  const levels = Object.fromEntries(
    LEVELS.map((level) => {
      const at = CHECKPOINTS.indexOf(level);
      const of = (key: 'pixel' | 'eye') => ({
        error: +(mse[1]![at]![key] / mse[0]![at]![key]).toFixed(3),
        time: +((reach(CHECKPOINTS, mse[1]!.map((m) => m[key]), mse[0]![at]![key]) / level) * cost).toFixed(3),
      });
      return [`at${level}`, { pixel: of('pixel'), eye1px: of('eye'), worstTile: +(mse[1]![at]!.worst / mse[0]![at]!.worst).toFixed(3) }];
    }),
  );
  device.destroy();
  return {
    scene: id,
    costPerSample: +cost.toFixed(3),
    fourOfOneOverOneOfFour: +split[split.length >> 1]!.toFixed(3),
    ...levels,
    meanDiff: +(means[1]! / means[0]! - 1).toExponential(2),
    errors: errors.slice(0, 2),
    reference: encoded as string | undefined,
  };
}
