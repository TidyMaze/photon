// A/B of the path tracer's GPU time in headless Chrome, both variants interleaved frame by frame.
//   bun scripts/bench-render.ts [--base checkout: A runs its tracer, scene upload and shaders] [--a variant.ts] [--b variant.ts] [--scenes cornell,exterieur] [--pairs 120] [--spp 1]
//                               [--skip-b 0]: B starts that many samples further in the sequence, to see seed noise
// Without --b this is the A/A control. A variant file exports default a `Variant` (scripts/bench-variant.ts).
import { mkdtempSync, rmSync } from 'node:fs';
import { loadavg, tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { chromium } from '@playwright/test';
import { createServer } from 'vite';
import type { Variant } from './bench-variant';

const { values } = parseArgs({
  options: {
    base: { type: 'string' },
    a: { type: 'string' },
    b: { type: 'string' },
    scenes: { type: 'string', default: 'cornell,materiaux,nature-morte,exterieur' },
    pairs: { type: 'string', default: '120' },
    spp: { type: 'string', default: '1' },
    'skip-b': { type: 'string', default: '0' },
  },
});

const root = resolve(import.meta.dirname, '..');
const cacheDir = mkdtempSync(join(tmpdir(), 'photon-bench-'));
const variantUrl = (file?: string) => (file ? `/@fs${resolve(file)}` : null);
const server = await createServer({
  root,
  configFile: false,
  cacheDir,
  logLevel: 'error',
  build: { target: 'esnext' },
  worker: { format: 'es' },
  // Peers edit this checkout: a reload in the middle of a measurement would lose it.
  server: { port: 20_000 + Math.floor(Math.random() * 40_000), hmr: false, watch: null, fs: { strict: false } },
});
await server.listen();
const browser = await chromium.launch({ channel: 'chrome', args: ['--enable-webgpu-developer-features'] });
try {
  const page = await browser.newPage();
  page.on('pageerror', (error) => console.error(error.message));
  page.on('console', (message) => console.log(message.text()));
  await page.route('**/bench', (route) => route.fulfill({ contentType: 'text/html', body: '<title>bench</title>' }));
  await page.goto(`${server.resolvedUrls!.local[0]}bench`);
  for (const scene of values.scenes.split(',')) {
    const result = await page.evaluate(measure, {
      scene,
      pairs: Number(values.pairs),
      spp: Number(values.spp),
      skipB: Number(values['skip-b']),
      urls: [variantUrl(values.a), variantUrl(values.b)],
      roots: [values.base ? `/@fs${resolve(values.base)}` : '', ''],
    });
    console.log(JSON.stringify({ ...result, load: Math.round(loadavg()[0]!) }));
  }
} finally {
  await browser.close();
  await server.close();
  rmSync(cacheDir, { recursive: true, force: true });
}

type Request = { scene: string; pairs: number; spp: number; skipB: number; urls: (string | null)[]; roots: string[] };

async function measure({ scene: id, pairs, spp, skipB, urls, roots }: Request) {
  const load = (path: string) => import(path);
  const { demos } = (await load('/src/scene/demos.ts')) as typeof import('../src/scene/demos');
  const { Accumulator } = (await load('/src/render/accumulator.ts')) as typeof import('../src/render/accumulator');
  const { cameraUniform } = (await load('/src/render/camera.ts')) as typeof import('../src/render/camera');
  const { buildBvh } = (await load('/src/bvh/build.ts')) as typeof import('../src/bvh/build');
  const [width, height, warmup, slots] = [1280, 720, 8, 64];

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

  const createModule = device.createShaderModule.bind(device);
  type Side = {
    gpu: import('../src/render/scene-gpu').SceneGpu;
    tracer: Awaited<ReturnType<NonNullable<Variant['create']>>>;
    accumulator: InstanceType<typeof Accumulator>;
    times: number[];
  };
  const sides: Side[] = [];
  const buildMs: number[] = [];
  for (const [index, url] of urls.entries()) {
    const source = roots[index]!;
    const { createSceneGpu } = (await load(`${source}/src/render/scene-gpu.ts`)) as typeof import('../src/render/scene-gpu');
    const { PathTracer } = (await load(`${source}/src/render/path-tracer.ts`)) as typeof import('../src/render/path-tracer');
    const variant: Variant = url ? (await load(url)).default : {};
    const gpu: Side['gpu'] =
      variant.build || !sides[0] || source !== roots[0]
        ? await createSceneGpu(device, scene, async (positions, indices) => {
            const start = performance.now();
            const bvh = await (variant.build ?? buildBvh)(positions, indices);
            buildMs.push(Math.round(performance.now() - start));
            return bvh;
          })
        : sides[0].gpu;
    device.createShaderModule = (descriptor) => {
      let code = descriptor.code;
      if (code.includes('fn trace_closest')) {
        for (const [from, to] of variant.edits ?? []) {
          const next = code.replace(from, () => to);
          if (next === code) throw new Error(`Nothing matches ${from}`);
          code = next;
        }
      }
      return createModule({ ...descriptor, code });
    };
    const tracer = await (variant.create ?? PathTracer.create)(device, gpu, width, height);
    device.createShaderModule = createModule;
    sides.push({ gpu, tracer, accumulator: new Accumulator(device, width, height), times: [] });
  }

  const querySet = device.createQuerySet({ type: 'timestamp', count: slots });
  const stamps = device.createBuffer({ size: slots * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const stampsRead = device.createBuffer({ size: slots * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  // Time from the start of the first compute pass of the tracer to the end of its last one.
  const frame = async (side: (typeof sides)[number], firstSample: number) => {
    const encoder = device.createCommandEncoder();
    const begin = encoder.beginComputePass.bind(encoder);
    let used = 0;
    encoder.beginComputePass = (descriptor) => {
      const writes = { querySet, beginningOfPassWriteIndex: used, endOfPassWriteIndex: used + 1 };
      used += 2;
      return begin({ ...descriptor, timestampWrites: writes });
    };
    side.tracer.encode(encoder, { camera, firstSample, samples: spp });
    encoder.beginComputePass = begin;
    side.accumulator.encode(encoder, side.tracer, spp);
    encoder.resolveQuerySet(querySet, 0, used, stamps, 0);
    encoder.copyBufferToBuffer(stamps, 0, stampsRead, 0, used * 8);
    device.queue.submit([encoder.finish()]);
    await stampsRead.mapAsync(GPUMapMode.READ);
    const at = [...new BigUint64Array(stampsRead.getMappedRange(0, used * 8))];
    stampsRead.unmap();
    const first = at.filter((_, i) => i % 2 === 0).reduce((a, b) => (b < a ? b : a));
    const last = at.filter((_, i) => i % 2 === 1).reduce((a, b) => (b > a ? b : a));
    return Number(last - first) / 1e6;
  };

  for (let pair = 0; pair < warmup + pairs; pair++) {
    // ABBA, so that whatever the first frame of a pair pays is shared.
    for (const index of pair % 2 ? [1, 0] : [0, 1]) {
      const time = await frame(sides[index]!, pair * spp + index * skipB);
      if (pair >= warmup) sides[index]!.times.push(time);
    }
  }

  const read = async (texture: GPUTexture) => {
    const buffer = device.createBuffer({ size: width * height * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: width * 16 }, [width, height]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(buffer.getMappedRange().slice(0));
    buffer.destroy();
    return data;
  };
  const [a, b] = [await read(sides[0]!.accumulator.radiance), await read(sides[1]!.accumulator.radiance)];
  const means = [a, b].map((data) => data.reduce((sum, v, i) => (i % 4 === 3 ? sum : sum + v), 0) / (width * height * 3));
  let different = 0;
  for (let i = 0; i < a.length; i++) if (Math.abs(a[i]! - b[i]!) > 1e-3 * Math.max(1, Math.abs(a[i]!))) different++;

  let squares = 0;
  // Compressed as a viewer sees it, so that a few very bright pixels do not decide alone.
  for (let i = 0; i < a.length; i++) if (i % 4 !== 3) squares += (a[i]! / (1 + a[i]!) - b[i]! / (1 + b[i]!)) ** 2;

  const sorted = (values: number[]) => [...values].sort((x, y) => x - y);
  const ratios = sorted(sides[1]!.times.map((time, i) => time / sides[0]!.times[i]!));
  // 95 % interval of the median from the order statistics.
  const spread = 0.98 * Math.sqrt(pairs);
  const at = (rank: number) => +ratios[Math.max(0, Math.min(pairs - 1, Math.round(rank)))]!.toFixed(4);
  const median = (values: number[]) => +sorted(values)[values.length >> 1]!.toFixed(2);
  device.destroy();
  return {
    scene: id,
    ratio: at((pairs - 1) / 2),
    ci95: [at((pairs - 1) / 2 - spread), at((pairs - 1) / 2 + spread)],
    msA: median(sides[0]!.times),
    msB: median(sides[1]!.times),
    meanDiff: +(means[1]! / means[0]! - 1).toExponential(2),
    differing: +(different / a.length).toFixed(4),
    rmse: +Math.sqrt(squares / (width * height * 3)).toExponential(2),
    buildMs,
    errors: errors.slice(0, 2),
  };
}
