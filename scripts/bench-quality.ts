// Time to reach the same error, A against B, in headless Chrome: GPU time per sample (interleaved) times the
// mean squared error after exposure, tone curve and display gamma, against a reference picture rendered by A and cached.
//   bun scripts/bench-quality.ts [--base checkout for A] [--b variant.ts] [--scenes cornell,exterieur] [--ranges 8]
//                                [--skip-b 0]: B starts that far in the sequence, to see seed noise
//                                [--converge 8192]: also renders each side that long and compares it to the reference
// Without --base and --b this is the A/A control. A variant file exports default a `Variant` (scripts/bench-variant.ts).
import { existsSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs';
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
    ranges: { type: 'string', default: '8' },
    'skip-b': { type: 'string', default: '0' },
    converge: { type: 'string', default: '0' },
    reference: { type: 'string', default: '../reference' },
  },
});

const root = resolve(import.meta.dirname, '..');
const references = resolve(root, values.reference);
mkdirSync(references, { recursive: true });
const cacheDir = mkdtempSync(join(tmpdir(), 'photon-quality-'));
const variantUrl = (file?: string) => (file ? `/@fs${resolve(file)}` : null);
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
  for (const scene of values.scenes.split(',')) {
    const file = join(references, `${scene}.f32`);
    const result = await page.evaluate(measure, {
      scene,
      cached: existsSync(file),
      ranges: Number(values.ranges),
      skipB: Number(values['skip-b']),
      converge: Number(values.converge),
      urls: [variantUrl(values.a), variantUrl(values.b)],
      roots: [values.base ? `/@fs${resolve(values.base)}` : '', ''],
    });
    if (result.reference) {
      // Renamed into place: others read these files.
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

type Request = {
  scene: string;
  cached: boolean;
  ranges: number;
  skipB: number;
  converge: number;
  urls: (string | null)[];
  roots: string[];
};

async function measure({ scene: id, cached, ranges, skipB, converge, urls, roots }: Request) {
  const load = (path: string) => import(path);
  const { demos } = (await load('/src/scene/demos.ts')) as typeof import('../src/scene/demos');
  const { Accumulator } = (await load('/src/render/accumulator.ts')) as typeof import('../src/render/accumulator');
  const { cameraUniform } = (await load('/src/render/camera.ts')) as typeof import('../src/render/camera');
  const [width, height] = [640, 360];
  const pixels = width * height;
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

  const createModule = device.createShaderModule.bind(device);
  const sides: {
    tracer: Awaited<ReturnType<NonNullable<Variant['create']>>>;
    accumulator: InstanceType<typeof Accumulator>;
    times: number[];
  }[] = [];
  for (const [index, url] of urls.entries()) {
    const source = roots[index]!;
    const { createSceneGpu } = (await load(`${source}/src/render/scene-gpu.ts`)) as typeof import('../src/render/scene-gpu');
    const { PathTracer } = (await load(`${source}/src/render/path-tracer.ts`)) as typeof import('../src/render/path-tracer');
    const { buildBvh } = (await load(`${source}/src/bvh/build.ts`)) as typeof import('../src/bvh/build');
    const variant: Variant = url ? (await load(url)).default : {};
    const gpu = await createSceneGpu(device, scene, variant.build ?? buildBvh);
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
    sides.push({ tracer, accumulator: new Accumulator(device, width, height), times: [] });
  }
  type Side = (typeof sides)[number];

  const querySet = device.createQuerySet({ type: 'timestamp', count: 8 });
  const stamps = device.createBuffer({ size: 64, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const stampsRead = device.createBuffer({ size: 64, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const frame = async (side: Side, firstSample: number, samples: number, timed: boolean) => {
    const encoder = device.createCommandEncoder();
    const begin = encoder.beginComputePass.bind(encoder);
    if (timed) {
      encoder.beginComputePass = () => begin({ timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
    }
    side.tracer.encode(encoder, { camera, firstSample, samples });
    encoder.beginComputePass = begin;
    side.accumulator.encode(encoder, side.tracer, samples);
    if (!timed) {
      device.queue.submit([encoder.finish()]);
      return;
    }
    encoder.resolveQuerySet(querySet, 0, 2, stamps, 0);
    encoder.copyBufferToBuffer(stamps, 0, stampsRead, 0, 16);
    device.queue.submit([encoder.finish()]);
    await stampsRead.mapAsync(GPUMapMode.READ);
    const [first, last] = new BigUint64Array(stampsRead.getMappedRange(0, 16));
    side.times.push(Number(last! - first!) / 1e6);
    stampsRead.unmap();
  };

  const readBuffer = device.createBuffer({ size: pixels * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  /** Mean radiance, rgb only. */
  const read = async (side: Side) => {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: side.accumulator.radiance }, { buffer: readBuffer, bytesPerRow: width * 16 }, [width, height]);
    device.queue.submit([encoder.finish()]);
    await readBuffer.mapAsync(GPUMapMode.READ);
    const rgba = new Float32Array(readBuffer.getMappedRange());
    const rgb = new Float32Array(pixels * 3);
    for (let i = 0; i < pixels; i++) rgb.set(rgba.subarray(4 * i, 4 * i + 3), 3 * i);
    readBuffer.unmap();
    return rgb;
  };
  const render = async (side: Side, start: number, total: number) => {
    side.accumulator.reset();
    for (let sample = 0; sample < total; sample += 8) {
      await frame(side, start + sample, 8, false);
      if (sample % 64 === 56) await device.queue.onSubmittedWorkDone();
    }
    return read(side);
  };

  let reference: Float32Array;
  let encoded: string | undefined;
  if (cached) {
    reference = new Float32Array(await (await fetch(`/reference/${id}.f32`)).arrayBuffer());
  } else {
    reference = await render(sides[0]!, REFERENCE_START, REFERENCE_SAMPLES);
    const bytes = new Uint8Array(reference.buffer);
    let binary = '';
    for (let i = 0; i < bytes.length; i += 1 << 15) binary += String.fromCharCode(...bytes.subarray(i, i + (1 << 15)));
    encoded = btoa(binary);
  }

  // Display gamma included, so that dark noise counts as much as it shows.
  const tone = (x: number) => (Math.max(x * exposure, 0) / (1 + Math.max(x * exposure, 0))) ** (1 / 2.2);
  const toned = reference.map(tone);
  const error = (image: Float32Array) => {
    let squares = 0;
    let worst = 0;
    for (let i = 0; i < image.length; i++) {
      const d = tone(image[i]!) - toned[i]!;
      squares += d * d;
      if (Math.abs(d) > worst) worst = Math.abs(d);
    }
    return { mse: squares / image.length, worst };
  };
  const mean = (image: Float32Array) => image.reduce((sum, v) => sum + v, 0) / image.length;

  const counts = [1, 4, 16, 64, 256];
  const mse = sides.map(() => counts.map(() => 0));
  const worst = sides.map(() => 0);
  const means = sides.map(() => 0);
  for (let pair = 0; pair < 8; pair++) for (const index of pair % 2 ? [1, 0] : [0, 1]) await frame(sides[index]!, pair, 1, true);
  for (const side of sides) side.times.length = 0;
  for (let range = 0; range < ranges; range++) {
    for (const side of sides) side.accumulator.reset();
    // One long range, the others stop at 64.
    const total = range ? 64 : 256;
    for (let sample = 0; sample < total; sample++) {
      for (const index of sample % 2 ? [1, 0] : [0, 1]) {
        await frame(sides[index]!, range * 1024 + sample + index * skipB, 1, true);
      }
      const at = counts.indexOf(sample + 1);
      if (at < 0) continue;
      for (const [index, side] of sides.entries()) {
        const image = await read(side);
        const got = error(image);
        mse[index]![at]! += got.mse / (sample + 1 === 256 ? 1 : ranges);
        if (sample + 1 === 64) worst[index] = Math.max(worst[index]!, got.worst);
        if (sample + 1 === 256) means[index] = mean(image);
      }
    }
  }

  const converged: Record<string, number>[] = [];
  if (converge) {
    for (const side of sides) {
      const image = await render(side, 1 << 21, converge);
      converged.push({ meanDiff: +(mean(image) / mean(reference) - 1).toExponential(2), rmse: +Math.sqrt(error(image).mse).toExponential(2) });
    }
  }

  const sorted = (values: number[]) => [...values].sort((x, y) => x - y);
  const t = sorted(sides[1]!.times.map((time, i) => time / sides[0]!.times[i]!))[sides[0]!.times.length >> 1]!;
  const median = (values: number[]) => +sorted(values)[values.length >> 1]!.toFixed(2);
  const e = counts.map((_, i) => mse[1]![i]! / mse[0]![i]!);
  device.destroy();
  return {
    scene: id,
    t: +t.toFixed(3),
    msA: median(sides[0]!.times),
    msB: median(sides[1]!.times),
    e: Object.fromEntries(counts.map((n, i) => [n, +e[i]!.toFixed(3)])),
    eff: Object.fromEntries(counts.map((n, i) => [n, +(t * e[i]!).toFixed(3)])),
    mseA64: +mse[0]![3]!.toExponential(3),
    meanDiff256: +(means[1]! / means[0]! - 1).toExponential(2),
    worst64: worst.map((w) => +w.toFixed(3)),
    ...(converge ? { converged } : {}),
    errors: errors.slice(0, 2),
    reference: encoded as string | undefined,
  };
}
