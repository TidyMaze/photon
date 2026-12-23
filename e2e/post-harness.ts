// Page side of post.spec.ts: a small ray traced scene standing in for the path tracer.
import { Denoiser } from '../src/post/denoiser';
import { Display } from '../src/post/display';
import { Oidn } from '../src/post/oidn';
import { toHalf } from '../src/light/half';
import type { Vec3 } from '../src/types';

const TAN = 0.5;
const SPHERES: { centre: Vec3; radius: number; albedo: Vec3; emissive: number; material: number }[] = [
  { centre: [-1.1, -0.4, -4.5], radius: 0.6, albedo: [0.8, 0.15, 0.1], emissive: 0, material: 1 },
  { centre: [0.4, -0.55, -3.8], radius: 0.45, albedo: [0.1, 0.5, 0.8], emissive: 0, material: 2 },
  { centre: [1.5, -0.25, -5], radius: 0.75, albedo: [0.8, 0.8, 0.8], emissive: 0, material: 3 },
  { centre: [-0.2, 0.75, -4.6], radius: 0.18, albedo: [1, 0.8, 0.5], emissive: 40, material: 4 },
];
const LIGHT: Vec3 = [-0.2, 0.75, -4.6];

const add = (a: Vec3, b: Vec3, s = 1): Vec3 => [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (a: Vec3) => add([0, 0, 0], a, 1 / Math.hypot(...a));

function trace(origin: Vec3, direction: Vec3, skip = -1) {
  let best: { t: number; normal: Vec3; albedo: Vec3; emissive: number; material: number } | null = null;
  SPHERES.forEach((sphere, i) => {
    if (i === skip) return;
    const to = add(origin, sphere.centre, -1);
    const b = dot(to, direction);
    const disc = b * b - dot(to, to) + sphere.radius ** 2;
    const t = -b - Math.sqrt(disc);
    if (disc > 0 && t > 1e-3 && (!best || t < best.t)) {
      best = { t, normal: unit(add(add(origin, direction, t), sphere.centre, -1)), albedo: sphere.albedo, emissive: sphere.emissive, material: sphere.material };
    }
  });
  const plane = (axis: 1 | 2, level: number, material: number) => {
    const t = (level - origin[axis]) / direction[axis];
    const current = best as { t: number } | null;
    if (!(t > 1e-3) || (current && t >= current.t)) return;
    const p = add(origin, direction, t);
    if (axis === 2 && p[1] > 1.4) return;
    const checker = (Math.floor(p[0] * 2) + Math.floor(p[axis === 1 ? 2 : 1] * 2)) & 1;
    const albedo: Vec3 = axis === 1 ? (checker ? [0.7, 0.7, 0.68] : [0.12, 0.12, 0.13]) : [0.6, 0.5, 0.35];
    best = { t, normal: axis === 1 ? [0, 1, 0] : [0, 0, 1], albedo, emissive: 0, material };
  };
  plane(1, -1, 5);
  plane(2, -6.5, 6);
  return best as { t: number; normal: Vec3; albedo: Vec3; emissive: number; material: number } | null;
}

function buildScene(width: number, height: number) {
  const n = width * height;
  const exact = new Float32Array(n * 4).fill(1);
  const albedo = new Float32Array(n * 4).fill(1);
  const normal = new Float32Array(n * 4);
  const depth = new Float32Array(n * 2);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const direction = unit([(((x + 0.5) / width) * 2 - 1) * TAN * (width / height), (1 - ((y + 0.5) / height) * 2) * TAN, -1]);
      const hit = trace([0, 0, 0], direction);
      if (!hit) {
        const up = Math.max(direction[1], 0);
        exact.set([0.6 - up, 0.75 - up, 1.1 - up], 4 * i);
        depth.set([-1, 0], 2 * i);
        continue;
      }
      const p = add([0, 0, 0], direction, hit.t);
      const toLight = add(LIGHT, p, -1);
      const distance = Math.hypot(...toLight);
      const l = unit(toLight);
      const blocker = trace(add(p, hit.normal, 1e-3), l, 3);
      const lit = blocker && blocker.t < distance && blocker.material !== 4 ? 0 : (6 * Math.max(dot(hit.normal, l), 0)) / (distance * distance + 0.3);
      const irradiance = lit + 0.12 + 0.1 * Math.max(hit.normal[1], 0);
      exact.set(hit.albedo.map((a) => a * (hit.emissive || irradiance)), 4 * i);
      albedo.set(hit.albedo, 4 * i);
      normal.set([...hit.normal, 0.8], 4 * i);
      depth.set([hit.t, hit.material], 2 * i);
    }
  }
  return { exact, albedo, normal, depth };
}

export async function startHarness(width: number, height: number) {
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const wanted: GPUFeatureName[] = ['timestamp-query', 'shader-f16', 'float32-filterable'];
  const device = await adapter!.requestDevice({ requiredFeatures: wanted.filter((f) => adapter!.features.has(f)) });
  device.pushErrorScope('validation');

  const canvas = document.querySelector('canvas')!;
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext('webgpu')!;
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format });

  const scene = buildScene(width, height);
  const texture = (data: Float32Array, format: 'rgba16float' | 'rg32float' = 'rgba16float') => {
    const result = device.createTexture({ size: [width, height], format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const bytes = format === 'rg32float' ? data : Uint16Array.from(data, (v) => toHalf(Math.abs(v)) | (v < 0 ? 0x8000 : 0));
    device.queue.writeTexture({ texture: result }, bytes as Float32Array<ArrayBuffer>, { bytesPerRow: width * 8 }, [width, height]);
    return result;
  };
  // Light noise of one sample per pixel: exponential, mean 1. The emissive sphere is noiseless, as in a path tracer.
  let state = 7;
  const random = () => (state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 2 ** 32;
  const noisyFrame = () =>
    scene.exact.map((v, i) => (i % 4 === 3 || v === 0 || scene.depth[(i >> 2) * 2]! < 0 || scene.depth[(i >> 2) * 2 + 1] === 4 ? v : v * -Math.log(1 - random())));
  const first = noisyFrame();

  const guides = { albedo: texture(scene.albedo), normal: texture(scene.normal), depth: texture(scene.depth, 'rg32float') };
  const denoiser = new Denoiser(device);
  denoiser.resize(width, height);
  const display = new Display(device, format);
  const settings = { exposure: 0, bloom: 0.04 };
  const camera = new Float32Array([0, 0, 0, 0, (TAN * width) / height, 0, 0, 1, 0, TAN, 0, (2 * TAN) / height, 0, 0, -1, 0]);

  const show = async (source: GPUTexture) => {
    const encoder = device.createCommandEncoder();
    display.encode(encoder, source, context.getCurrentTexture().createView(), settings);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
  };

  async function read(source: GPUTexture): Promise<Float32Array> {
    const bytesPerRow = Math.ceil((width * 8) / 256) * 256;
    const buffer = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: source }, { buffer, bytesPerRow }, [width, height]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const halves = new Uint16Array(buffer.getMappedRange());
    const out = Float32Array.from({ length: width * height * 4 }, (_, i) => {
      const h = halves[Math.floor(i / (width * 4)) * (bytesPerRow / 2) + (i % (width * 4))]!;
      const exponent = (h >> 10) & 31;
      const value = exponent ? (1 + (h & 1023) / 1024) * 2 ** (exponent - 15) : (h & 1023) * 2 ** -24;
      return h & 0x8000 ? -value : value;
    });
    buffer.destroy();
    return out;
  }

  // Error on what a viewer sees: values above 1 are compressed.
  const rmse = (image: Float32Array) => {
    const compress = (v: number) => v / (1 + v);
    let sum = 0;
    image.forEach((v, i) => i % 4 !== 3 && (sum += (compress(v) - compress(scene.exact[i]!)) ** 2));
    return Math.sqrt(sum / (width * height * 3));
  };

  /** Records work between two timestamps and returns its duration in ms. */
  async function timed(passes: string[], record: (encoder: GPUCommandEncoder, writes: GPUComputePassTimestampWrites[]) => void) {
    const count = passes.length * 2;
    const querySet = device.createQuerySet({ type: 'timestamp', count });
    const resolve = device.createBuffer({ size: count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size: count * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    record(encoder, passes.map((_, i) => ({ querySet, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 })));
    encoder.resolveQuerySet(querySet, 0, count, resolve, 0);
    encoder.copyBufferToBuffer(resolve, 0, readback, 0, count * 8);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const stamps = new BigUint64Array(readback.getMappedRange());
    const result = passes.map((_, i) => Number(stamps[2 * i + 1]! - stamps[2 * i]!) / 1e6);
    readback.destroy();
    resolve.destroy();
    return result;
  }

  const oidn = new Oidn(device);

  return {
    /** OIDN on the mean of four frames, as the accumulator would hand it over. */
    async showOidn() {
      const frames = [first, noisyFrame(), noisyFrame(), noisyFrame()];
      const mean = first.map((_, i) => (frames[0]![i]! + frames[1]![i]! + frames[2]![i]! + frames[3]![i]!) / 4);
      const color = texture(mean);
      const run = () => oidn.denoise({ color, albedo: guides.albedo, normal: guides.normal, width, height }).result;
      let start = performance.now();
      await run();
      const coldMs = Math.round(performance.now() - start);
      start = performance.now();
      const output = (await run())!;
      const warmMs = Math.round(performance.now() - start);
      const result = await read(output);
      await show(output);
      return { coldMs, warmMs, error: rmse(result), noisyError: rmse(mean) };
    },
    showNoisy: () => show(texture(first)),
    showExact: () => show(texture(scene.exact)),
    async showDenoised() {
      const radiances = [first, ...Array.from({ length: 7 }, noisyFrame)].map((data) => texture(data));
      const inputs = (radiance: GPUTexture) => ({ ...guides, radiance, camera, previousCamera: camera, reset: false });
      const samples: number[][] = [];
      let output!: GPUTexture;
      for (let i = 0; i < 30; i++) {
        samples.push(
          await timed(['denoiser', 'bloom', 'display'], (encoder, [a, b, c]) => {
            output = denoiser.encode(encoder, inputs(radiances[i % radiances.length]!), a);
            display.encode(encoder, output, context.getCurrentTexture().createView(), settings, { bloom: b, display: c });
          }),
        );
      }
      const median = (k: number) => Number(samples.map((s) => s[k]!).sort((a, b) => a - b)[15]!.toFixed(2));
      const result = await read(output);
      await show(output);
      return {
        timings: { denoiser: median(0), bloom: median(1), display: median(2) },
        error: rmse(result),
        noisyError: rmse(first),
      };
    },
    validationError: async () => (await device.popErrorScope())?.message ?? null,
  };
}
