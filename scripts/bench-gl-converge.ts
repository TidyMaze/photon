// Time to the same picture quality in WebGL2: the published tracer and its plain mean (A) against this one and its
// shared mean (B), in headless Chrome. Twin of bench-converge.ts: frames interleaved by cumulated time, error to a
// reference in display space, pixel by pixel and after a gaussian blur of 1 pixel. `shown` compares what each viewer
// displays by default (denoised) at equal time, `shownTime` the time it takes to reach A's error there.
//   bun scripts/bench-gl-converge.ts --base <checkout for A> --reference <directory for the cached references>
//                                    [--scenes cornell,exterieur] [--repeats 3] [--top 256]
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
    repeats: { type: 'string', default: '3' },
    top: { type: 'string', default: '256' },
    reference: { type: 'string' },
  },
});
if (!values.base || !values.reference) throw new Error('--base <published checkout> and --reference <directory> are needed');

const root = resolve(import.meta.dirname, '..');
const references = resolve(values.reference);
mkdirSync(references, { recursive: true });
const cacheDir = mkdtempSync(join(tmpdir(), 'photon-gl-converge-'));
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
const browser = await chromium.launch({ channel: 'chrome' });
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
      repeats: Number(values.repeats),
      top: Number(values.top),
      base: `/@fs${resolve(values.base)}`,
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

type Request = { scene: string; cached: boolean; repeats: number; top: number; base: string };

async function measure({ scene: id, cached, repeats, top, base }: Request) {
  const load = (path: string) => import(path);
  const { demos } = (await load('/src/scene/demos.ts')) as typeof import('../src/scene/demos');
  const { cameraUniform } = (await load('/src/render/camera.ts')) as typeof import('../src/render/camera');
  const [width, height] = [640, 360];
  const pixels = width * height;
  // Samples traced between two waits for the GPU.
  const PER_FRAME = 4;
  const CHECKPOINTS = [4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384].filter((count) => count <= top * 1.5);
  const LEVELS = [16, 64, 256].filter((count) => count <= top);
  const REFERENCE_SAMPLES = 8192;
  const REFERENCE_START = 1 << 20;

  const scene = await demos.find((demo) => demo.id === id)!.load();
  const camera = cameraUniform(scene.camera, width, height);
  const exposure = 2 ** scene.camera.exposure;

  const sides: any[] = [];
  for (const root of [base, '']) {
    const [{ createGl }, { createGlScene }, { compileTracer, GlTracer }, { GlAccumulator }, { GlDenoiser }] = (await Promise.all(
      ['context', 'scene', 'tracer', 'accumulator', 'denoiser'].map((m) => load(`${root}/src/gl/${m}.ts`)),
    )) as any[];
    const context = createGl(document.createElement('canvas'));
    const gl: WebGL2RenderingContext = context.gl;
    const program = await compileTracer(context);
    const gpu = await createGlScene(context, scene);
    const tracer = new GlTracer(context, program, width, height);
    const accumulator = await GlAccumulator.create(context, width, height);
    const denoiser = await GlDenoiser.create(context);
    const framebuffer = gl.createFramebuffer();
    const read = (texture: any, w = width, h = height) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture.texture, 0);
      const rgba = new Float32Array(w * h * 4);
      gl.readPixels(0, 0, w, h, gl.RGBA, gl.FLOAT, rgba);
      return rgba;
    };
    // What the viewer of this side shows without a denoiser.
    const mean = () => (root ? accumulator.radiance : accumulator.picture);
    sides.push({ context, gpu, tracer, accumulator, denoiser, mean, read, time: 0, samples: 0 });
  }
  type Side = any;

  /** The next `samples` of `side`, as its viewer draws them, adding the time until the GPU is done with them. */
  const frame = async (side: Side, samples: number) => {
    const { tracer, accumulator, gpu } = side;
    const begin = performance.now();
    for (let i = 0; i < samples; i++) {
      tracer.render(gpu, { camera, sample: accumulator.samples });
      accumulator.add(tracer.output);
    }
    side.read(side.mean(), 1, 1);
    side.time += performance.now() - begin;
    side.samples = accumulator.samples;
    await new Promise((resolve) => setTimeout(resolve));
  };
  const rgbOf = (rgba: Float32Array) => {
    const rgb = new Float32Array(pixels * 3);
    for (let i = 0; i < pixels; i++) rgb.set(rgba.subarray(4 * i, 4 * i + 3), 3 * i);
    return rgb;
  };

  let reference: Float32Array;
  let encoded: string | undefined;
  if (cached) {
    reference = new Float32Array(await (await fetch(`/reference/${id}.f32`)).arrayBuffer());
    if (reference.length !== pixels * 3) throw new Error(`reference of ${id}: ${reference.length} floats`);
  } else {
    const side = sides[1];
    for (let sample = 0; sample < REFERENCE_SAMPLES; sample++) {
      side.tracer.render(side.gpu, { camera, sample: REFERENCE_START + sample });
      side.accumulator.add(side.tracer.output);
      if (sample % 64 === 63) {
        side.read(side.accumulator.radiance, 1, 1);
        await new Promise((resolve) => setTimeout(resolve));
      }
    }
    reference = rgbOf(side.read(side.accumulator.radiance));
    const bytes = new Uint8Array(reference.buffer);
    let binary = '';
    for (let i = 0; i < bytes.length; i += 1 << 15) binary += String.fromCharCode(...bytes.subarray(i, i + (1 << 15)));
    encoded = btoa(binary);
  }
  const tone = (x: number) => (Math.max(x * exposure, 0) / (1 + Math.max(x * exposure, 0))) ** (1 / 2.2);
  const toned = reference.map(tone);
  const kernel = [-3, -2, -1, 0, 1, 2, 3].map((x) => Math.exp((-x * x) / 2));
  const norm = kernel.reduce((sum, v) => sum + v, 0);
  const blur = (image: Float32Array) =>
    [
      [1, 0],
      [0, 1],
    ].reduce((from, [dx, dy]) => {
      const to = new Float32Array(from.length);
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          for (let k = -3; k <= 3; k++) {
            const u = Math.min(width - 1, Math.max(0, x + k * dx!));
            const v = Math.min(height - 1, Math.max(0, y + k * dy!));
            for (let c = 0; c < 3; c++) to[3 * (y * width + x) + c]! += (kernel[k + 3]! / norm) * from[3 * (v * width + u) + c]!;
          }
        }
      }
      return to;
    }, image);
  const blurred = blur(toned);
  const mse = (a: Float32Array, b: Float32Array) => a.reduce((sum, v, i) => sum + (v - b[i]!) ** 2, 0) / a.length;

  type Point = { time: number; samples: number; pixel: number; blur: number; shown: number };
  const record = async (side: Side): Promise<Point> => {
    const image = rgbOf(side.read(side.mean())).map(tone);
    const shown = rgbOf(side.read(side.denoiser.still(side.accumulator))).map(tone);
    return { time: side.time, samples: side.samples, pixel: mse(image, toned), blur: mse(blur(image), blurred), shown: mse(shown, toned) };
  };
  /** y of the curve at x, both axes logarithmic, on the segment around it or the nearest one. */
  const interpolate = (points: [number, number][], x: number) => {
    let i = 1;
    while (i < points.length - 1 && (points[i]![0] - x) * (points[0]![0] - x) > 0) i++;
    const [[x0, y0], [x1, y1]] = [points[i - 1]!, points[i]!];
    const t = x1 === x0 ? 0 : Math.log(x / x0) / Math.log(x1 / x0);
    return y0 * (y1 / y0) ** t;
  };

  // Warm up, so that no side pays for the first use of its pipelines.
  for (const side of sides) await frame(side, PER_FRAME);

  const [a, b] = sides as [Side, Side];
  const runs: { a: Point[]; b: Point[] }[] = [];
  for (let run = 0; run < repeats; run++) {
    for (const side of sides) {
      Object.assign(side, { time: 0, samples: 0 });
      side.accumulator.reset();
    }
    const points: [Point[], Point[]] = [[], []];
    // Each side records at every checkpoint of its own samples; B then goes on as long as A has been running.
    const next = (side: number) => CHECKPOINTS[points[side]!.length];
    for (;;) {
      const turn = next(0) !== undefined && (a.time <= b.time || next(1) === undefined) ? 0 : 1;
      const side = sides[turn];
      if (next(turn) === undefined) break;
      await frame(side, Math.min(PER_FRAME, next(turn)! - side.samples));
      if (side.samples === next(turn)) points[turn]!.push(await record(side));
    }
    runs.push({ a: points[0], b: points[1] });
  }

  const geometric = (values: number[]) => Math.exp(values.reduce((sum, v) => sum + Math.log(v), 0) / values.length);
  const levels = Object.fromEntries(
    LEVELS.map((level) => {
      const at = CHECKPOINTS.indexOf(level);
      const per = runs.map((run) => {
        const target = run.a[at]!;
        const to = (error: 'pixel' | 'blur') => interpolate(run.b.map((p) => [p[error], p.time]), target[error]) / target.time;
        const shown = interpolate(run.b.map((p) => [p.time, p.shown]), target.time) / target.shown;
        const shownTime = interpolate(run.b.map((p) => [p.shown, p.time]), target.shown) / target.time;
        return { time: to('pixel'), timeBlur: to('blur'), shown, shownTime };
      });
      const keys = ['time', 'timeBlur', 'shown', 'shownTime'] as const;
      return [`at${level}`, Object.fromEntries(keys.map((key) => [key, +geometric(per.map((r) => r[key])).toFixed(3)]))];
    }),
  );
  const perSample = (side: 'a' | 'b') => +geometric(runs.map((run) => run[side].at(-1)!.time / run[side].at(-1)!.samples)).toFixed(2);
  sides.forEach(({ context }) => context.gl.getExtension('WEBGL_lose_context')?.loseContext());
  return { scene: id, msPerSampleA: perSample('a'), msPerSampleB: perSample('b'), ...levels, reference: encoded as string | undefined };
}
