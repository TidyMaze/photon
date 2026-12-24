// A/B of the WebGL2 tracer's GPU time per sample in headless Chrome, a reference checkout against this one, interleaved.
//   bun scripts/bench-gl.ts [--ref <checkout>] [--scenes cornell,exterieur] [--pairs 30] [--batch 8]
//                           [--regen 1]: samples per draw of B (of both without --ref)
//                           [--edits file.ts]: default export of [from, to] applied to the composed GLSL of B
// Without --ref this is the A/A control.
import { mkdtempSync, rmSync } from 'node:fs';
import { loadavg, tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { chromium } from '@playwright/test';
import { createServer } from 'vite';

const { values } = parseArgs({
  options: {
    ref: { type: 'string' },
    scenes: { type: 'string', default: 'cornell,materiaux,nature-morte,exterieur' },
    pairs: { type: 'string', default: '30' },
    batch: { type: 'string', default: '8' },
    regen: { type: 'string', default: '1' },
    edits: { type: 'string' },
  },
});

const root = resolve(import.meta.dirname, '..');
const edits: [string, string][] = values.edits ? (await import(resolve(values.edits))).default : [];
const cacheDir = mkdtempSync(join(tmpdir(), 'photon-bench-gl-'));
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
const browser = await chromium.launch({ channel: 'chrome' });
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
      batch: Number(values.batch),
      regen: Number(values.regen),
      edits,
      roots: [values.ref ? `/@fs${resolve(values.ref)}` : '', ''],
    });
    console.log(JSON.stringify({ ...result, load: Math.round(loadavg()[0]!) }));
  }
} finally {
  await browser.close();
  await server.close();
  rmSync(cacheDir, { recursive: true, force: true });
}

type Request = { scene: string; pairs: number; batch: number; regen: number; edits: [string, string][]; roots: string[] };

async function measure({ scene: id, pairs, batch, regen, edits, roots }: Request) {
  const [width, height, warmup] = [960, 720, 3];
  const load = (path: string) => import(path);
  const sides: { render(): number; read(): Float32Array; gl: WebGL2RenderingContext; times: number[] }[] = [];
  for (const [index, root] of roots.entries()) {
    const [{ demos }, { createGl }, { createGlScene }, { compileTracer, GlTracer }, { GlAccumulator }, { cameraUniform }] =
      (await Promise.all(
        ['scene/demos', 'gl/context', 'gl/scene', 'gl/tracer', 'gl/accumulator', 'render/camera'].map((m) => load(`${root}/src/${m}.ts`)),
      )) as any[];
    const context = createGl(document.createElement('canvas'));
    const gl: WebGL2RenderingContext = context.gl;
    if (index === 1) {
      const source = gl.shaderSource.bind(gl);
      gl.shaderSource = (shader, code) => {
        if (code.includes('bvh_hit_children')) {
          for (const [from, to] of edits) {
            if (!code.includes(from)) throw new Error(`Nothing matches ${from}`);
            code = code.replace(from, () => to);
          }
        }
        source(shader, code);
      };
    }
    const program = await compileTracer(context);
    const data = await demos.find((demo: any) => demo.id === id).load();
    const scene = await createGlScene(context, data);
    const tracer = new GlTracer(context, program, width, height);
    const mean = await GlAccumulator.create(context, width, height);
    const camera = cameraUniform(data.camera, width, height);
    const framebuffer = gl.createFramebuffer();
    const pixel = new Float32Array(4);
    // Waits until the GPU has drawn everything asked so far.
    const finish = () => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, mean.radiance.texture, 0);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, pixel);
    };
    // Without a reference both sides are this checkout: the same draws, so that only the edits differ.
    const perDraw = index === 1 || !roots[0] ? regen : 1;
    const render = () => {
      const start = performance.now();
      for (let done = 0; done < batch; done += perDraw) {
        const count = Math.min(perDraw, batch - done);
        tracer.render(scene, { camera, sample: mean.samples, samples: count });
        mean.add(tracer.output, count);
      }
      finish();
      return (performance.now() - start) / batch;
    };
    const read = () => {
      finish();
      const pixels = new Float32Array(width * height * 4);
      gl.readPixels(0, 0, width, height, gl.RGBA, gl.FLOAT, pixels);
      return pixels;
    };
    sides.push({ render, read, gl, times: [] as number[] });
  }

  for (let pair = 0; pair < warmup + pairs; pair++) {
    // ABBA, so that whatever the first batch of a pair pays is shared.
    for (const index of pair % 2 ? [1, 0] : [0, 1]) {
      const time = sides[index]!.render();
      if (pair >= warmup) sides[index]!.times.push(time);
    }
    // Lets the page breathe: a task that holds the GPU too long is stopped.
    await new Promise((resolve) => setTimeout(resolve));
  }

  const [a, b] = [sides[0]!.read(), sides[1]!.read()];
  const means = [a, b].map((data) => data.reduce((sum, v, i) => (i % 4 === 3 ? sum : sum + v), 0) / (width * height * 3));
  let squares = 0;
  let different = 0;
  for (let i = 0; i < a.length; i++) {
    if (i % 4 === 3) continue;
    squares += (a[i]! / (1 + a[i]!) - b[i]! / (1 + b[i]!)) ** 2;
    if (Math.abs(a[i]! - b[i]!) > 1e-3 * Math.max(1, Math.abs(a[i]!))) different++;
  }
  const sorted = (values: number[]) => [...values].sort((x, y) => x - y);
  const ratios = sorted(sides[1]!.times.map((time, i) => time / sides[0]!.times[i]!));
  // 95 % interval of the median from the order statistics.
  const spread = 0.98 * Math.sqrt(pairs);
  const at = (rank: number) => +ratios[Math.max(0, Math.min(pairs - 1, Math.round(rank)))]!.toFixed(3);
  const median = (values: number[]) => +sorted(values)[values.length >> 1]!.toFixed(2);
  const errors = sides.map(({ gl }) => gl.getError());
  sides.forEach(({ gl }) => gl.getExtension('WEBGL_lose_context')?.loseContext());
  return {
    scene: id,
    ratio: at((pairs - 1) / 2),
    ci95: [at((pairs - 1) / 2 - spread), at((pairs - 1) / 2 + spread)],
    msA: median(sides[0]!.times),
    msB: median(sides[1]!.times),
    meanDiff: +(means[1]! / means[0]! - 1).toExponential(2),
    differing: +(different / (width * height * 3)).toFixed(4),
    rmse: +Math.sqrt(squares / (width * height * 3)).toExponential(2),
    errors,
  };
}
