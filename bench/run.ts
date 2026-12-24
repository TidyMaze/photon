// bun bench/run.ts smoke|full [scene...] ; every measure is appended to a JSONL file, a second run skips what is there.
import { chromium, type Browser, type Page } from '@playwright/test';
import { spawn, execFileSync } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { PNG } from 'pngjs';
import { createServer } from 'vite';
import { blur, meanLuminance, median, relMse, slope, timeToError } from './src/metrics';
import { assertSameSources, sourceHash } from './src/sources';
import type { SceneMeta } from './web/common';

const ROOT = resolve(import.meta.dirname, '..');
const OUT = join(ROOT, 'bench/out');
const BLENDER = '/Applications/Blender.app/Contents/MacOS/Blender';
const SCENES = ['cornell', 'materiaux', 'nature-morte', 'exterieur'];
// `photon` is the mean of independent pixels, what its denoiser takes. `photon-shared` is what a still camera shows.
const VARIANTS = ['photon', 'photon-shared', 'photon-batched', 'three-wavefront', 'three-megakernel', 'cycles-metalrt'] as const;
type Variant = (typeof VARIANTS)[number];
// The variants of an engine draw the same samples (equal errors in the smoke run): the error is measured once.
const ERRORS_OF: Record<Variant, Variant> = {
  photon: 'photon',
  'photon-shared': 'photon-shared',
  'photon-batched': 'photon',
  'three-wavefront': 'three-wavefront',
  'three-megakernel': 'three-wavefront',
  // Without hardware ray tracing, Cycles was 1.9 to 5 times slower on the four scenes: not measured again.
  'cycles-metalrt': 'cycles-metalrt',
};

const mode = process.argv[2] === 'full' ? 'full' : 'smoke';
const PLAN = {
  smoke: { width: 640, height: 360, repeats: 1, seconds: 2, samples: [4, 16, 64], reference: 256, cyclesTiming: [16, 528] },
  full: { width: 1280, height: 720, repeats: 3, seconds: 5, samples: [4, 16, 64], reference: 1024, cyclesTiming: [64, 320] },
}[mode];
// The BVH builder is compiled from crates/, so its build counts too.
const currentSources = () => sourceHash([join(ROOT, 'src'), join(ROOT, 'crates/photon-bvh/pkg')]);
const SOURCES = currentSources();
function assertUnchanged(): void {
  if (currentSources() !== SOURCES) throw new Error('Photon changed during the run: nothing more is recorded');
}
const scenes = process.argv.length > 3 ? process.argv.slice(3) : SCENES;
const LOG = join(OUT, `${mode}.jsonl`);

interface Scene {
  meta: SceneMeta;
  triangles: number;
  materials: unknown[];
}

const machine = () => ({
  at: new Date().toISOString(),
  uptime: execFileSync('uptime', { encoding: 'utf8' }).trim(),
  therm: execFileSync('pmset', ['-g', 'therm'], { encoding: 'utf8' }).trim(),
});

const records = (): any[] =>
  existsSync(LOG) ? readFileSync(LOG, 'utf8').split('\n').filter(Boolean).map((line) => JSON.parse(line)) : [];

/** Runs `measure` unless its key is already in the log. */
async function once(key: string, measure: () => Promise<object>): Promise<void> {
  if (records().some((record) => record.key === key)) return;
  assertUnchanged();
  const before = machine();
  const result = await measure();
  assertUnchanged();
  appendFileSync(LOG, `${JSON.stringify({ key, sources: SOURCES, ...result, before, after: machine() })}\n`);
  console.log(key, JSON.stringify(result));
}

const imagePath = (scene: string, variant: string, name: string) => join(OUT, mode, scene, `${variant}-${name}.f32`);
const readImage = (path: string) => new Float32Array(new Uint8Array(readFileSync(path)).buffer);

async function withPage<T>(base: string, run: (page: Page, errors: string[]) => Promise<T>): Promise<T> {
  // The same installed Chrome, headless, with no flag of our own, for both web engines.
  const browser: Browser = await chromium.launch({ channel: 'chrome' });
  try {
    const page = await browser.newPage();
    const errors: string[] = [];
    page.on('pageerror', (error) => errors.push(error.message));
    page.on('console', (message) => {
      if (message.type() === 'error' && !message.text().includes('404')) errors.push(message.text());
    });
    await page.goto(`${base}/assets/CREDITS.md`);
    const result = await run(page, errors);
    if (errors.length) throw new Error(errors.slice(0, 5).join('\n'));
    return result;
  } finally {
    await browser.close();
  }
}

async function exportScene(base: string, id: string): Promise<Scene> {
  const glb = join(OUT, 'scenes', `${id}.glb`);
  const json = join(OUT, 'scenes', `${id}.json`);
  if (!existsSync(json) || JSON.parse(readFileSync(json, 'utf8')).sources !== SOURCES) {
    const { glb: bytes, ...scene } = await withPage(base, (page) =>
      page.evaluate(async (scene) => (await import('/bench/web/export.ts' as string)).exportScene(scene), id),
    );
    writeFileSync(glb, Buffer.from(bytes, 'base64'));
    writeFileSync(json, JSON.stringify({ ...scene, sources: SOURCES }));
  }
  return JSON.parse(readFileSync(json, 'utf8'));
}

function webLoad(page: Page, id: string, variant: Variant, scene: Scene) {
  const module = variant.startsWith('photon') ? '/bench/web/photon.ts' : '/bench/web/three.ts';
  const config = {
    glb: `/bench/out/scenes/${id}.glb`,
    meta: scene.meta,
    width: PLAN.width,
    height: PLAN.height,
    megakernel: variant === 'three-megakernel',
    samplesPerDispatch: variant === 'photon-batched' ? 4 : 1,
    shared: variant === 'photon-shared',
  };
  return page.evaluate(
    async ([module, config]) => {
      const engine = await (await import(module as string)).load(config);
      (window as any).engine = engine;
      return engine.load as { totalMs: number; bvhMs: number };
    },
    [module, config] as const,
  );
}

async function cycles(id: string, variant: Variant, scene: Scene, job: object) {
  const base = join(OUT, mode, id, variant);
  const config = {
    glb: join(OUT, 'scenes', `${id}.glb`),
    root: join(ROOT, 'public'),
    meta: scene.meta,
    materials: scene.materials,
    width: PLAN.width,
    height: PLAN.height,
    maxBounces: 12,
    metalrt: true,
    result: `${base}.result.json`,
    ...job,
  };
  writeFileSync(`${base}.job.json`, JSON.stringify(config));
  await new Promise<void>((done, fail) => {
    const child = spawn(BLENDER, ['-b', '--factory-startup', '--python-exit-code', '1', '-P', join(ROOT, 'bench/cycles.py'), '--', `${base}.job.json`]);
    let log = '';
    child.stdout.on('data', (chunk) => (log += chunk));
    child.stderr.on('data', (chunk) => (log += chunk));
    child.on('close', (code) => {
      writeFileSync(`${base}.log`, log);
      if (code === 0) done();
      else fail(new Error(`Blender ${code}: ${log.slice(-2000)}`));
    });
  });
  return JSON.parse(readFileSync(config.result, 'utf8'));
}

async function perf(base: string, id: string, variant: Variant, repeat: number, scene: Scene) {
  await once(`perf ${id} ${variant} ${repeat}`, async () => {
    if (variant.startsWith('cycles')) {
      const result = await cycles(id, variant, scene, { timeSamples: PLAN.cyclesTiming });
      const [a, b] = result.timings;
      if (b.ms <= a.ms) throw new Error(`Cycles: ${b.samples} samples took ${b.ms} ms, ${a.samples} took ${a.ms} ms`);
      return {
        msPerSample: slope(a, b),
        coldMs: result.loadMs,
        warmMs: result.warmLoadMs,
        timings: result.timings,
        devices: result.devices,
        metalrt: result.metalrt,
      };
    }
    return withPage(base, async (page) => {
      const cold = await webLoad(page, id, variant, scene);
      await page.reload();
      const warm = await webLoad(page, id, variant, scene);
      const timed = await page.evaluate((seconds) => (window as any).engine.time(seconds), PLAN.seconds);
      return { ...timed, coldMs: cold.totalMs, warmMs: warm.totalMs, bvhMs: cold.bvhMs };
    });
  });
}

async function quality(base: string, id: string, variant: Variant, scene: Scene) {
  const shots = [...PLAN.samples.map((samples) => ({ samples, name: String(samples) })), { samples: PLAN.reference, name: 'reference' }];
  await once(`quality ${id} ${variant}`, async () => {
    if (variant.startsWith('cycles')) {
      const renders = shots.map(({ samples, name }) => ({
        samples,
        seed: name === 'reference' ? 1 : 0,
        out: imagePath(id, variant, name),
      }));
      await cycles(id, variant, scene, { renders });
    } else {
      await withPage(base, async (page) => {
        await webLoad(page, id, variant, scene);
        for (const { samples, name } of shots) {
          const data = await page.evaluate(
            ([samples, reference]) => (window as any).engine.render(samples, reference) as Promise<string>,
            [samples, name === 'reference'] as const,
          );
          writeFileSync(imagePath(id, variant, name), Buffer.from(data, 'base64'));
        }
      });
    }
    const reference = readImage(imagePath(id, variant, 'reference'));
    return {
      meanLuminance: meanLuminance(reference),
      errors: PLAN.samples.map((samples) => {
        const image = readImage(imagePath(id, variant, String(samples)));
        const blurred = (of: Float32Array) => blur(of, PLAN.width, PLAN.height);
        return {
          samples,
          relMse: relMse(image, reference),
          trimmed: relMse(image, reference, 0.001),
          blurred: relMse(blurred(image), blurred(reference)),
        };
      }),
    };
  });
}

/** The three references side by side with the same exposure and the sRGB curve: Photon, three, Cycles. */
function sideBySide(id: string, scene: Scene, columns: Variant[]) {
  const png = new PNG({ width: PLAN.width * columns.length, height: PLAN.height });
  const gain = 2 ** scene.meta.camera.exposure;
  columns.forEach((variant, column) => {
    const image = readImage(imagePath(id, variant, 'reference'));
    for (let y = 0; y < PLAN.height; y++) {
      for (let x = 0; x < PLAN.width; x++) {
        const at = (y * png.width + column * PLAN.width + x) * 4;
        for (let c = 0; c < 3; c++) {
          const linear = Math.min(1, image[(y * PLAN.width + x) * 3 + c]! * gain);
          png.data[at + c] = 255 * (linear <= 0.0031308 ? 12.92 * linear : 1.055 * linear ** (1 / 2.4) - 0.055);
        }
        png.data[at + 3] = 255;
      }
    }
  });
  writeFileSync(join(OUT, `${mode}-${id}.png`), PNG.sync.write(png));
}

const spread = (values: number[]) => ({ median: median(values), min: Math.min(...values), max: Math.max(...values) });

type Metric = 'relMse' | 'trimmed' | 'blurred';
const each = <T>(of: (metric: Metric) => T) => ({ relMse: of('relMse'), trimmed: of('trimmed'), blurred: of('blurred') });

/** Medians, time to a common error and efficiency, from the log alone. */
// They go wherever the numbers go.
const CAVEATS = [
  'Texture filtering: Photon picks a mip level from the ray footprint (0.0049 against 0.0060 of relMSE without it at 16 spp on exterieur, nothing clear elsewhere); three-gpu-pathtracer 0.0.31 reads level 0 bilinearly; Cycles has a texture cache on but generates no mip files by default, so it should read the full image (from its settings, not measured).',
  'Fresnel: three-gpu-pathtracer uses the Schlick approximation of the glTF specification, Photon and Cycles the exact dielectric one; glossy dark surfaces seen at 50 to 70 degrees are up to 13 % darker in three-gpu-pathtracer (nature-morte table).',
  'Each error is against the same engine own reference: a difference of shading model is neither rewarded nor punished.',
  'Pixel filter: a gaussian of sigma 0.5 pixel in all three. Photon draws one offset per sample for the whole image, three and Cycles one per pixel. photon-shared gives each sample to every pixel the filter reaches, so its noise is shared between neighbours: against engines of one sample per pixel, `relMse` favours it, `blurred` (after a gaussian of 1 pixel) is the fairer column.',
];

function summarize() {
  const all = records();
  const complete = SCENES.filter((id) => VARIANTS.every((variant) => all.some((r) => r.key === `quality ${id} ${ERRORS_OF[variant]}`)));
  const summary = complete.map((id) => {
    const rows = VARIANTS.map((variant) => {
      const perfs = all.filter((r) => r.key.startsWith(`perf ${id} ${variant} `));
      const quality = all.find((r) => r.key === `quality ${id} ${ERRORS_OF[variant]}`);
      const msPerSample = median(perfs.map((r) => r.msPerSample));
      const curve = (metric: Metric) =>
        quality.errors.map((e: any) => ({ ms: e.samples * msPerSample, error: e[metric] }));
      return {
        variant,
        msPerSample: spread(perfs.map((r) => r.msPerSample)),
        coldMs: spread(perfs.map((r) => r.coldMs)),
        warmMs: spread(perfs.map((r) => r.warmMs)),
        bvhMs: perfs[0].bvhMs === undefined ? null : spread(perfs.map((r) => r.bvhMs)),
        meanLuminance: quality.meanLuminance,
        errors: quality.errors,
        curve,
      };
    });
    // The error every engine reaches at its highest sample count.
    const target = (metric: Metric) => Math.max(...rows.map((row) => row.errors.at(-1)[metric]));
    return {
      scene: id,
      triangles: (JSON.parse(readFileSync(join(OUT, 'scenes', `${id}.json`), 'utf8')) as Scene).triangles,
      target: each(target),
      rows: rows.map(({ curve, ...row }) => ({
        ...row,
        msToTarget: each((metric) => timeToError(curve(metric), target(metric))),
        // At 64 samples.
        efficiency: each((metric) => 1 / (curve(metric)[2].error * curve(metric)[2].ms * 1e-3)),
      })),
    };
  });
  const file = join(OUT, '..', mode === 'full' ? 'results.json' : 'out/smoke-results.json');
  writeFileSync(file, JSON.stringify({ plan: PLAN, caveats: CAVEATS, summary, raw: all }, null, 1));
  console.log(JSON.stringify(summary, (key, value) => (key === 'errors' ? undefined : value)));
}

assertSameSources(records(), SOURCES);
const server = await createServer({
  configFile: false,
  root: ROOT,
  // Its own cache: a running dev server must never see it change.
  cacheDir: join(ROOT, 'bench/node_modules/.vite'),
  server: { port: 20_000 + Math.floor(Math.random() * 40_000), hmr: false, watch: null },
  worker: { format: 'es' },
  optimizeDeps: { entries: ['bench/web/*.ts'] },
  logLevel: 'error',
});
const awake = spawn('caffeinate', ['-i', '-w', String(process.pid)], { stdio: 'ignore' });
try {
  await server.listen();
  const base = `http://localhost:${server.config.server.port}`;
  mkdirSync(join(OUT, 'scenes'), { recursive: true });
  const sceneData: Record<string, Scene> = {};
  for (const id of scenes) {
    mkdirSync(join(OUT, mode, id), { recursive: true });
    sceneData[id] = await exportScene(base, id);
    console.log(id, sceneData[id]!.triangles, 'triangles');
  }
  // Scene by scene, so that each one is complete early. Within a scene the engines are interleaved.
  for (const id of scenes) {
    for (let repeat = 0; repeat < PLAN.repeats; repeat++) {
      for (const variant of VARIANTS) await perf(base, id, variant, repeat, sceneData[id]!);
    }
    for (const variant of new Set(Object.values(ERRORS_OF))) await quality(base, id, variant, sceneData[id]!);
    sideBySide(id, sceneData[id]!, ['photon', 'three-wavefront', 'cycles-metalrt']);
  }
  summarize();
} finally {
  await server.close();
  awake.kill();
}
