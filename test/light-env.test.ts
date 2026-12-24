import { describe, expect, test } from 'vitest';
import { createEnvironment, uploadEnvironment, type Environment } from '../src/light/environment';
import { shader } from '../src/shaders/compose';
import type { Vec3 } from '../src/types';
import { compute, gpuBuffer, gpuDevice } from './gpu';

const SUN_RADIUS = (0.2665 * Math.PI) / 180;
const W = 32;
const H = 16;
const SAMPLES = 1 << 18;
const SUN_DIR: Vec3 = [0.48, 0.6, -0.64];

type Map = { width: number; height: number; data: Float32Array };

const dim = (i: number) => 0.1 + ((i * 7919) % 97) / 100;
const brightMap: Map = { width: W, height: H, data: Float32Array.from({ length: W * H * 3 }, (_, i) => dim(i)) };
brightMap.data.set([3000, 2500, 2000], (5 * W + 20) * 3);
const black: Map = { width: 1, height: 1, data: new Float32Array(3) };

/** What a linear sampler reads: repeat in u, clamp in v. */
function lookup({ width, height, data }: Map, [x, y, z]: Vec3, channel: number): number {
  const px = (0.5 + Math.atan2(x, -z) / (2 * Math.PI)) * width - 0.5;
  const py = (Math.acos(y) / Math.PI) * height - 0.5;
  const fx = px - Math.floor(px);
  const fy = py - Math.floor(py);
  const texel = (i: number, j: number) =>
    data[(Math.min(Math.max(j, 0), height - 1) * width + ((i + width) % width)) * 3 + channel]!;
  const row = (j: number) => texel(Math.floor(px), j) * (1 - fx) + texel(Math.floor(px) + 1, j) * fx;
  return row(Math.floor(py)) * (1 - fy) + row(Math.floor(py) + 1) * fy;
}

/** Equal solid angle grid: rows uniform in cos(theta), the pole axis being +Y. */
function grid(rows: number, columns: number): Vec3[] {
  return Array.from({ length: rows * columns }, (_, n) => {
    const y = 1 - (2 * (Math.floor(n / columns) + 0.5)) / rows;
    const phi = (((n % columns) + 0.5) / columns) * 2 * Math.PI;
    return [Math.sqrt(1 - y * y) * Math.sin(phi), y, -Math.sqrt(1 - y * y) * Math.cos(phi)];
  });
}

const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const inSun = (d: Vec3) => dot(d, SUN_DIR) > Math.cos(SUN_RADIUS);

function sunCone(steps: number): Vec3[] {
  const t: Vec3 = [0.8, 0, 0.6];
  const b: Vec3 = [-0.36, 0.8, 0.48];
  return Array.from({ length: steps * steps }, (_, n) => {
    const cos = 1 - ((Math.floor(n / steps) + 0.5) / steps) * (1 - Math.cos(SUN_RADIUS));
    const sin = Math.sqrt(1 - cos * cos);
    const phi = (((n % steps) + 0.5) / steps) * 2 * Math.PI;
    const at = (k: 0 | 1 | 2) => SUN_DIR[k] * cos + (t[k] * Math.cos(phi) + b[k] * Math.sin(phi)) * sin;
    return [at(0), at(1), at(2)];
  });
}

/** Bindings 6 to 8, and the cumulated weights for the shaders that sample. */
function bindings({ resources }: Environment, withAlias: boolean): Record<number, GPUBindingResource> {
  const used: Record<number, GPUBindingResource> = { 6: resources[6], 7: resources[7], 8: resources[8] };
  if (withAlias) used[9] = resources[9];
  return used;
}

/** env_radiance and env_pdf along each direction. */
async function query(env: Environment, directions: Vec3[]) {
  const code = `${shader('env')}
    @group(1) @binding(0) var<storage> dirs: array<vec4f>;
    @group(3) @binding(0) var<storage, read_write> out: array<vec4f>;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
      if (id.x >= arrayLength(&dirs)) { return; }
      let d = dirs[id.x].xyz;
      out[id.x] = vec4f(env_radiance(d), env_pdf(d));
    }`;
  const bytes = await compute({
    code,
    outputBytes: directions.length * 16,
    workgroups: [Math.ceil(directions.length / 64)],
    resources: {
      0: bindings(env, false),
      1: { 0: { buffer: await gpuBuffer(new Float32Array(directions.flatMap((d) => [...d, 0]))) } },
    },
  });
  const f = new Float32Array(bytes);
  return directions.map((_, n) => ({ radiance: [f[n * 4]!, f[n * 4 + 1]!, f[n * 4 + 2]!] as Vec3, pdf: f[n * 4 + 3]! }));
}

function random(): Float32Array {
  let state = 99;
  return Float32Array.from({ length: SAMPLES * 4 }, () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state >>> 8) / 2 ** 24;
  });
}

/** env_sample of each group of 4 numbers (the fourth unused). */
async function sample(env: Environment, u = random()) {
  const code = `${shader('env')}
    @group(1) @binding(0) var<storage> u: array<vec4f>;
    @group(3) @binding(0) var<storage, read_write> out: array<EnvSample>;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
      out[id.x] = env_sample(u[id.x].xyz);
    }`;
  const bytes = await compute({
    code,
    outputBytes: SAMPLES * 32,
    workgroups: [SAMPLES / 64],
    resources: { 0: bindings(env, true), 1: { 0: { buffer: await gpuBuffer(u) } } },
  });
  const f = new Float32Array(bytes);
  return Array.from({ length: SAMPLES }, (_, n) => ({
    dir: [f[n * 8]!, f[n * 8 + 1]!, f[n * 8 + 2]!] as Vec3,
    pdf: f[n * 8 + 3]!,
    radiance: [f[n * 8 + 4]!, f[n * 8 + 5]!, f[n * 8 + 6]!] as Vec3,
  }));
}

const upload = async (map: Map, sunRadiance: Vec3 = [0, 0, 0], sunDirection = SUN_DIR, turns = 0, intensity = 1) =>
  uploadEnvironment(await gpuDevice(), map, { direction: sunDirection, radiance: sunRadiance }, turns, intensity);

const NORMAL: Vec3 = [0.6, 0.8, 0];
const SUN: Vec3 = [60000, 50000, 40000];
const cases = [
  { name: 'one very bright texel', map: brightMap, sun: [0, 0, 0] as Vec3 },
  { name: 'bright texel and sun', map: brightMap, sun: SUN },
];

/** Integral over the sphere of f, the sun cone being integrated on its own. */
async function integrate(env: Environment, sunOn: boolean, f: (d: Vec3, radiance: Vec3, pdf: number) => number[]) {
  const sphere = grid(2048, 1024);
  const cone = sunOn ? sunCone(64) : [];
  const directions = [...sphere, ...cone];
  const values = await query(env, directions);
  const cell = (4 * Math.PI) / sphere.length;
  const coneCell = (2 * Math.PI * (1 - Math.cos(SUN_RADIUS))) / cone.length;
  const total: number[] = [];
  values.forEach(({ radiance, pdf }, n) => {
    const fromCone = n >= sphere.length;
    if (!fromCone && sunOn && inSun(directions[n]!)) return;
    f(directions[n]!, radiance, pdf).forEach((v, k) => (total[k] = (total[k] ?? 0) + v * (fromCone ? coneCell : cell)));
  });
  return total;
}

describe('env.wgsl', () => {
  test.each(cases)('$name: env_pdf integrates to 1', async ({ map, sun }) => {
    const [total] = await integrate(await upload(map, sun), sun[0] > 0, (_, __, pdf) => [pdf]);
    expect(total).toBeCloseTo(1, 2);
  });

  test.each(cases)('$name: env_sample agrees with env_pdf and env_radiance', async ({ map, sun }) => {
    const env = await upload(map, sun);
    const samples = (await sample(env)).slice(0, 4096);
    const again = await query(env, samples.map((s) => s.dir));
    // A direction on a texel edge may round to the neighbour.
    const wrong = samples.filter((s, n) => Math.abs(again[n]!.pdf / s.pdf - 1) > 1e-3 || Math.abs(again[n]!.radiance[0] / s.radiance[0] - 1) > 1e-2);
    expect(wrong.length).toBeLessThan(5);
  });

  // What env_pdf leaves out is BSDF sampling's share, added here by brute force.
  test.each(cases)('$name: light samples plus the part left out add up to the brute force integral', async ({ map, sun }) => {
    const irradiance = [0, 0, 0];
    const env = await upload(map, sun);
    for (const s of await sample(env)) {
      if (s.pdf === 0) continue;
      const cos = Math.max(dot(s.dir, NORMAL), 0);
      s.radiance.forEach((c, k) => (irradiance[k]! += (c * cos) / s.pdf / SAMPLES));
    }
    const expected = [0, 0, 0];
    const sphere = grid(1024, 2048);
    const pdfs = await query(env, sphere);
    sphere.forEach((d, n) => {
      const cos = Math.max(dot(d, NORMAL), 0);
      for (let k = 0; k < 3; k++) {
        const part = (lookup(map, d, k) * cos * 4 * Math.PI) / sphere.length;
        expected[k]! += part;
        if (pdfs[n]!.pdf === 0) irradiance[k]! += part;
      }
    });
    const coneIntegral = dot(SUN_DIR, NORMAL) * Math.PI * Math.sin(SUN_RADIUS) ** 2;
    irradiance.forEach((value, k) => expect(value / (expected[k]! + sun[k]! * coneIntegral)).toBeCloseTo(1, 2));
  });

  test.each(cases)('$name: sampled directions follow env_pdf', async ({ map, sun }) => {
    const bin = ([x, y, z]: Vec3) =>
      Math.min(Math.floor(((1 - y) / 2) * 8), 7) * 16 + Math.min(Math.floor((0.5 + Math.atan2(x, -z) / (2 * Math.PI)) * 16), 15);
    const env = await upload(map, sun);
    const expected = await integrate(env, sun[0] > 0, (d, _, pdf) => {
      const row = new Array<number>(128).fill(0);
      row[bin(d)] = pdf;
      return row;
    });
    const counts = new Array<number>(128).fill(0);
    for (const s of await sample(env)) counts[bin(s.dir)]! += 1 / SAMPLES;
    counts.forEach((share, i) => expect(Math.abs(share - expected[i]!)).toBeLessThan(5e-3));
  });

  test('constant: uniform pdf and irradiance pi L', async () => {
    const env = await createEnvironment(await gpuDevice(), { kind: 'constant', radiance: [0.5, 1, 2] });
    for (const { radiance, pdf } of await query(env, grid(8, 8))) {
      expect(radiance).toEqual([0.5, 1, 2]);
      expect(pdf).toBeCloseTo(1 / (4 * Math.PI), 6);
    }
    let irradiance = 0;
    for (const s of await sample(env)) irradiance += (s.radiance[2] * Math.max(dot(s.dir, NORMAL), 0)) / s.pdf / SAMPLES;
    expect(irradiance / (2 * Math.PI)).toBeCloseTo(1, 2);
  });

  // MIS compensation: what is no brighter than the mean is left to BSDF sampling.
  test('light samples go only to what is brighter than the mean of the map', async () => {
    const env = await upload(brightMap);
    const bright = grid(64, 64).filter((d) => d[1] < -0.3);
    expect((await query(env, bright)).filter((s) => s.pdf !== 0)).toEqual([]);
  });

  // Stratified numbers must give stratified directions, which a table that jumps between texels does not.
  test('light samples move down the map as their second number grows', async () => {
    const u = new Float32Array(SAMPLES * 4);
    for (let n = 0; n < 1024; n++) u.set([0.3, (n + 0.5) / 1024, 0.9], 4 * n);
    const heights = (await sample(await upload(brightMap), u)).slice(0, 1024).map((s) => s.dir[1]);
    expect(heights.filter((y, n) => n > 0 && y > heights[n - 1]! + 1e-6)).toEqual([]);
    const sky = await createEnvironment(await gpuDevice(), { kind: 'constant', radiance: [1, 1, 1] });
    const ys = (await sample(sky, u)).slice(0, 1024).map((s) => s.dir[1]);
    ys.forEach((y, n) => expect(y).toBeCloseTo(1 - (2 * (n + 0.5)) / 1024, 3));
  });

  // BSDF sampling finds the sky but hardly ever the sun: light samples favour the sun beyond its share of the power.
  test('a sun as powerful as the sky gets three light samples in four', async () => {
    const chord2 = 4 * Math.sin(SUN_RADIUS / 2) ** 2;
    const constant: Map = { width: 1, height: 1, data: new Float32Array([1, 1, 1]) };
    const sun = 4 / chord2;
    const samples = await sample(await upload(constant, [sun, sun, sun]));
    expect(samples.filter((s) => inSun(s.dir)).length / SAMPLES).toBeCloseTo(0.75, 2);
  });

  test('a black environment gives zero pdfs, not NaN', async () => {
    const env = await upload(black);
    for (const s of (await sample(env)).slice(0, 64)) expect([s.pdf, ...s.radiance]).toEqual([0, 0, 0, 0]);
  });

  test('a sun overhead gives L pi sin^2(radius)', async () => {
    let irradiance = 0;
    for (const s of await sample(await upload(black, SUN, [0, 1, 0]))) irradiance += (s.radiance[0] * s.dir[1]) / s.pdf / SAMPLES;
    expect(irradiance / (SUN[0] * Math.PI * Math.sin(SUN_RADIUS) ** 2)).toBeCloseTo(1, 3);
  });

  test('rotation turns the map from -Z towards +X, intensity scales it', async () => {
    const data = new Float32Array(4 * 1 * 3);
    // Column 2 of 4 is centred on phi = pi/4.
    data.set([1, 1, 1], 2 * 3);
    const env = await upload({ width: 4, height: 1, data }, [0, 0, 0], SUN_DIR, 0.25, 3);
    const along = (phi: number): Vec3 => [Math.sin(phi), 0, -Math.cos(phi)];
    const [lit, dark] = await query(env, [along(0.75 * Math.PI), along(0.25 * Math.PI)]);
    expect(lit!.radiance[0]).toBeCloseTo(3, 4);
    expect(dark!.radiance[0]).toBeCloseTo(0, 4);
  });

  test('values beyond the range of rgba16float keep their energy', async () => {
    const data = new Float32Array([200000, 1000, 1]);
    const [{ radiance }] = (await query(await upload({ width: 1, height: 1, data }), [[0, 0, -1]])) as [{ radiance: Vec3; pdf: number }];
    radiance.forEach((c, k) => expect(c / data[k]!).toBeCloseTo(1, 2));
  });
});
