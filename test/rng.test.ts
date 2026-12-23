import { describe, expect, test } from 'vitest';
import { shader } from '../src/shaders/compose';
import { compute } from './gpu';

const SAMPLES = 1024;
const PIXELS = 64;
/** Columns of one draw: rand2, a second rand2, rand3, rand1. */
const STRIDE = 8;

async function draw(): Promise<(pixel: number, sample: number, column: number) => number> {
  const code = `${shader('rng')}
    @group(3) @binding(0) var<storage, read_write> out: array<f32>;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
      rng_init(vec2u(id.y % 8u, id.y / 8u), id.x);
      let a = rand2();
      let b = rand2();
      let c = rand3();
      let d = rand1();
      let base = (id.y * ${SAMPLES}u + id.x) * ${STRIDE}u;
      var values = array<f32, ${STRIDE}>(a.x, a.y, b.x, b.y, c.x, c.y, c.z, d);
      for (var i = 0u; i < ${STRIDE}u; i++) { out[base + i] = values[i]; }
    }`;
  const bytes = await compute({ code, outputBytes: PIXELS * SAMPLES * STRIDE * 4, workgroups: [SAMPLES / 64, PIXELS] });
  const values = new Float32Array(bytes);
  return (pixel, sample, column) => values[(pixel * SAMPLES + sample) * STRIDE + column]!;
}

const drawn = draw();

function correlation(a: number[], b: number[]): number {
  const mean = (v: number[]) => v.reduce((s, x) => s + x, 0) / v.length;
  const [ma, mb] = [mean(a), mean(b)];
  const covariance = mean(a.map((x, i) => (x - ma) * (b[i]! - mb)));
  return covariance / Math.sqrt(mean(a.map((x) => (x - ma) ** 2)) * mean(b.map((x) => (x - mb) ** 2)));
}

/** Largest deviation from one point per cell over every 2^a x 2^(k-a) partition. */
function worstOccupancy(points: [number, number][], k: number): number {
  let worst = 0;
  for (let a = 0; a <= k; a++) {
    const cells = new Array<number>(1 << k).fill(0);
    for (const [x, y] of points) cells[Math.floor(x * 2 ** a) * 2 ** (k - a) + Math.floor(y * 2 ** (k - a))]!++;
    worst = Math.max(worst, ...cells.map((n) => Math.abs(n - 1)));
  }
  return worst;
}

describe('rng.wgsl', () => {
  test('every value is in [0, 1)', async () => {
    const at = await drawn;
    let min = 1;
    let max = 0;
    for (let p = 0; p < PIXELS; p++)
      for (let s = 0; s < SAMPLES; s++)
        for (let c = 0; c < STRIDE; c++) {
          min = Math.min(min, at(p, s, c));
          max = Math.max(max, at(p, s, c));
        }
    expect(min).toBeGreaterThanOrEqual(0);
    expect(max).toBeLessThan(1);
    expect(max).toBeGreaterThan(0.99);
  });

  test('the first 2^k points of every pair stratify every elementary interval', async () => {
    const at = await drawn;
    for (const pixel of [0, 17, 63])
      for (const column of [0, 2, 4])
        for (let k = 1; k <= 10; k++) {
          const points = Array.from({ length: 1 << k }, (_, s): [number, number] => [at(pixel, s, column), at(pixel, s, column + 1)]);
          expect(worstOccupancy(points, k), `pixel ${pixel} column ${column} k ${k}`).toBe(0);
        }
  });

  test('single values are stratified too', async () => {
    const at = await drawn;
    for (const column of [6, 7]) {
      const cells = new Set(Array.from({ length: SAMPLES }, (_, s) => Math.floor(at(5, s, column) * SAMPLES)));
      expect(cells.size).toBe(SAMPLES);
    }
  });

  test('pixels, and successive draws, are decorrelated', async () => {
    const at = await drawn;
    const series = (pixel: number, column: number) => Array.from({ length: SAMPLES }, (_, s) => at(pixel, s, column));
    for (const [a, b] of [
      [series(0, 0), series(1, 0)],
      [series(0, 0), series(8, 0)],
      [series(3, 0), series(3, 2)],
      [series(3, 0), series(3, 4)],
      [series(3, 6), series(3, 7)],
    ] as const)
      expect(Math.abs(correlation(a, b))).toBeLessThan(0.1);
    // Across pixels at one sample index.
    const across = (column: number) => Array.from({ length: PIXELS }, (_, p) => at(p, 0, column));
    expect(new Set(across(0)).size).toBe(PIXELS);
  });

  test('integrates a smooth 2D function far better than plain Monte Carlo at 256 samples', async () => {
    const at = await drawn;
    // e^(x+y) / (e-1)^2 integrates to 1. Its second moment fixes the Monte Carlo error.
    const secondMoment = (Math.E ** 2 - 1) / 2 / (Math.E - 1) ** 2;
    const monteCarlo = Math.sqrt((secondMoment ** 2 - 1) / 256);
    let squared = 0;
    for (let p = 0; p < PIXELS; p++) {
      let sum = 0;
      for (let s = 0; s < 256; s++) sum += Math.exp(at(p, s, 0) + at(p, s, 1));
      squared += (sum / 256 / (Math.E - 1) ** 2 - 1) ** 2;
    }
    expect(Math.sqrt(squared / PIXELS)).toBeLessThan(monteCarlo / 10);
  });
});
