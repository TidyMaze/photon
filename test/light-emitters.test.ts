import { describe, expect, test } from 'vitest';
import { buildLights } from '../src/light/emitters';
import { shader } from '../src/shaders/compose';
import { DEFAULT_MATERIAL, type MaterialDesc, type Vec3 } from '../src/types';
import { compute, gpuBuffer } from './gpu';

const lum = ([r, g, b]: Vec3) => 0.2126 * r + 0.7152 * g + 0.0722 * b;
const material = (emissive: Vec3, emissiveTexture = -1): MaterialDesc => ({ ...DEFAULT_MATERIAL, emissive, emissiveTexture });

function scene(triangles: { corners: Vec3[]; material: number }[], materials: MaterialDesc[]) {
  return {
    positions: new Float32Array(triangles.flatMap((t) => t.corners.flat())),
    indices: Uint32Array.from({ length: triangles.length * 3 }, (_, i) => i),
    triangleMaterials: new Uint32Array(triangles.map((t) => t.material)),
    materials,
  };
}

// A 2 x 2 square at height 1 cut in two halves along x, of different colours.
const HEIGHT = 1;
const LEFT: Vec3 = [4, 2, 1];
const RIGHT: Vec3 = [1, 3, 8];
const half = (x0: number, x1: number, m: number) => [
  { corners: [[x0, HEIGHT, -1], [x1, HEIGHT, -1], [x1, HEIGHT, 1]] as Vec3[], material: m },
  { corners: [[x0, HEIGHT, -1], [x1, HEIGHT, 1], [x0, HEIGHT, 1]] as Vec3[], material: m },
];
const degenerate = { corners: [[0, 0.5, 0], [1, 0.5, 0], [2, 0.5, 0]] as Vec3[], material: 0 };
const elsewhere = [[5, 0, 0], [6, 0, 0], [5, 1, 0]] as Vec3[];
const square = scene(
  [
    degenerate,
    { corners: elsewhere, material: 2 },
    ...half(-1, 0, 0),
    { corners: elsewhere, material: 3 },
    ...half(0, 1, 1),
  ],
  [material(LEFT), material(RIGHT), material([0, 0, 0]), material([9, 9, 9], 0)],
);
const EMITTERS = [2, 3, 5, 6];
const TOTAL = 2 * lum(LEFT) + 2 * lum(RIGHT);

const SAMPLES = 1 << 18;

function uniforms(): Float32Array {
  let state = 12345;
  return Float32Array.from({ length: SAMPLES * 4 }, () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state >>> 8) / 2 ** 24;
  });
}

async function sample(lights: ArrayBuffer) {
  const code = `${shader('lights')}
    struct Out { position: vec3f, pdf: f32, radiance: vec3f, tri: u32, again: vec4f }
    @group(1) @binding(0) var<storage> u: array<vec4f>;
    @group(3) @binding(0) var<storage, read_write> out: array<Out>;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
      let p = vec3f(0.0);
      let s = light_sample(p, u[id.x].xyz);
      // Every emitter of these scenes is horizontal.
      out[id.x] = Out(s.position, s.pdf, s.radiance, s.tri, vec4f(light_pdf(p, s.position, vec3f(0.0, 1.0, 0.0), s.radiance)));
    }`;
  const bytes = await compute({
    code,
    outputBytes: SAMPLES * 48,
    workgroups: [SAMPLES / 64],
    resources: {
      0: { 5: { buffer: await gpuBuffer(new Uint8Array(lights)) } },
      1: { 0: { buffer: await gpuBuffer(uniforms()) } },
    },
  });
  const f = new Float32Array(bytes);
  const i = new Uint32Array(bytes);
  return Array.from({ length: SAMPLES }, (_, n) => ({
    position: [f[n * 12]!, f[n * 12 + 1]!, f[n * 12 + 2]!] as Vec3,
    pdf: f[n * 12 + 3]!,
    radiance: [f[n * 12 + 4]!, f[n * 12 + 5]!, f[n * 12 + 6]!] as Vec3,
    tri: i[n * 12 + 7]!,
    again: f[n * 12 + 8]!,
  }));
}

/** Form factor from a point to a parallel rectangle that has a corner right above it. */
function cornerFactor(a: number, b: number, h: number): number {
  const x = a / h;
  const y = b / h;
  const sx = Math.sqrt(1 + x * x);
  const sy = Math.sqrt(1 + y * y);
  return ((x / sx) * Math.atan(y / sx) + (y / sy) * Math.atan(x / sy)) / (2 * Math.PI);
}

describe('buildLights', () => {
  test('keeps only constant emissive triangles with an area', () => {
    const buffer = buildLights(square);
    expect(new Uint32Array(buffer, 0, 1)[0]).toBe(EMITTERS.length);
    expect(new Float32Array(buffer, 4, 1)[0]).toBeCloseTo(TOTAL, 4);
  });

  test('without emitters the buffer is still bindable', () => {
    const buffer = buildLights(scene([degenerate], [material([1, 1, 1])]));
    expect(buffer.byteLength).toBe(80);
    expect(new Uint32Array(buffer, 0, 1)[0]).toBe(0);
  });
});

describe('lights.wgsl', () => {
  test('irradiance under a square emitter matches the form factor', async () => {
    const irradiance = [0, 0, 0];
    for (const s of await sample(buildLights(square))) {
      const d = Math.hypot(...s.position);
      const cos = s.position[1] / d;
      s.radiance.forEach((c, k) => (irradiance[k]! += (c * cos) / s.pdf / SAMPLES));
    }
    const factor = Math.PI * 2 * cornerFactor(1, 1, HEIGHT);
    irradiance.forEach((value, k) => expect(value / (factor * (LEFT[k]! + RIGHT[k]!))).toBeCloseTo(1, 2));
  });

  test('only listed triangles are chosen, in proportion to luminance times area', async () => {
    const counts = new Map<number, number>();
    for (const s of await sample(buildLights(square))) counts.set(s.tri, (counts.get(s.tri) ?? 0) + 1);
    expect([...counts.keys()].sort()).toEqual(EMITTERS);
    EMITTERS.forEach((tri) => expect(counts.get(tri)! / SAMPLES).toBeCloseTo(lum(tri < 4 ? LEFT : RIGHT) / TOTAL, 2));
  });

  test('light_pdf is the pdf of light_sample', async () => {
    for (const s of await sample(buildLights(square))) expect(Math.abs(s.again / s.pdf - 1)).toBeLessThan(1e-4);
  });

  test('without emitters both pdfs are zero', async () => {
    const samples = await sample(buildLights(scene([degenerate], [material([1, 1, 1])])));
    expect(samples.every((s) => s.pdf === 0 && s.again === 0)).toBe(true);
  });
});
