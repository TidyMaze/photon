import { readFileSync } from 'node:fs';
import { describe, expect, test } from 'vitest';
import { buildBvhDirect } from '../src/bvh/build';
import { shader } from '../src/shaders/compose';
import { compute, gpuBuffer } from './gpu';

const WASM = readFileSync(new URL('../crates/photon-bvh/pkg/photon_bvh_bg.wasm', import.meta.url));
const NO_HIT = 0xffffffff;

type Vec3 = [number, number, number];
interface Mesh {
  positions: Float32Array;
  indices: Uint32Array;
}
interface Ray {
  o: Vec3;
  d: Vec3;
  tmin: number;
  tmax: number;
}
interface Traced {
  t: number;
  b1: number;
  b2: number;
  tri: number;
  any: boolean;
  /** v0, e1, e2 as reported for the closest hit. */
  corners: number[];
}

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

function random(seed: number): () => number {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let x = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

function mesh(corners: Vec3[]): Mesh {
  return { positions: new Float32Array(corners.flat()), indices: Uint32Array.from(corners.keys()) };
}

/** Random triangles of side up to `size`, in a cube of side 10, moved by `offset` then scaled. */
function soup(count: number, size: number, offset: number, scale: number): Mesh {
  const next = random(1);
  const corners: Vec3[] = [];
  for (let i = 0; i < count; i++) {
    const centre = [next() * 10, next() * 10, next() * 10];
    for (let k = 0; k < 3; k++) corners.push(centre.map((c) => offset + (c + (next() - 0.5) * size) * scale) as Vec3);
  }
  return mesh(corners);
}

/** A lattice of unit quads in the three axis planes: every box is flat. */
function quads(): Mesh {
  const corners: Vec3[] = [];
  for (let axis = 0; axis < 3; axis++) {
    for (let cell = 0; cell < 125; cell++) {
      const base = [cell % 5, Math.floor(cell / 5) % 5, Math.floor(cell / 25)].map((c) => c * 2);
      const at = (u: number, v: number): Vec3 => {
        const p = [...base] as Vec3;
        p[(axis + 1) % 3]! += u;
        p[(axis + 2) % 3]! += v;
        return p;
      };
      corners.push(at(0, 0), at(1, 0), at(1, 1), at(0, 0), at(1, 1), at(0, 1));
    }
  }
  return mesh(corners);
}

/** Rays from around the cube towards points inside it, in the frame of `soup`. */
function rays(count: number, offset: number, scale: number, direction?: (i: number, d: Vec3) => Vec3): Ray[] {
  const next = random(2);
  const point = (spread: number): Vec3 => [0, 0, 0].map(() => offset + (5 + (next() - 0.5) * spread) * scale) as Vec3;
  return Array.from({ length: count }, (_, i) => {
    const o = point(16);
    let d = sub(point(10), o);
    d = d.map((c) => c / Math.hypot(...d)) as Vec3;
    if (direction) d = direction(i, d);
    return { o: o.map(Math.fround) as Vec3, d: d.map(Math.fround) as Vec3, tmin: 0, tmax: 1e30 };
  });
}

/** Zeroes one or two components, so that rays run parallel to planes and axes. */
function flatten(i: number, d: Vec3): Vec3 {
  const out = [...d] as Vec3;
  out[i % 3] = 0;
  if (i % 2) out[(i + 1) % 3] = i % 4 === 1 ? 0 : -0;
  return out;
}

interface Expected {
  t: number;
  tri: number;
  /** A ray through an edge or between two surfaces, where f32 may disagree with f64. */
  ambiguous: boolean;
}

function bruteForce({ positions, indices }: Mesh, { o, d, tmin, tmax }: Ray): Expected {
  const EDGE = 1e-4;
  const vertex = (i: number): Vec3 => {
    const at = indices[i]! * 3;
    return [positions[at]!, positions[at + 1]!, positions[at + 2]!];
  };
  let best = { t: tmax, tri: NO_HIT };
  let second = Infinity;
  let grazing = Infinity;
  for (let tri = 0; tri < indices.length / 3; tri++) {
    const v0 = vertex(tri * 3);
    const e1 = sub(vertex(tri * 3 + 1), v0);
    const e2 = sub(vertex(tri * 3 + 2), v0);
    const p = cross(d, e2);
    const det = dot(e1, p);
    if (det === 0) continue;
    const s = sub(o, v0);
    const q = cross(s, e1);
    const u = dot(s, p) / det;
    const v = dot(d, q) / det;
    const t = dot(e2, q) / det;
    const inside = Math.min(u, v, 1 - u - v);
    if (inside < -EDGE || t <= tmin || t >= tmax) continue;
    if (inside < EDGE) grazing = Math.min(grazing, t);
    else if (t < best.t) {
      second = best.t;
      best = { t, tri };
    } else second = Math.min(second, t);
  }
  const close = (other: number) => other < tmax && other <= best.t * (1 + 1e-4);
  return { ...best, ambiguous: close(grazing) || (best.tri !== NO_HIT && close(second)) };
}

async function trace(scene: Mesh, list: Ray[]): Promise<Traced[]> {
  const bvh = buildBvhDirect(WASM, scene.positions, scene.indices);
  const data = new Float32Array(list.flatMap((r) => [...r.o, r.tmin, ...r.d, r.tmax]));
  const code = `${shader('bvh')}
    struct Ray { o: vec3f, tmin: f32, d: vec3f, tmax: f32 }
    @group(2) @binding(0) var<storage, read> rays: array<Ray>;
    @group(3) @binding(0) var<storage, read_write> out: array<vec4u>;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
      if (id.x >= arrayLength(&rays)) { return; }
      let r = rays[id.x];
      let hit = trace_closest(r.o, r.d, r.tmin, r.tmax);
      let corners = trace_hit_triangle();
      out[5u * id.x] = vec4u(bitcast<u32>(hit.t), bitcast<u32>(hit.b1), bitcast<u32>(hit.b2), hit.tri);
      for (var k = 0u; k < 3u; k++) { out[5u * id.x + 1u + k] = vec4u(bitcast<vec3u>(corners[k]), 0u); }
      out[5u * id.x + 4u] = vec4u(u32(trace_any(r.o, r.d, r.tmin, r.tmax)), 0u, 0u, 0u);
    }`;
  const bytes = await compute({
    code,
    outputBytes: list.length * 80,
    workgroups: [Math.ceil(list.length / 64)],
    resources: {
      0: { 0: { buffer: await gpuBuffer(bvh.nodes) }, 1: { buffer: await gpuBuffer(bvh.triangles) } },
      2: { 0: { buffer: await gpuBuffer(data) } },
    },
  });
  const floats = new Float32Array(bytes);
  const words = new Uint32Array(bytes);
  return list.map((_, i) => ({
    t: floats[i * 20]!,
    b1: floats[i * 20 + 1]!,
    b2: floats[i * 20 + 2]!,
    tri: words[i * 20 + 3]!,
    any: words[i * 20 + 16] === 1,
    corners: [4, 5, 6, 8, 9, 10, 12, 13, 14].map((word) => floats[i * 20 + word]!),
  }));
}

/** Compares every ray with brute force and checks that the barycentrics land on the hit point. */
async function expectBruteForce(scene: Mesh, list: Ray[], scale: number): Promise<void> {
  const traced = await trace(scene, list);
  const wrong: string[] = [];
  let skipped = 0;
  let hits = 0;
  traced.forEach((got, i) => {
    const ray = list[i]!;
    const want = bruteForce(scene, ray);
    if (want.ambiguous) return void skipped++;
    const fail = (why: string) => wrong.push(`ray ${i} ${why}: got ${got.tri} at ${got.t}, want ${want.tri} at ${want.t}`);
    if (got.any !== (want.tri !== NO_HIT)) fail('any');
    if (got.tri !== want.tri) return fail('tri');
    if (got.tri === NO_HIT) return;
    hits++;
    if (Math.abs(got.t - want.t) > 1e-4 * Math.max(want.t, scale)) fail('t');
    const corner = (k: number, axis: number) => scene.positions[scene.indices[got.tri * 3 + k]! * 3 + axis]!;
    for (let axis = 0; axis < 3; axis++) {
      const edges = [corner(0, axis), Math.fround(corner(1, axis) - corner(0, axis)), Math.fround(corner(2, axis) - corner(0, axis))];
      if (edges.some((value, k) => got.corners[k * 3 + axis] !== value)) return fail('corners');
      const onTriangle = (1 - got.b1 - got.b2) * corner(0, axis) + got.b1 * corner(1, axis) + got.b2 * corner(2, axis);
      const onRay = ray.o[axis]! + got.t * ray.d[axis]!;
      if (Math.abs(onTriangle - onRay) > 1e-3 * scale + 2e-7 * Math.abs(onRay)) return fail('barycentrics');
    }
  });
  expect(wrong.slice(0, 5)).toEqual([]);
  expect(skipped).toBeLessThan(list.length * 0.03);
  expect(hits).toBeGreaterThan(list.length * 0.1);
}

describe('bvh.wgsl against brute force', () => {
  test('triangle soup', () => expectBruteForce(soup(3000, 1.5, 0, 1), rays(4096, 0, 1), 1));

  test('a deep tree of 60 000 small triangles', () => expectBruteForce(soup(60_000, 0.6, 0, 1), rays(2048, 0, 1), 1));

  test('a grid of axis-aligned quads', () => expectBruteForce(quads(), rays(4096, 0, 1), 1));

  test('directions with zero components on quads', () => expectBruteForce(quads(), rays(4096, 0, 1, flatten), 1));

  test('directions with zero components on soup', () =>
    expectBruteForce(soup(3000, 1.5, 0, 1), rays(4096, 0, 1, flatten), 1));

  test('coordinates around 1e4 m', () => expectBruteForce(soup(3000, 1.5, 1e4, 1), rays(4096, 1e4, 1), 1));

  test('coordinates around 1e-3 m', () => expectBruteForce(soup(3000, 1.5, 0, 1e-4), rays(4096, 0, 1e-4), 1e-4));

  test('one triangle, from both sides', async () => {
    const triangle = mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]]);
    const at = (z: number): Ray => ({ o: [0.2, 0.3, z], d: [0, 0, -Math.sign(z)], tmin: 0, tmax: 1e30 });
    const [front, back] = await trace(triangle, [at(2), at(-3)]);
    expect(front).toMatchObject({ t: 2, tri: 0, any: true });
    expect(back).toMatchObject({ t: 3, tri: 0, any: true });
    expect(front!.b1).toBeCloseTo(0.2);
    expect(front!.b2).toBeCloseTo(0.3);
  });

  test('tmin and tmax are respected', async () => {
    const walls = mesh([1, 2, 3].flatMap((z): Vec3[] => [[0, 0, z], [1, 0, z], [0, 1, z]]));
    const along = (tmin: number, tmax: number): Ray => ({ o: [0.2, 0.2, 0], d: [0, 0, 1], tmin, tmax });
    const got = await trace(walls, [along(0, 1e30), along(1.5, 1e30), along(2.5, 1e30), along(0, 0.5), along(1.5, 1.9), along(3.5, 9)]);
    expect(got.map((hit) => [hit.tri, hit.any])).toEqual([[0, true], [1, true], [2, true], [NO_HIT, false], [NO_HIT, false], [NO_HIT, false]]);
    expect(got[3]!.t).toBe(0.5);
  });

  test('an empty scene misses', async () => {
    const [hit] = await trace(mesh([]), [{ o: [0, 0, 0], d: [0, 0, 1], tmin: 0, tmax: 1e30 }]);
    expect(hit).toMatchObject({ tri: NO_HIT, any: false });
  });

  test('the builder refuses an index out of range', () => {
    expect(() => buildBvhDirect(WASM, new Float32Array(9), new Uint32Array([0, 1, 3]))).toThrow('out of range');
  });
});
