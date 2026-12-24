// Noise-free cost of a tree: the traversal of src/shaders/bvh.wgsl on the CPU, counting node visits and triangle tests
// over camera rays, their cosine bounces and shadow rays of the demo scenes.
//   bun scripts/bvh-cost.ts [--pkg <wasm-pack out dir>] [--scenes cornell,exterieur]
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { demos } from '../src/scene/demos';
import type { Bvh, SceneData, Vec3 } from '../src/types';

const root = resolve(import.meta.dirname, '..');
const { values } = parseArgs({
  options: {
    pkg: { type: 'string', default: join(root, 'crates/photon-bvh/pkg') },
    scenes: { type: 'string', default: 'cornell,materiaux,nature-morte,exterieur' },
  },
});

// The demos load their files by URL and decode images: give them the disk and no pixels.
process.env.BASE_URL = '/';
globalThis.fetch = (async (url: unknown) => new Response(readFileSync(join(root, 'public', String(url))))) as typeof fetch;
globalThis.createImageBitmap = (async () => ({ width: 1, height: 1, close() {} })) as typeof createImageBitmap;

const wasm = await import(resolve(values.pkg, 'photon_bvh.js'));
wasm.initSync({ module: readFileSync(resolve(values.pkg, 'photon_bvh_bg.wasm')) });

const [WIDTH, HEIGHT] = [320, 192];

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: Vec3, b: Vec3, s = 1): Vec3 => [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a: Vec3): Vec3 => {
  const l = Math.hypot(a[0], a[1], a[2]);
  return [a[0] / l, a[1] / l, a[2] / l];
};

function random(seed: number): () => number {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let x = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x);
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
  };
}

type Ray = { o: Vec3; d: Vec3; tmax: number };
type Hit = { t: number; tri: number; nodes: number; tests: number };

function trace(bvh: Bvh, floats: Float32Array, { o, d, tmax }: Ray, anyHit: boolean): Hit {
  const words = bvh.nodes;
  const tris = bvh.triangles;
  const inv = d.map((x) => 1 / (Math.abs(x) < 1e-20 ? 1e-20 : x)) as Vec3;
  const octant = (inv[0] > 0 ? 4 : 0) | (inv[1] > 0 ? 2 : 0) | (inv[2] > 0 ? 1 : 0);
  const bytes = new Uint8Array(words.buffer);
  const stack: number[] = [];
  let base = 0;
  let pending = 0x80000000;
  const hit = { t: tmax, tri: -1, nodes: 0, tests: 0 };
  for (;;) {
    const bit = 31 - Math.clz32(pending);
    pending = (pending & ~(1 << bit)) >>> 0;
    const slot = (bit - 24) ^ octant;
    let below = pending & ((1 << slot) - 1) & 0xff;
    let node = base;
    for (; below; below &= below - 1) node++;
    if (pending >= 0x01000000) stack.push(base, pending);

    const at = node * 20;
    hit.nodes++;
    let hits = 0;
    const imask = words[at + 3]! >>> 24;
    for (let child = 0; child < 8; child++) {
      const meta = bytes[at * 4 + 24 + child]!;
      if (!meta) continue;
      let enter = 0;
      let exit = hit.t;
      for (let axis = 0; axis < 3; axis++) {
        const step = 2 ** (bytes[at * 4 + 12 + axis]! - 127);
        const origin = floats[at + axis]!;
        const lo = (origin + step * bytes[at * 4 + 32 + axis * 16 + child]! - o[axis]!) * inv[axis]!;
        const hi = (origin + step * bytes[at * 4 + 40 + axis * 16 + child]! - o[axis]!) * inv[axis]!;
        enter = Math.max(enter, Math.min(lo, hi));
        exit = Math.min(exit, Math.max(lo, hi));
      }
      if (enter > exit * 1.0000004) continue;
      const position = meta & 31;
      hits |= (meta >> 5) << (position >= 24 ? position ^ octant : position);
    }
    const links = words[at + 5]!;
    let triangles = hits & 0x00ffffff;
    let next = ((hits & 0xff000000) | imask) >>> 0;
    base = words[at + 4]!;
    for (; triangles; triangles &= triangles - 1) {
      const index = links + 31 - Math.clz32(triangles & -triangles);
      hit.tests++;
      const t = intersect(tris, index, o, d, hit.t);
      if (t === hit.t) continue;
      hit.t = t;
      hit.tri = index;
      if (anyHit) return hit;
    }
    if (next < 0x01000000) {
      if (!stack.length) return hit;
      next = stack.pop()!;
      base = stack.pop()!;
    }
    pending = next;
  }
}

/** Pinhole rays, the image cut in tiles of 8 x 4 so that 32 consecutive rays are neighbours. */
function cameraRays({ camera }: SceneData): Ray[] {
  const forward = unit(sub(camera.target, camera.position));
  const right = unit(cross(forward, [0, 1, 0]));
  const up = cross(right, forward);
  const half = Math.tan(camera.fovY / 2);
  const rays: Ray[] = [];
  for (let ty = 0; ty < HEIGHT; ty += 4) {
    for (let tx = 0; tx < WIDTH; tx += 8) {
      for (let i = 0; i < 32; i++) {
        const x = (((tx + (i % 8) + 0.5) / WIDTH) * 2 - 1) * half * (WIDTH / HEIGHT);
        const y = (1 - ((ty + (i >> 3) + 0.5) / HEIGHT) * 2) * half;
        rays.push({ o: camera.position, d: unit(add(add(forward, right, x), up, y)), tmax: 1e30 });
      }
    }
  }
  return rays;
}

/** Where a shadow ray goes: a point of a lamp, else the sun, else anywhere above the surface. */
function lightSampler(scene: SceneData, next: () => number): (from: Vec3, normal: Vec3) => Ray {
  const corner = (t: number, k: number): Vec3 => {
    const v = scene.indices[t * 3 + k]! * 3;
    return [scene.positions[v]!, scene.positions[v + 1]!, scene.positions[v + 2]!];
  };
  const lamps = [...scene.triangleMaterials.keys()].filter((t) => scene.materials[scene.triangleMaterials[t]!]!.emissive.some((e) => e > 0));
  const sky = scene.environment.kind === 'sky' ? scene.environment : null;
  return (from, normal) => {
    if (lamps.length) {
      const t = lamps[Math.floor(next() * lamps.length)]!;
      const [a, b, c] = [corner(t, 0), corner(t, 1), corner(t, 2)];
      let [u, v] = [next(), next()];
      if (u + v > 1) [u, v] = [1 - u, 1 - v];
      const towards = sub(add(add(a, sub(b, a), u), sub(c, a), v), from);
      return { o: from, d: unit(towards), tmax: Math.hypot(...towards) * 0.9999 };
    }
    if (sky) {
      const c = Math.cos(sky.sunElevation);
      const d: Vec3 = [c * Math.sin(sky.sunAzimuth), Math.sin(sky.sunElevation), c * Math.cos(sky.sunAzimuth)];
      return { o: from, d, tmax: 1e30 };
    }
    return { o: from, d: cosine(normal, next), tmax: 1e30 };
  };
}

function cosine(n: Vec3, next: () => number): Vec3 {
  const z = 1 - 2 * next();
  const phi = 2 * Math.PI * next();
  const r = Math.sqrt(1 - z * z);
  return unit(add(n, [r * Math.cos(phi), r * Math.sin(phi), z], 0.999));
}

function rayKinds(scene: SceneData, bvh: Bvh, floats: Float32Array) {
  const next = random(5);
  const light = lightSampler(scene, next);
  const closest: (Ray | null)[] = [];
  const shadow: (Ray | null)[] = [];
  let wave: (Ray | null)[] = cameraRays(scene);
  for (let depth = 0; depth < 3; depth++) {
    closest.push(...wave);
    wave = wave.map((ray) => {
      const hit = ray && trace(bvh, floats, ray, false);
      if (!ray || !hit || hit.tri < 0) {
        shadow.push(null);
        return null;
      }
      const k = hit.tri * 12;
      const t = bvh.triangles;
      let n = unit(cross([t[k + 4]!, t[k + 5]!, t[k + 6]!], [t[k + 8]!, t[k + 9]!, t[k + 10]!]));
      if (dot(n, ray.d) > 0) n = [-n[0], -n[1], -n[2]];
      const point = add(ray.o, ray.d, hit.t);
      const o = add(point, n, 1e-5 * Math.max(1, ...point.map(Math.abs)));
      shadow.push(light(o, n));
      return { o, d: cosine(n, next), tmax: 1e30 };
    });
  }
  return { closest, shadow };
}

/** The counts mean nothing if this port loses hits: a few rays against every triangle. */
function verify(bvh: Bvh, floats: Float32Array, rays: (Ray | null)[]): void {
  const count = bvh.triangles.length / 12;
  for (let i = 0; i < rays.length; i += Math.ceil(rays.length / 16)) {
    const ray = rays[i];
    if (!ray) continue;
    let best = ray.tmax;
    for (let tri = 0; tri < count; tri++) best = Math.min(best, intersect(bvh.triangles, tri, ray.o, ray.d, best));
    const got = trace(bvh, floats, ray, false).t;
    if (got !== best) throw new Error(`ray ${i}: traversal finds ${got}, brute force ${best}`);
  }
}

/** Distance to triangle `index`, or `tmax` when it is not met before. */
function intersect(tris: Float32Array, index: number, o: Vec3, d: Vec3, tmax: number): number {
  const k = index * 12;
  const e1: Vec3 = [tris[k + 4]!, tris[k + 5]!, tris[k + 6]!];
  const e2: Vec3 = [tris[k + 8]!, tris[k + 9]!, tris[k + 10]!];
  const p = cross(d, e2);
  const det = dot(e1, p);
  if (det === 0) return tmax;
  const s: Vec3 = [o[0] - tris[k]!, o[1] - tris[k + 1]!, o[2] - tris[k + 2]!];
  const u = dot(s, p) / det;
  const q = cross(s, e1);
  const v = dot(d, q) / det;
  const t = dot(e2, q) / det;
  return u >= 0 && v >= 0 && u + v <= 1 && t > 0 && t < tmax ? t : tmax;
}

/** Per ray, and the mean over groups of 32 of the longest: what a SIMD group waits for. */
function cost(bvh: Bvh, floats: Float32Array, rays: (Ray | null)[], anyHit: boolean) {
  let [count, nodes, tests, longestNodes, longestTests, groups] = [0, 0, 0, 0, 0, 0];
  for (let first = 0; first < rays.length; first += 32) {
    let [n, t, live] = [0, 0, false];
    for (const ray of rays.slice(first, first + 32)) {
      if (!ray) continue;
      const hit = trace(bvh, floats, ray, anyHit);
      live = true;
      count++;
      nodes += hit.nodes;
      tests += hit.tests;
      n = Math.max(n, hit.nodes);
      t = Math.max(t, hit.tests);
    }
    if (!live) continue;
    groups++;
    longestNodes += n;
    longestTests += t;
  }
  const f = (x: number) => x.toFixed(2);
  return `nodes ${f(nodes / count)} tris ${f(tests / count)} | longest of 32: nodes ${f(longestNodes / groups)} tris ${f(longestTests / groups)}`;
}

for (const id of values.scenes.split(',')) {
  const scene = await demos.find((demo) => demo.id === id)!.load();
  // The rays come from the surfaces, so they are the same whatever the tree.
  const start = performance.now();
  const built = wasm.build_bvh(scene.positions, scene.indices);
  const ms = performance.now() - start;
  const bvh: Bvh = { nodes: built.take_nodes(), triangles: built.take_triangles() };
  const floats = new Float32Array(bvh.nodes.buffer);
  const { closest, shadow } = rayKinds(scene, bvh, floats);
  verify(bvh, floats, closest);
  const count = scene.indices.length / 3;
  console.log(
    `${id}: ${count} triangles, ${bvh.nodes.length / 20} nodes, ${(bvh.triangles.length / 12 / count).toFixed(3)} refs, build ${ms.toFixed(0)} ms`,
  );
  console.log(`  closest ${cost(bvh, floats, closest, false)}`);
  console.log(`  any     ${cost(bvh, floats, shadow, true)}`);
}
