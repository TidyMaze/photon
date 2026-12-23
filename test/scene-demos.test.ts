import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, test, vi } from 'vitest';
import { demos } from '../src/scene/demos';
import { packScene } from '../src/scene/pack';
import type { SceneData, Vec3 } from '../src/types';

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vertex = (scene: SceneData, i: number): Vec3 => [...scene.positions.subarray(i * 3, i * 3 + 3)] as Vec3;

/** Brute force: whether the closest triangle along the ray shows its back. */
function hitsBackFace(scene: SceneData, origin: Vec3, direction: Vec3): boolean {
  let closest = Infinity;
  let back = false;
  for (let i = 0; i < scene.indices.length; i += 3) {
    const a = vertex(scene, scene.indices[i]!);
    const e1 = sub(vertex(scene, scene.indices[i + 1]!), a);
    const e2 = sub(vertex(scene, scene.indices[i + 2]!), a);
    const p = cross(direction, e2);
    const det = dot(e1, p);
    if (Math.abs(det) < 1e-12) continue;
    const s = sub(origin, a);
    const u = dot(s, p) / det;
    if (u < 0 || u > 1) continue;
    const q = cross(s, e1);
    const v = dot(direction, q) / det;
    if (v < 0 || u + v > 1) continue;
    const t = dot(e2, q) / det;
    if (t > 0 && t < closest) {
      closest = t;
      back = det < 0;
    }
  }
  return back;
}

function expectValidScene(scene: SceneData): void {
  const count = scene.positions.length / 3;
  expect(scene.indices.length).toBeGreaterThan(0);
  expect(scene.triangleMaterials.length).toBe(scene.indices.length / 3);
  expect([scene.normals.length, scene.tangents.length, scene.uvs.length]).toEqual([count * 3, count * 4, count * 2]);
  expect(scene.indices.every((i) => i < count)).toBe(true);
  expect(scene.triangleMaterials.every((m) => m < scene.materials.length)).toBe(true);
  for (const array of [scene.positions, scene.normals, scene.tangents, scene.uvs]) {
    expect(array.every(Number.isFinite)).toBe(true);
  }
  let worst = 0;
  for (let i = 0; i < count; i++) {
    worst = Math.max(worst, Math.abs(Math.hypot(...scene.normals.subarray(i * 3, i * 3 + 3)) - 1));
    worst = Math.max(worst, Math.abs(Math.hypot(...scene.tangents.subarray(i * 4, i * 4 + 3)) - 1));
  }
  expect(worst).toBeLessThan(1e-4);
  for (const material of scene.materials) {
    const { baseColorTexture, emissiveTexture, metallicRoughnessTexture, normalTexture } = material;
    for (const index of [baseColorTexture, emissiveTexture]) expect(index).toBeLessThan(scene.colorImages.length);
    for (const index of [metallicRoughnessTexture, normalTexture]) expect(index).toBeLessThan(scene.dataImages.length);
    // With a texture, the factor only scales it: the texture carries the albedo.
    if (baseColorTexture < 0) expect(Math.max(...material.baseColor)).toBeLessThanOrEqual(0.9);
  }
}

/** Bounding box of the vertices of each material: one object each in these demos. */
function boxes(scene: SceneData): { min: number[]; max: number[] }[] {
  const out = scene.materials.map(() => ({ min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] }));
  scene.triangleMaterials.forEach((material, t) => {
    for (const v of scene.indices.subarray(t * 3, t * 3 + 3)) {
      vertex(scene, v).forEach((x, k) => {
        out[material]!.min[k] = Math.min(out[material]!.min[k]!, x);
        out[material]!.max[k] = Math.max(out[material]!.max[k]!, x);
      });
    }
  });
  return out;
}

beforeAll(() => {
  // Node has no server for the assets and no image decoder.
  vi.stubGlobal('fetch', async (url: string | URL) => new Response(readFileSync(`public${String(url)}`)));
  vi.stubGlobal('createImageBitmap', async () => ({ width: 1, height: 1 }));
});

describe('demos', () => {
  test('are the four expected ones, named in French', () => {
    expect(demos.map((demo) => [demo.id, demo.name])).toEqual([
      ['nature-morte', 'Nature morte'],
      ['materiaux', 'Matériaux'],
      ['cornell', 'Boîte de Cornell'],
      ['exterieur', 'Extérieur au soleil bas'],
    ]);
  });

  test.each(['nature-morte', 'materiaux'])('%s: every object rests on the support, none enters another', async (id) => {
    const scene = await demos.find((demo) => demo.id === id)!.load();
    // Material 0 is the support, its top at height 0.
    const [support, ...objects] = boxes(scene).map((box, i) => ({ ...box, glassy: scene.materials[i]!.transmission > 0 }));
    expect(support!.max[1]).toBeCloseTo(0, 6);
    objects.forEach((a, i) => {
      // The drink sits inside its glass.
      const drink = id === 'nature-morte' && a.glassy && objects.some((b) => b !== a && b.glassy && b.max[1]! > a.max[1]!);
      if (!drink) expect(a.min[1], `object ${i + 1} height`).toBeCloseTo(0.0001, 5);
      objects.slice(i + 1).forEach((b, j) => {
        if (id === 'nature-morte' && a.glassy && b.glassy) return;
        const overlaps = [0, 1, 2].every((k) => a.min[k]! < b.max[k]! - 0.001 && b.min[k]! < a.max[k]! - 0.001);
        expect(overlaps, `objects ${i + 1} and ${i + j + 2}`).toBe(false);
      });
    });
  });

  test('exterieur has more than a million triangles under a low sun', async () => {
    const scene = await demos.find((demo) => demo.id === 'exterieur')!.load();
    expect(scene.triangleMaterials.length).toBeGreaterThan(1_000_000);
    expect(scene.environment).toMatchObject({ kind: 'sky' });
  });

  test.each(demos.map((demo) => [demo.id, demo] as const))('%s is a valid scene seen from outside', async (_id, demo) => {
    const scene = await demo.load();
    expectValidScene(scene);
    const directions: Vec3[] = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
    for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) directions.push([x, y, z]);
    directions.push(sub(scene.camera.target, scene.camera.position));
    for (const direction of directions) expect(hitsBackFace(scene, scene.camera.position, direction)).toBe(false);
    expect(packScene(scene).triangles.length).toBe(scene.triangleMaterials.length * 4);
  });

  test('cornell has the published dimensions, one area light and no texture', async () => {
    const scene = await demos.find((demo) => demo.id === 'cornell')!.load();
    const extent = (axis: number) => {
      const values = scene.positions.filter((_, i) => i % 3 === axis);
      return [Math.min(...values), Math.max(...values)].map((x) => Math.round(x * 1e4) / 1e4);
    };
    expect([extent(0), extent(1), extent(2)]).toEqual([[0, 0.556], [0, 0.5488], [0, 0.5592]]);
    expect(scene.triangleMaterials.length).toBe(32);
    expect(scene.materials.filter((m) => m.emissive.some((e) => e > 0))).toHaveLength(1);
    expect(scene.colorImages.length + scene.dataImages.length).toBe(0);
    // Looking towards +Z, so the red wall at large x is on the left of the picture.
    expect(scene.camera.target[2]).toBeGreaterThan(scene.camera.position[2]);
  });
});
