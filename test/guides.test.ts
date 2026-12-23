import { expect, test } from 'vitest';
import type { SceneData } from '../src/types';
import { render } from './render-harness';
import { ball, build, glass, matte, room, camera, NO_SKY, sphereView, WHITE_SKY } from './render-scenes';

const SIZE = 64;

/** Share of the pixels showing a surface whose normal guide is missing after one sample. */
async function missingNormals(scene: SceneData): Promise<number> {
  const { depth, normal } = await render(scene, { width: SIZE, height: SIZE, samples: 1 });
  let surfaces = 0;
  let missing = 0;
  for (let i = 0; i < SIZE * SIZE; i++) {
    if (depth[i * 2]! < 0) continue;
    surfaces++;
    if (Math.hypot(normal[i * 4]!, normal[i * 4 + 1]!, normal[i * 4 + 2]!) < 0.5) missing++;
  }
  expect(surfaces).toBeGreaterThan(200);
  return missing / surfaces;
}

// Without a normal the denoiser finds no neighbour alike, and leaves the pixel as it is: black.
test('one sample gives every pixel of a glossy surface its normal', async () => {
  const varnish = { ...matte([0.4, 0.2, 0.1]), roughness: 0.4, ior: 1.5 };
  const scene = build(camera([0, 0, 0.5], [0.3, 0.2, -1], 60), NO_SKY, room().map((face) => [face, varnish]));
  expect(await missingNormals(scene)).toBe(0);
});

test('one sample gives every pixel of a clear glass its normal', async () => {
  expect(await missingNormals(build(sphereView, WHITE_SKY, [[ball, glass(1.5)]]))).toBe(0);
});

// A path can die on the very surface it should describe. The neutral albedo of 1 left there turns the pixel white.
test('one sample gives every pixel of a dark varnish its own albedo', async () => {
  const varnish = { ...matte([0.4, 0.2, 0.1]), roughness: 0.4, ior: 1.5 };
  const scene = build(camera([0, 0, 0.5], [0.3, 0.2, -1], 60), NO_SKY, room().map((face) => [face, varnish]));
  const { albedo } = await render(scene, { width: SIZE, height: SIZE, samples: 1 });
  expect(Math.max(...albedo.filter((_, i) => i % 4 === 1))).toBeLessThan(0.6);
});

// The guide is demodulated then multiplied back: one that follows the lobe drawn puts noise into the image.
test('one sample gives a clear-coated ball the same albedo from pixel to pixel', async () => {
  const lacquer = { ...matte([0.6, 0.05, 0.05]), ior: 1.5, clearcoat: 1, clearcoatRoughness: 0 };
  const { albedo } = await render(build(sphereView, WHITE_SKY, [[ball, lacquer]]), { width: SIZE, height: SIZE, samples: 1 });
  let worst = 0;
  for (let y = 24; y < 40; y++) {
    for (let x = 24; x < 40; x++) {
      for (let c = 0; c < 3; c++) {
        const [here, next] = [albedo[(y * SIZE + x) * 4 + c]!, albedo[(y * SIZE + x + 1) * 4 + c]!];
        worst = Math.max(worst, Math.abs(next - here) / Math.max(here, next));
      }
    }
  }
  expect(worst).toBeLessThan(0.05);
});

test('a surface with delta lobes only has a neutral albedo', async () => {
  const { albedo } = await render(build(sphereView, WHITE_SKY, [[ball, glass(1.5, { baseColor: [0.2, 0.5, 0.8] })]]), { width: SIZE, height: SIZE, samples: 1 });
  expect(albedo.filter((value) => value !== 1)).toEqual(new Float32Array(0));
});
