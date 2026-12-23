import { describe, expect, test } from 'vitest';
import { cornell } from '../src/scene/demos/cornell';
import { plane, uvSphere } from '../src/scene/mesh';
import type { Vec3 } from '../src/types';
import { gpuDevice } from './gpu';
import { cameraUniform } from '../src/render/camera';
import { PathTracer } from '../src/render/path-tracer';
import { meanColour, readTexture, render, sceneGpu, type Image } from './render-harness';
import {
  ball, build, camera, facingZ, glass, insideOut, lamp, lampOverFloor, matte, NO_SKY, room, sphereView, WHITE_SKY,
} from './render-scenes';

const SIZE = 48;
const square = { width: SIZE, height: SIZE };
/** Pixels that the unit sphere seen by `sphereView` covers entirely. */
const onBall = (x: number, y: number) => Math.hypot(x + 0.5 - SIZE / 2, y + 0.5 - SIZE / 2) < 13;

function expectEveryPixel(image: Image, value: number, tolerance: number, keep = onBall) {
  let worst = 0;
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      if (!keep(x, y)) continue;
      for (let c = 0; c < 3; c++) worst = Math.max(worst, Math.abs(image.radiance[(y * SIZE + x) * 4 + c]! - value));
    }
  }
  expect(worst).toBeLessThan(tolerance);
}

describe('the scene on the GPU', () => {
  test('light samples are split between the lamps and the sky that exist', async () => {
    const sphere = build(sphereView, WHITE_SKY, [[ball, matte([1, 1, 1])]]);
    const both = build(sphereView, WHITE_SKY, [[ball, lamp([1, 1, 1])]]);
    const probabilities = [];
    for (const scene of [cornell(), sphere, both]) probabilities.push((await sceneGpu(scene)).envProbability);
    expect(probabilities).toEqual([0, 1, 0.5]);
  });
});

describe('sample sequence', () => {
  test('a frame of 3 samples traces the same paths as frames of 1 and 2, so a varying count never repeats a sample', async () => {
    const scene = cornell();
    const device = await gpuDevice();
    const tracer = await PathTracer.create(device, await sceneGpu(scene), SIZE, SIZE);
    const camera = cameraUniform(scene.camera, SIZE, SIZE);
    const frame = async (firstSample: number, samples: number) => {
      const encoder = device.createCommandEncoder();
      tracer.encode(encoder, { camera, firstSample, samples });
      device.queue.submit([encoder.finish()]);
      return readTexture(tracer.radiance);
    };
    const [whole, first, rest] = [await frame(5, 3), await frame(5, 1), await frame(6, 2)];
    const worst = Math.max(...whole.map((value, i) => Math.abs(value - (first[i]! + 2 * rest[i]!) / 3) / Math.max(value, 1)));
    expect(worst).toBeLessThan(2e-3);
  });
});

describe('path tracer against closed forms', () => {
  test('a convex diffuse sphere in a white sky reflects its albedo', async () => {
    const image = await render(build(sphereView, WHITE_SKY, [[ball, matte([0.8, 0.8, 0.8])]]), { ...square, samples: 256 });
    expectEveryPixel(image, 0.8, 0.02);
    meanColour(image.radiance, SIZE, onBall).forEach((value) => expect(value).toBeCloseTo(0.8, 2));
    expect([...image.radiance.slice(0, 4)]).toEqual([1, 1, 1, 1]);
  });

  test('a clear glass sphere vanishes in a white sky', async () => {
    const scene = build(sphereView, WHITE_SKY, [[ball, glass(1.5)]]);
    meanColour((await render(scene, { ...square, samples: 512, maxBounces: 32 })).radiance, SIZE, onBall)
      .forEach((value) => expect(value).toBeCloseTo(1, 2));
  });

  test('a glass shell holding an overlapping liquid vanishes in a white sky', async () => {
    const shell = glass(1.5);
    const scene = build(sphereView, WHITE_SKY, [
      [ball, shell],
      [insideOut(uvSphere(0.8, 64)), shell],
      [uvSphere(0.81, 64), glass(1.33)],
    ]);
    meanColour((await render(scene, { ...square, samples: 512, maxBounces: 32 })).radiance, SIZE, onBall)
      .forEach((value) => expect(value).toBeCloseTo(1, 2));
  });

  test('inside glass, a medium of lower index is invisible and one of higher index is not', async () => {
    const through = (inner?: number) => {
      const liquid: Parameters<typeof build>[2] = inner ? [[uvSphere(0.6, 64), glass(inner)]] : [];
      return build(sphereView, NO_SKY, [
        [ball, glass(1.5)],
        [facingZ([1.5, 0, -2], 3), lamp([1, 1, 1])],
        ...liquid,
      ]);
    };
    const pixels = async (inner?: number) => (await render(through(inner), { ...square, samples: 256, maxBounces: 24 })).radiance;
    const difference = (a: Float32Array, b: Float32Array) =>
      a.reduce((sum, value, i) => sum + Math.abs(value - b[i]!), 0) / a.reduce((sum, value) => sum + value, 0);
    const plain = await pixels();
    expect(difference(plain, await pixels(1.33))).toBeLessThan(0.03);
    expect(difference(plain, await pixels(2))).toBeGreaterThan(0.08);
  });

  test('a slab absorbs along its thickness and reflects by Fresnel', async () => {
    const tint: Vec3 = [0.5, 0.8, 1];
    const slab = glass(1.5, { attenuationColor: tint, attenuationDistance: 0.5 });
    const scene = build(camera([0, 0, 2], [0, 0, 0], 1), WHITE_SKY, [
      [facingZ([0, 0, 0], 4), slab],
      [insideOut(facingZ([0, 0, -0.5], 4)), slab],
    ]);
    const got = meanColour((await render(scene, { width: 16, height: 16, samples: 1024 })).radiance, 16);
    const r = 0.04;
    tint.forEach((inside, c) => {
      const echoes = 1 - r * r * inside * inside;
      const reflected = r + ((1 - r) ** 2 * r * inside * inside) / echoes;
      const transmitted = ((1 - r) ** 2 * inside) / echoes;
      expect([c, got[c]!]).toEqual([c, expect.closeTo(reflected + transmitted, 2)]);
    });
  });

  test('a floor point under a square lamp receives the analytic irradiance', async () => {
    const image = await render(lampOverFloor(), { width: 8, height: 8, samples: 2048 });
    // Form factor to a parallel rectangle seen from under one of its corners, four of them.
    const corner = (x: number) => (2 * ((x / Math.hypot(1, x)) * Math.atan(x / Math.hypot(1, x)))) / (2 * Math.PI);
    const expected = 0.5 * 5 * 4 * corner(0.5);
    expect(Math.abs(meanColour(image.radiance, 8)[0] - expected) / expected).toBeLessThan(0.01);
  });

  test('a closed room of emitting walls adds up to E / (1 - albedo)', async () => {
    const walls = { baseColor: [0.5, 0.5, 0.5] as Vec3, emissive: [1, 1, 1] as Vec3, roughness: 1, ior: 1 };
    const scene = build(camera([0, 0, 0.5], [0.3, 0.2, -1], 60), NO_SKY, room().map((face) => [face, walls]));
    const image = await render(scene, { width: 16, height: 16, samples: 512 });
    meanColour(image.radiance, 16).forEach((value) => expect(Math.abs(value - 2)).toBeLessThan(0.03));
  });

  test('the clamp dims indirect light only', async () => {
    const walls = { baseColor: [0.5, 0.5, 0.5] as Vec3, emissive: [1, 1, 1] as Vec3, roughness: 1, ior: 1 };
    const scene = build(camera([0, 0, 0.5], [0.3, 0.2, -1], 60), NO_SKY, room().map((face) => [face, walls]));
    const image = await render(scene, { width: 16, height: 16, samples: 256, clamp: 1e-4 });
    // What is left: the wall seen, and its light after one scattering.
    meanColour(image.radiance, 16).forEach((value) => expect(Math.abs(value - 1.5)).toBeLessThan(0.02));
  });
});

/** Replaces one WGSL function body in every shader created while `run` lasts. */
async function withShaderEdit<T>(edits: [RegExp, string][], run: () => Promise<T>): Promise<T> {
  const device = await gpuDevice();
  const create = device.createShaderModule;
  device.createShaderModule = (descriptor) => {
    let code = descriptor.code;
    if (code.includes('fn trace_closest')) {
      for (const [from, to] of edits) {
        if (!from.test(code)) throw new Error(`Nothing matches ${from}`);
        code = code.replace(from, to);
      }
    }
    return create.call(device, { ...descriptor, code });
  };
  try {
    return await run();
  } finally {
    device.createShaderModule = create;
  }
}

describe('next event estimation', () => {
  const NEE = /fn pathtrace_nee_weight\(.*\n.*\n\}/;
  const BSDF = /fn pathtrace_bsdf_weight\(.*\n.*\n\}/;
  const constant = (name: string, value: string): string =>
    `fn pathtrace_${name}_weight(a: f32, b: f32) -> f32 {\n  return ${value};\n}`;

  test('light sampling, BSDF sampling and their combination agree on the Cornell box', async () => {
    const mean = async () => meanColour((await render(cornell(), { ...square, samples: 1024 })).radiance, SIZE);
    const combined = await mean();
    const lightsOnly = await withShaderEdit([[NEE, constant('nee', '1.0')], [BSDF, constant('bsdf', '0.0')]], mean);
    const bsdfOnly = await withShaderEdit([[NEE, constant('nee', '0.0')], [BSDF, constant('bsdf', '1.0')]], mean);
    for (let c = 0; c < 3; c++) {
      expect(Math.abs(lightsOnly[c]! / combined[c]! - 1)).toBeLessThan(0.02);
      expect(Math.abs(bsdfOnly[c]! / combined[c]! - 1)).toBeLessThan(0.02);
    }
  });
});

describe('texture level of detail', () => {
  // Samples are averaged, so blur costs detail for nothing: at grazing angles the stripes must survive.
  test('stripes running away from the camera keep the contrast of the full texture on a grazing floor', async () => {
    const size = 64;
    // Four stripes per metre along x, the texture coordinate of the floor being its position in metres.
    const data = new Uint8Array(size * size * 4).map((_, i) => (i % 4 === 3 || (i >> 2) % (size / 4) < size / 8 ? 255 : 0));
    const scene = build(camera([0, 0.5, 3], [0, 0, -2], 30), WHITE_SKY, [
      [plane(10, 20), { ...matte([0.8, 0.8, 0.8]), baseColorTexture: 0 }],
    ]);
    scene.colorImages = [{ width: size, height: size, data }];
    const contrast = async () => {
      const { radiance } = await render(scene, { ...square, width: size, height: size, samples: 64 });
      const row = Array.from({ length: size }, (_, x) => radiance[((size / 2) * size + x) * 4]!);
      const mean = row.reduce((a, b) => a + b) / size;
      return Math.sqrt(row.reduce((a, b) => a + (b - mean) ** 2, 0) / size) / mean;
    };
    const full = await withShaderEdit([[/let colourLevel = [^;]*;/, 'let colourLevel = 0.0;']], contrast);
    expect(full).toBeGreaterThan(0.4);
    expect((await contrast()) / full).toBeGreaterThan(0.8);
  });
});

describe('the Cornell box', () => {
  test('each side wall tints its side and every value is finite and positive', async () => {
    const image = await render(cornell(), { ...square, samples: 256 });
    expect(image.radiance.every((v) => Number.isFinite(v) && v >= 0)).toBe(true);
    // Floor, near each wall. The red wall is on the left.
    const redness = (from: number) => {
      const [r, g] = meanColour(image.radiance, SIZE, (x, y) => x >= from && x < from + 6 && y >= 41 && y < 45);
      return r / g;
    };
    expect(redness(9)).toBeGreaterThan(1.3 * redness(33));
  });
});

describe('camera', () => {
  /** Variance in pixels of the image of a small lamp, horizontally and vertically averaged. */
  async function spread(distance: number, lensRadius: number): Promise<number> {
    const view = camera([0, 0, 0], [0, 0, -1], 30, { lensRadius, focusDistance: 2 });
    const scene = build(view, NO_SKY, [[facingZ([0, 0, -distance], 0.02 * distance), lamp([20, 20, 20])]]);
    const { radiance } = await render(scene, { ...square, samples: 4096 });
    let sum = 0;
    let moment = 0;
    for (let i = 0; i < SIZE * SIZE; i++) {
      const x = (i % SIZE) + 0.5 - SIZE / 2;
      const y = Math.floor(i / SIZE) + 0.5 - SIZE / 2;
      sum += radiance[i * 4]!;
      moment += radiance[i * 4]! * (x * x + y * y);
    }
    return moment / sum / 2;
  }

  // An offset drawn pixel by pixel puts every pixel of an edge on its own side: the outline comes out dotted.
  test('the pixels of one sample share their subpixel offset, so an outline has no holes', async () => {
    const image = await render(build(sphereView, WHITE_SKY, [[ball, matte([0.5, 0.5, 0.5])]]), { ...square, samples: 1 });
    for (let y = 0; y < SIZE; y++) {
      const hit = Array.from({ length: SIZE }, (_, x) => (image.depth[(y * SIZE + x) * 2]! >= 0 ? '#' : '.')).join('');
      expect([y, hit]).toEqual([y, expect.stringMatching(/^\.*#*\.*$/)]);
    }
  });

  test('the focus plane stays sharp and a farther point blurs by the circle of confusion', async () => {
    const sharp = await spread(2, 0);
    expect(Math.abs((await spread(2, 0.1)) - sharp)).toBeLessThan(0.1);
    // Radius on the focus plane, then in pixels. A uniform disk has variance radius^2 / 4 on each axis.
    const radius = ((0.1 * (4 - 2)) / 4 / (2 * Math.tan((15 * Math.PI) / 180) * 2)) * SIZE;
    const added = (await spread(4, 0.1)) - (await spread(4, 0));
    expect(Math.abs(added / (radius ** 2 / 4) - 1)).toBeLessThan(0.08);
  });
});

describe('denoiser inputs', () => {
  const at = (data: Float32Array, x: number, y: number, channels = 4) =>
    [...data.slice((y * SIZE + x) * channels, (y * SIZE + x) * channels + channels)];
  const close = (got: number[], want: number[]) => want.forEach((value, i) => expect(got[i]).toBeCloseTo(value, 2));

  test('albedo, normal, roughness, distance and material of a surface and of the sky', async () => {
    const view = camera([0, 0, 2], [0, 0, 0], 60);
    const scene = build(view, WHITE_SKY, [
      [facingZ([5, 0, 0], 0.1), matte([1, 0, 0])],
      [facingZ([0, 0, 0], 1), { baseColor: [0.2, 0.4, 0.6], roughness: 0.7, ior: 1 }],
    ]);
    const image = await render(scene, { ...square, samples: 16 });
    close(at(image.albedo, 24, 24), [0.2, 0.4, 0.6]);
    close(at(image.normal, 24, 24), [0, 0, 1, 0.7]);
    expect(at(image.depth, 24, 24, 2)[0]).toBeCloseTo(2, 2);
    expect(at(image.depth, 24, 24, 2)[1]).toBe(1);
    close(at(image.albedo, 1, 1), [1, 1, 1]);
    close(at(image.normal, 1, 1), [0, 0, 0, 0]);
    expect(at(image.depth, 1, 1, 2)[0]).toBe(-1);
  });

  // The denoiser divides by the albedo and multiplies it back: a zero there turns the pixel black.
  test('a path cut before any rough hit leaves a neutral albedo, not black', async () => {
    const scene = build(sphereView, NO_SKY, [
      [ball, glass(1.5)],
      [facingZ([0, 0, -3], 10), matte([0.2, 0.2, 0.2])],
    ]);
    for (const maxBounces of [1, 2]) {
      const image = await render(scene, { ...square, samples: 1, maxBounces });
      let lowest = 1;
      for (let y = 0; y < SIZE; y++) {
        for (let x = 0; x < SIZE; x++) {
          if (onBall(x, y)) lowest = Math.min(lowest, ...at(image.albedo, x, y).slice(0, 3));
        }
      }
      expect([maxBounces, lowest > 0.05]).toEqual([maxBounces, true]);
    }
  });

  test('a mirror is guided by its own normal, with a neutral albedo', async () => {
    const view = camera([0, 0, 2], [0, 0, 0], 30);
    const scene = build(view, WHITE_SKY, [
      [facingZ([0, 0, 0], 4), { baseColor: [1, 0.5, 0.25], metallic: 1, roughness: 0 }],
      [insideOut(facingZ([0, 0, 5], 20)), matte([0.5, 0.5, 0.5])],
    ]);
    const image = await render(scene, { ...square, samples: 16 });
    close(at(image.albedo, 24, 24), [1, 1, 1]);
    // The normal and roughness are those of the mirror itself, like the depth.
    close(at(image.normal, 24, 24), [0, 0, 1, 0]);
    expect(at(image.depth, 24, 24, 2)[0]).toBeCloseTo(2, 2);
  });

  test('textures colour the surface and bend its normal along the tangent', async () => {
    const scene = build(camera([0, 0, 2], [0, 0, 0], 30), WHITE_SKY, [
      [facingZ([0, 0, 0], 4), { ...matte([0.5, 1, 1]), baseColorTexture: 0, normalTexture: 0 }],
    ]);
    const solid = (rgb: number[]) => ({ width: 1, height: 1, data: new Uint8Array([...rgb, 255]) });
    scene.colorImages = [solid([255, 188, 0])];
    // (0.6, 0, 0.8) in tangent space.
    scene.dataImages = [solid([204, 128, 230])];
    const image = await render(scene, { ...square, samples: 16 });
    close(at(image.albedo, 24, 24), [0.5, 0.5, 0]);
    close(at(image.normal, 24, 24), [0.6, 0, 0.8]);
  });
});
