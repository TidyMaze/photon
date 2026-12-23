import { describe, expect, test } from 'vitest';
import type { Vec3 } from '../src/types';
import { cornell } from '../src/scene/demos/cornell';
import { cameraUniform } from '../src/render/camera';
import { createPathQueues, maxQueuePixels, PathTracer } from '../src/render/path-tracer';
import { gpuDevice } from './gpu';
import { readTexture, render, sceneGpu } from './render-harness';
import { build, camera, NO_SKY, room } from './render-scenes';

// Paths wait in a queue between dispatches. In a closed white room of glowing walls each sample of each pixel
// gathers exactly one unit per wall it meets, so a path lost or counted twice shows in its pixel.
describe('paths queued between dispatches', () => {
  // Textured emission keeps the walls out of the light list: no light sampling, no weights, no noise.
  const walls = { baseColor: [1, 1, 1] as Vec3, emissive: [1, 1, 1] as Vec3, emissiveTexture: 0, roughness: 1, ior: 1 };
  const scene = build(camera([0, 0, 0.5], [0.3, 0.2, -1], 60), NO_SKY, room().map((face) => [face, walls]));
  scene.colorImages = [{ width: 1, height: 1, data: new Uint8Array([255, 255, 255, 255]) }];

  // 851 pixels: neither side is a multiple of a workgroup. Roulette only starts after the third bounce.
  test.each([1, 5])('every pixel gets all of its %i samples once', async (samples) => {
    const image = await render(scene, { width: 37, height: 23, samples, maxBounces: 2 });
    const values = image.radiance.filter((_, i) => i % 4 !== 3);
    expect([Math.min(...values), Math.max(...values)]).toEqual([expect.closeTo(3, 2), expect.closeTo(3, 2)]);
    expect(image.albedo.every((value) => Math.abs(value - 1) < 2e-2)).toBe(true);
    expect(image.depth.filter((_, i) => i % 2 === 0).every((distance) => distance > 0)).toBe(true);
  });
});

// The viewer runs one preview scale at a time: its tracers can wait in the same two buffers.
describe('queues shared between tracers', () => {
  test('two sizes run in turn give the images of separate tracers, without queues of their own', async () => {
    const device = await gpuDevice();
    const scene = cornell();
    const gpu = await sceneGpu(scene);
    const queues = createPathQueues(device, 48 * 48);
    const storage: number[] = [];
    const create = device.createBuffer;
    device.createBuffer = (descriptor) => {
      if (descriptor.usage & GPUBufferUsage.STORAGE) storage.push(descriptor.size);
      return create.call(device, descriptor);
    };
    const sizes = [[48, 48], [31, 23]] as const;
    const shared: PathTracer[] = [];
    const separate: PathTracer[] = [];
    try {
      for (const [width, height] of sizes) shared.push(await PathTracer.create(device, gpu, width, height, { queues }));
      // Only the dispatch arguments.
      expect(storage).toEqual([12, 12]);
      for (const [width, height] of sizes) separate.push(await PathTracer.create(device, gpu, width, height));
    } finally {
      device.createBuffer = create;
    }
    for (const firstSample of [0, 1, 2]) {
      const encoder = device.createCommandEncoder();
      sizes.forEach(([width, height], i) => {
        const camera = cameraUniform(scene.camera, width, height);
        shared[i]!.encode(encoder, { camera, firstSample, samples: 1 });
        separate[i]!.encode(encoder, { camera, firstSample, samples: 1 });
      });
      device.queue.submit([encoder.finish()]);
      for (const i of [0, 1]) {
        expect(await readTexture(shared[i]!.radiance)).toEqual(await readTexture(separate[i]!.radiance));
      }
    }
  });

  test('queues too small for the image are refused', async () => {
    const device = await gpuDevice();
    const gpu = await sceneGpu(cornell());
    await expect(PathTracer.create(device, gpu, 48, 48, { queues: createPathQueues(device, 100) })).rejects.toThrow('too small');
  });
});

// A queue holds a 16 byte header and 128 bytes per pixel.
test('the largest queue that fits a binding', () => {
  expect(maxQueuePixels(128 * 1024 * 1024)).toBe(1024 * 1024 - 1);
});
