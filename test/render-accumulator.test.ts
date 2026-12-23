import { expect, test } from 'vitest';
import { Accumulator } from '../src/render/accumulator';
import { toHalf } from '../src/light/half';
import { gpuDevice } from './gpu';
import { readTexture } from './render-harness';

const SIZE = 8;

async function frame(radiance: number, albedo: number, normal: number) {
  const device = await gpuDevice();
  const texture = (value: number) => {
    const created = device.createTexture({
      size: [SIZE, SIZE],
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    const texels = new Uint16Array(SIZE * SIZE * 4).fill(toHalf(value));
    device.queue.writeTexture({ texture: created }, texels, { bytesPerRow: SIZE * 8 }, [SIZE, SIZE]);
    return created;
  };
  return { radiance: texture(radiance), albedo: texture(albedo), normal: texture(normal) };
}

test('the accumulator holds the mean of its samples and restarts after reset', async () => {
  const device = await gpuDevice();
  const accumulator = new Accumulator(device, SIZE, SIZE);
  const add = async (values: [number, number, number], samples: number) => {
    const encoder = device.createCommandEncoder();
    accumulator.encode(encoder, await frame(...values), samples);
    device.queue.submit([encoder.finish()]);
  };
  const last = async () => {
    const textures = [accumulator.radiance, accumulator.albedo, accumulator.normal];
    return Promise.all(textures.map(async (texture) => (await readTexture(texture)).at(-4)));
  };

  await add([1, 2, 3], 1);
  await add([4, 8, 1], 2);
  await add([9, 0, 0], 1);
  expect(accumulator.samples).toBe(4);
  const mean = await last();
  [4.5, 4.5, 1.25].forEach((value, i) => expect(mean[i]).toBeCloseTo(value, 5));
  expect(accumulator.radiance.format).toBe('rgba32float');

  accumulator.reset();
  expect(accumulator.samples).toBe(0);
  await add([3, 0.5, 0], 1);
  expect(await last()).toEqual([3, 0.5, 0]);
  accumulator.destroy();
});
