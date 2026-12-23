import { describe, expect, test } from 'vitest';
import { uploadTextures } from '../src/scene/textures';
import type { RawImage } from '../src/types';
import { gpuDevice } from './gpu';

function image(width: number, height: number, pixel: (x: number, y: number) => number[]): RawImage {
  const data = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) data.set(pixel(x, y), (y * width + x) * 4);
  return { width, height, data };
}

async function readLevel(texture: GPUTexture, level: number, layer: number): Promise<Uint8Array> {
  const device = await gpuDevice();
  const width = Math.max(1, texture.width >> level);
  const height = Math.max(1, texture.height >> level);
  const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
  const buffer = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer(
    { texture, mipLevel: level, origin: { x: 0, y: 0, z: layer } },
    { buffer, bytesPerRow },
    [width, height],
  );
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const padded = new Uint8Array(buffer.getMappedRange());
  const out = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) out.set(padded.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4);
  return out;
}

const checker = image(2, 2, (x, y) => ((x + y) % 2 ? [255, 255, 255, 255] : [0, 0, 0, 255]));

async function upload(images: RawImage[], format: 'rgba8unorm-srgb' | 'rgba8unorm'): Promise<GPUTexture> {
  const device = await gpuDevice();
  device.pushErrorScope('validation');
  const texture = uploadTextures(device, images, format);
  expect((await device.popErrorScope())?.message).toBeUndefined();
  return texture;
}

describe('uploadTextures', () => {
  test('sRGB mips are averaged in linear light', async () => {
    const texture = await upload([checker], 'rgba8unorm-srgb');
    const [red] = await readLevel(texture, 1, 0);
    // Half of white in linear light encodes to 188, the average of the encoded bytes would be 128.
    expect(Math.abs(red! - 188)).toBeLessThanOrEqual(1);
  });

  test('data mips are averaged as stored', async () => {
    const texture = await upload([checker], 'rgba8unorm');
    const [red] = await readLevel(texture, 1, 0);
    expect(Math.abs(red! - 128)).toBeLessThanOrEqual(1);
  });

  test('layers share one power-of-two size and have a full mip chain', async () => {
    const solid = image(5, 3, () => [10, 200, 30, 255]);
    const texture = await upload([checker, solid], 'rgba8unorm');
    expect([texture.width, texture.height, texture.depthOrArrayLayers, texture.mipLevelCount]).toEqual([8, 8, 2, 4]);
    expect([...(await readLevel(texture, 0, 1)).subarray(0, 4)]).toEqual([10, 200, 30, 255]);
    expect([...(await readLevel(texture, 3, 1))]).toEqual([10, 200, 30, 255]);
  });

  test('an image of the common size keeps its texels and their orientation', async () => {
    const gradient = image(4, 4, (x, y) => [x * 60, y * 60, 0, 255]);
    const texture = await upload([gradient], 'rgba8unorm-srgb');
    expect([...(await readLevel(texture, 0, 0))]).toEqual([...gradient.data]);
  });

  test('no layer is larger than 2048', async () => {
    const texture = await upload([image(3000, 2, () => [1, 2, 3, 255])], 'rgba8unorm');
    expect(texture.width).toBe(2048);
  });

  test('no image gives a valid 1x1 texture', async () => {
    const texture = await upload([], 'rgba8unorm-srgb');
    expect([texture.width, texture.height, texture.depthOrArrayLayers]).toEqual([1, 1, 1]);
  });

  test('one image more than the array layers of the device is refused', async () => {
    const device = await gpuDevice();
    const limit = device.limits.maxTextureArrayLayers;
    const images = Array.from({ length: limit + 1 }, () => image(1, 1, () => [0, 0, 0, 255]));
    expect(() => uploadTextures(device, images, 'rgba8unorm')).toThrow(
      `it has too many textures (${limit + 1}, this graphics card takes ${limit})`,
    );
    const texture = await upload(images.slice(1), 'rgba8unorm');
    expect(texture.depthOrArrayLayers).toBe(limit);
  });
});
