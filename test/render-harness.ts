import { readFileSync } from 'node:fs';
import { buildBvhDirect } from '../src/bvh/build';
import { fromHalf } from '../src/light/half';
import { Accumulator } from '../src/render/accumulator';
import { cameraUniform } from '../src/render/camera';
import { PathTracer } from '../src/render/path-tracer';
import { createSceneGpu } from '../src/render/scene-gpu';
import type { SceneData, Vec3 } from '../src/types';
import { gpuDevice } from './gpu';

const BYTES_PER_TEXEL: Partial<Record<GPUTextureFormat, number>> = { rgba16float: 8, rgba32float: 16, rg32float: 8 };

/** The texels of a float texture, `channels` numbers each, row by row. */
export async function readTexture(texture: GPUTexture): Promise<Float32Array> {
  const device = await gpuDevice();
  const { width, height, format } = texture;
  const size = BYTES_PER_TEXEL[format]!;
  const bytesPerRow = Math.ceil((width * size) / 256) * 256;
  const buffer = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [width, height]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const bytes = buffer.getMappedRange();
  const channels = format === 'rg32float' ? 2 : 4;
  const out = new Float32Array(width * height * channels);
  for (let y = 0; y < height; y++) {
    const row =
      format === 'rgba16float'
        ? Array.from(new Uint16Array(bytes, y * bytesPerRow, width * channels), fromHalf)
        : new Float32Array(bytes, y * bytesPerRow, width * channels);
    out.set(row, y * width * channels);
  }
  buffer.destroy();
  return out;
}

const WASM = readFileSync(new URL('../crates/photon-bvh/pkg/photon_bvh_bg.wasm', import.meta.url));

/** The Node tests have no Worker: the BVH is built in place. */
export const sceneGpu = async (scene: SceneData) =>
  createSceneGpu(await gpuDevice(), scene, async (positions, indices) => buildBvhDirect(WASM, positions, indices));

export interface Options {
  width: number;
  height: number;
  /** Samples per pixel, rendered 64 at a time. */
  samples: number;
  maxBounces?: number;
  clamp?: number;
}

export interface Image {
  width: number;
  /** RGBA means over all frames. */
  radiance: Float32Array;
  albedo: Float32Array;
  normal: Float32Array;
  /** Distance and material of the last frame. */
  depth: Float32Array;
}

export async function render(scene: SceneData, { width, height, samples, maxBounces, clamp }: Options): Promise<Image> {
  const device = await gpuDevice();
  const gpu = await sceneGpu(scene);
  const tracer = await PathTracer.create(device, gpu, width, height);
  const accumulator = new Accumulator(device, width, height);
  const camera = cameraUniform(scene.camera, width, height);
  const perFrame = Math.min(samples, 64);
  device.pushErrorScope('validation');
  for (let firstSample = 0; firstSample < samples; firstSample += perFrame) {
    const encoder = device.createCommandEncoder();
    tracer.encode(encoder, { camera, firstSample, samples: perFrame, maxBounces, clamp });
    accumulator.encode(encoder, tracer, perFrame);
    device.queue.submit([encoder.finish()]);
  }
  const error = await device.popErrorScope();
  if (error) throw new Error(error.message);
  const image = {
    width,
    radiance: await readTexture(accumulator.radiance),
    albedo: await readTexture(accumulator.albedo),
    normal: await readTexture(accumulator.normal),
    depth: await readTexture(tracer.depth),
  };
  accumulator.destroy();
  tracer.destroy();
  gpu.destroy();
  return image;
}

/** Mean of the RGB of the pixels `keep` selects. */
export function meanColour(data: Float32Array, width: number, keep: (x: number, y: number) => boolean = () => true): Vec3 {
  const sum: Vec3 = [0, 0, 0];
  let count = 0;
  for (let i = 0; i < data.length / 4; i++) {
    if (!keep(i % width, Math.floor(i / width))) continue;
    count++;
    for (let c = 0; c < 3; c++) sum[c]! += data[i * 4 + c]!;
  }
  return [sum[0] / count, sum[1] / count, sum[2] / count];
}
