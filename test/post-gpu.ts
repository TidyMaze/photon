import { fromHalf, toHalf } from '../src/light/half';
import { gpuDevice } from './gpu';

type Format = 'rgba16float' | 'rg32float' | 'rgba32float' | 'rgba8unorm';

const signedHalf = (v: number) => (Number.isNaN(v) ? 0x7e00 : !Number.isFinite(v) ? 0x7c00 : toHalf(Math.abs(v)) | (v < 0 ? 0x8000 : 0));
const unhalf = (h: number) => ((h & 0x7c00) === 0x7c00 ? (h & 0x3ff ? NaN : Infinity) : fromHalf(h & 0x7fff)) * (h & 0x8000 ? -1 : 1);

export async function texture(width: number, height: number, data: Float32Array, format: Format = 'rgba16float') {
  const device = await gpuDevice();
  const result = device.createTexture({
    size: [width, height],
    format,
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
  });
  const bytes = format === 'rgba16float' ? Uint16Array.from(data, signedHalf) : data;
  const bytesPerRow = data.length * (format === 'rgba16float' ? 2 : 4) / height;
  device.queue.writeTexture({ texture: result }, bytes as Uint16Array<ArrayBuffer>, { bytesPerRow }, [width, height]);
  return result;
}

/** All channels of an rgba16float or rgba8unorm texture, row after row. */
export async function read(source: GPUTexture): Promise<Float32Array> {
  const device = await gpuDevice();
  const { width, height, format } = source;
  const texel = format === 'rgba16float' ? 8 : 4;
  const bytesPerRow = Math.ceil((width * texel) / 256) * 256;
  const buffer = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture: source }, { buffer, bytesPerRow }, [width, height]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const mapped = buffer.getMappedRange();
  const out = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    const at = y * bytesPerRow;
    if (texel === 8) out.set(Array.from(new Uint16Array(mapped, at, width * 4), unhalf), y * width * 4);
    else out.set(new Uint8Array(mapped, at, width * 4), y * width * 4);
  }
  buffer.destroy();
  return out;
}

/** Encodes, submits, and throws on any validation error. */
export async function submit<T>(record: (encoder: GPUCommandEncoder) => T): Promise<T> {
  const device = await gpuDevice();
  device.pushErrorScope('validation');
  const encoder = device.createCommandEncoder();
  const result = record(encoder);
  device.queue.submit([encoder.finish()]);
  const error = await device.popErrorScope();
  if (error) throw new Error(error.message);
  return result;
}

export function seeded(seed: number): () => number {
  let state = seed;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state >>> 8) / 2 ** 24;
  };
}
