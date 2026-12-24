import { describe, expect, test } from 'vitest';
import { toHalf } from '../src/light/half';
import { Accumulator } from '../src/render/accumulator';
import { cameraUniform } from '../src/render/camera';
import { PathTracer } from '../src/render/path-tracer';
import { cornell } from '../src/scene/demos/cornell';
import { shader } from '../src/shaders/compose';
import { compute, gpuDevice } from './gpu';
import { readTexture, sceneGpu } from './render-harness';

/** A frame of radiance `value(x, y)`. */
async function frame(width: number, height: number, value: (x: number, y: number) => number) {
  const device = await gpuDevice();
  const texture = device.createTexture({
    size: [width, height],
    format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const texels = Uint16Array.from({ length: width * height * 4 }, (_, i) => toHalf(value((i >> 2) % width, Math.floor((i >> 2) / width))));
  device.queue.writeTexture({ texture }, texels, { bytesPerRow: width * 8 }, [width, height]);
  return { radiance: texture, albedo: texture, normal: texture };
}

/** The offset the tracer gives to sample `index`, as the module says. */
async function offset(index: number): Promise<[number, number]> {
  const code = `${shader('rng')}
    @group(3) @binding(0) var<storage, read_write> out: vec2f;
    @compute @workgroup_size(1) fn main() { out = rng_offset(${index}u); }`;
  const [x, y] = new Float32Array(await compute({ code, outputBytes: 8, workgroups: [1] }));
  return [x!, y!];
}

/** The picture of one sample: the red of each pixel. */
async function shared(width: number, height: number, value: (x: number, y: number) => number, index: number) {
  const device = await gpuDevice();
  const accumulator = new Accumulator(device, width, height);
  const encoder = device.createCommandEncoder();
  accumulator.encode(encoder, await frame(width, height, value), 1, index);
  device.queue.submit([encoder.finish()]);
  const picture = await readTexture(accumulator.picture);
  accumulator.destroy();
  return picture.filter((_, i) => i % 4 === 0);
}

describe('each sample serves every pixel its filter reaches', () => {
  test.each([0, 7, 123])('a flat image stays flat, borders included (sample %i)', async (index) => {
    const picture = await shared(11, 9, () => 3, index);
    picture.forEach((value) => expect(value).toBeCloseTo(3, 5));
  });

  // Weights in closed form: the gaussian of the pixel filter at the distance of the sample, cut at 1.5 pixels, over
  // their sum. The two outer rings keep their own sample: with part of their window outside, sharing would be biased.
  const ring = (x: number, y: number) => Math.min(x, y) < 2 || Math.max(x, y) > 6;
  test.each([
    [7, 4, 4],
    [123, 0, 0],
    [3, 6, 2],
  ])('one bright pixel spreads as the weights say (sample %i at %i %i)', async (index, px, py) => {
    const [dx, dy] = await offset(index);
    expect(Math.hypot(dx, dy)).toBeLessThan(1.5);
    const weight = (kx: number, ky: number) => {
      const r2 = (kx + dx) ** 2 + (ky + dy) ** 2;
      return r2 > 2.25 ? 0 : Math.exp(-2 * r2);
    };
    let sum = 0;
    for (let v = -2; v <= 2; v++) for (let u = -2; u <= 2; u++) sum += weight(u, v);
    const value = (x: number, y: number) => (x === px && y === py ? 64 : 0);
    const picture = await shared(9, 9, value, index);
    let energy = 0;
    for (let y = 0; y < 9; y++) {
      for (let x = 0; x < 9; x++) {
        const expected = ring(x, y) ? value(x, y) : (64 * weight(px - x, py - y)) / sum;
        expect(picture[y * 9 + x], `pixel ${x} ${y}`).toBeCloseTo(expected, 3);
        energy += picture[y * 9 + x]!;
      }
    }
    // Away from the ring nothing is lost: the weights a sample gets from all the pixels add up to 1.
    if (px === 4) expect(energy).toBeCloseTo(64, 3);
  });
});

describe('a render', () => {
  const [width, height, long] = [48, 48, 4096];

  test('the shared mean tends to the plain one and is far less noisy, and the plain one is untouched', async () => {
    const device = await gpuDevice();
    const scene = cornell();
    const tracer = await PathTracer.create(device, await sceneGpu(scene), width, height);
    const camera = cameraUniform(scene.camera, width, height);
    const render = async (first: number, samples: number, share: boolean) => {
      const accumulator = new Accumulator(device, width, height);
      const step = share ? 1 : 64;
      for (let sample = 0; sample < samples; sample += step) {
        const encoder = device.createCommandEncoder();
        const count = Math.min(step, samples - sample);
        tracer.encode(encoder, { camera, firstSample: first + sample, samples: count });
        accumulator.encode(encoder, tracer, count, share ? first + sample : undefined);
        device.queue.submit([encoder.finish()]);
      }
      const images = [await readTexture(accumulator.radiance), share ? await readTexture(accumulator.picture) : undefined];
      accumulator.destroy();
      return images as [Float32Array, Float32Array];
    };
    const [reference] = await render(1 << 20, long, false);
    const shown = (x: number) => (x / (1 + x)) ** (1 / 2.2);
    const error = (image: Float32Array) =>
      image.reduce((sum, v, i) => (i % 4 === 3 ? sum : sum + (shown(v) - shown(reference[i]!)) ** 2), 0);
    const [plain, picture] = await render(0, 16, true);
    expect(error(picture) / error(plain)).toBeLessThan(0.6);

    const [alone, converged] = await render(0, 1024, true);
    // Linear: a clamp would count the noise of one against the other.
    const mean = (image: Float32Array) => image.reduce((sum, v, i) => (i % 4 === 3 ? sum : sum + v), 0);
    expect(mean(converged) / mean(alone)).toBeCloseTo(1, 2);
    expect(error(converged)).toBeLessThan(1.2 * error(alone));

    // Independent pixels for the denoisers: the same bytes as when nothing is shared.
    const separate = new Accumulator(device, width, height);
    const both = new Accumulator(device, width, height);
    for (let sample = 0; sample < 3; sample++) {
      const encoder = device.createCommandEncoder();
      tracer.encode(encoder, { camera, firstSample: sample, samples: 1 });
      separate.encode(encoder, tracer, 1);
      both.encode(encoder, tracer, 1, sample);
      device.queue.submit([encoder.finish()]);
    }
    expect(await readTexture(both.radiance)).toEqual(await readTexture(separate.radiance));
  });

  test('a frame of several samples cannot be shared: they do not have the same offset', async () => {
    const device = await gpuDevice();
    const accumulator = new Accumulator(device, 4, 4);
    const inputs = await frame(4, 4, () => 1);
    expect(() => accumulator.encode(device.createCommandEncoder(), inputs, 2, 0)).toThrow('one sample');
    accumulator.destroy();
  });
});

// What a weight between the picture and a denoised one needs: the variance of the picture, from its own samples.
test('the alpha of the picture is the mean squared luminance of what each sample brought', async () => {
  const device = await gpuDevice();
  const accumulator = new Accumulator(device, 7, 7);
  for (const [index, level] of [1, 3].entries()) {
    const encoder = device.createCommandEncoder();
    accumulator.encode(encoder, await frame(7, 7, () => level), 1, index);
    device.queue.submit([encoder.finish()]);
  }
  const picture = await readTexture(accumulator.picture);
  for (let i = 0; i < picture.length; i += 4) {
    expect(picture[i]).toBeCloseTo(2, 4);
    expect(picture[i + 3]).toBeCloseTo(5, 4);
  }
  accumulator.destroy();
});
