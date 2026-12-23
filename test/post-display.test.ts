import { describe, expect, test } from 'vitest';
import { Bloom } from '../src/post/bloom';
import { Display } from '../src/post/display';
import type { Vec3 } from '../src/types';
import { gpuDevice } from './gpu';
import { read, submit, texture } from './post-gpu';

/** AgX as published by Troy Sobotka, minimal form by Benjamin Wrensch. Rows of the matrices. */
function reference([r, g, b]: Vec3, exposure = 0): Vec3 {
  const scale = 2 ** exposure;
  const inset = [
    [0.842479062253094, 0.0784335999999992, 0.0792237451477643],
    [0.0423282422610123, 0.878468636469772, 0.0791661274605434],
    [0.0423756549057051, 0.0784336, 0.879142973793104],
  ];
  const outset = [
    [1.19687900512017, -0.0980208811401368, -0.0990297440797205],
    [-0.0528968517574562, 1.15190312990417, -0.0989611768448433],
    [-0.0529716355144438, -0.0980434501171241, 1.15107367264116],
  ];
  const apply = (m: number[][], v: number[]) => m.map((row) => row[0]! * v[0]! + row[1]! * v[1]! + row[2]! * v[2]!);
  const curved = apply(inset, [r * scale, g * scale, b * scale]).map((v) => {
    const x = Math.min(Math.max((Math.log2(Math.max(v, 1e-10)) + 12.47393) / 16.5, 0), 1);
    return 15.5 * x ** 6 - 40.14 * x ** 5 + 31.96 * x ** 4 - 6.868 * x ** 3 + 0.4298 * x ** 2 + 0.1191 * x - 0.00232;
  });
  return apply(outset, curved).map((v) => {
    const linear = Math.min(Math.max(v, 0) ** 2.2, 1);
    return 255 * (linear <= 0.0031308 ? 12.92 * linear : 1.055 * linear ** (1 / 2.4) - 0.055);
  }) as Vec3;
}

async function show(width: number, height: number, pixel: (x: number, y: number) => Vec3, settings = {}, size = [width, height], format: 'rgba16float' | 'rgba32float' = 'rgba16float') {
  const data = new Float32Array(width * height * 4).fill(1);
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) data.set(pixel(x, y), (y * width + x) * 4);
  const device = await gpuDevice();
  const target = device.createTexture({
    size: [size[0]!, size[1]!],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const source = await texture(width, height, data, format);
  const display = new Display(device, 'rgba8unorm');
  await submit((encoder) => display.encode(encoder, source, target.createView(), { exposure: 0, bloom: 0, ...settings }));
  return read(target);
}

/** Mean of each channel over the image, which averages the dither away. */
const average = (image: Float32Array): Vec3 =>
  [0, 1, 2].map((c) => image.reduce((sum, v, i) => (i % 4 === c ? sum + v : sum), 0) / (image.length / 4)) as Vec3;

const uniformColour = async (colour: Vec3, exposure = 0) => average(await show(64, 64, () => colour, { exposure }));

describe('Display', () => {
  const colours: Vec3[] = [
    [0.18, 0.18, 0.18],
    [1, 1, 1],
    [0.5, 0.2, 0.05],
    [20, 0, 0],
    [0, 8, 0],
    [0.1, 0.1, 30],
    [500, 400, 100],
  ];
  test.each(colours)('tone maps %f %f %f with AgX', async (...colour) => {
    const expected = reference(colour as Vec3);
    (await uniformColour(colour as Vec3)).forEach((v, c) => expect(Math.abs(v - expected[c]!)).toBeLessThan(0.6));
  });

  test('middle grey stays near middle grey and black stays black', async () => {
    const [grey] = await uniformColour([0.18, 0.18, 0.18]);
    // 18 % reflectance is 118 in sRGB.
    expect(Math.abs(grey! - 118)).toBeLessThan(12);
    expect(Math.max(...(await show(64, 64, () => [0, 0, 0])).filter((_, i) => i % 4 !== 3))).toBeLessThanOrEqual(1);
  });

  test('a very bright red desaturates without turning into a primary or changing hue', async () => {
    let previous = 0;
    for (const level of [0.5, 2, 8, 32, 128]) {
      const [r, g, b] = await uniformColour([level, 0.02 * level, 0.02 * level]);
      expect(r).toBeGreaterThanOrEqual(previous);
      expect(r).toBeGreaterThan(g);
      expect(Math.abs(g - b)).toBeLessThan(12);
      previous = r;
    }
    const [, g, b] = await uniformColour([128, 2.56, 2.56]);
    expect(Math.min(g, b)).toBeGreaterThan(80);
  });

  test('one stop of exposure doubles the input', async () => {
    const raised = await uniformColour([0.1, 0.2, 0.3], 1);
    (await uniformColour([0.2, 0.4, 0.6])).forEach((v, c) => expect(Math.abs(v - raised[c]!)).toBeLessThan(0.1));
  });

  test('a shallow gradient shows no band', async () => {
    const level = (x: number) => 0.18 + (x / 256) * 0.004;
    const image = await show(256, 64, (x) => [level(x), level(x), level(x)]);
    for (let x = 0; x < 256; x++) {
      let column = 0;
      for (let y = 0; y < 64; y++) column += image[(y * 256 + x) * 4]! / 64;
      expect(Math.abs(column - reference([level(x), level(x), level(x)])[0])).toBeLessThan(0.3);
    }
  });

  test('a smaller source is upscaled smoothly and keeps flat areas exact', async () => {
    const image = await show(32, 16, (x) => (x < 16 ? [0.05, 0.05, 0.05] : [0.5, 0.5, 0.5]), {}, [96, 48]);
    const at = (x: number) => image[(24 * 96 + x) * 4]!;
    expect(Math.abs(at(10) - reference([0.05, 0.05, 0.05])[0])).toBeLessThan(1.5);
    expect(Math.abs(at(85) - reference([0.5, 0.5, 0.5])[0])).toBeLessThan(1.5);
    for (let x = 46; x < 50; x++) expect(at(x + 1)).toBeGreaterThanOrEqual(at(x) - 1);
  });

  test('shows a float32 source, as the accumulation is', async () => {
    const image = await show(64, 64, () => [0.5, 0.2, 0.05], { bloom: 0.04 }, [64, 64], 'rgba32float');
    average(image).forEach((v, c) => expect(Math.abs(v - reference([0.5, 0.2, 0.05])[c]!)).toBeLessThan(0.6));
  });

  test('bloom spreads light around a bright spot', async () => {
    const spot = (x: number, y: number): Vec3 => (Math.hypot(x - 64, y - 64) < 3 ? [200, 200, 200] : [0, 0, 0]);
    const at = (image: Float32Array) => image[(64 * 128 + 76) * 4]!;
    expect(at(await show(128, 128, spot))).toBeLessThanOrEqual(1);
    expect(at(await show(128, 128, spot, { bloom: 0.04 }))).toBeGreaterThan(10);
  });
});

describe('Bloom', () => {
  test('keeps the total energy', async () => {
    const data = new Float32Array(128 * 128 * 4);
    data.set([1000, 500, 250, 1], (64 * 128 + 64) * 4);
    const device = await gpuDevice();
    const source = await texture(128, 128, data);
    const bloom = new Bloom(device);
    const result = await submit((encoder) => {
      const pass = encoder.beginComputePass();
      const output = bloom.encode(pass, source);
      pass.end();
      return output;
    });
    average(await read(result)).forEach((v, c) => expect((v * 128 * 128) / data[(64 * 128 + 64) * 4 + c]!).toBeCloseTo(1, 1));
  });
});
