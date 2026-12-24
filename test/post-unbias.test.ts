import { describe, expect, test } from 'vitest';
import { Unbias } from '../src/post/unbias';
import { storageTexture } from '../src/post/pipeline';
import { gpuDevice } from './gpu';
import { read, submit, texture } from './post-gpu';

const [width, height, samples] = [9, 9, 64];

/** Red channel of the output, the picture given as a level and the variance of its samples. */
async function mixed(denoised: (i: number) => number, picture: (i: number) => [level: number, variance: number]) {
  const device = await gpuDevice();
  const a = new Float32Array(width * height * 4);
  const b = new Float32Array(width * height * 4);
  for (let i = 0; i < width * height; i++) {
    const [level, variance] = picture(i);
    a.fill(denoised(i), 4 * i, 4 * i + 3);
    b.fill(level, 4 * i, 4 * i + 3);
    b[4 * i + 3] = level * level + variance;
  }
  const inputs = [await texture(width, height, a), await texture(width, height, b, 'rgba32float')] as const;
  const output = storageTexture(device, width, height, 'rgba16float');
  const unbias = new Unbias(device);
  await submit((encoder) => unbias.encode(encoder, ...inputs, samples, output));
  const out = await read(output);
  unbias.destroy();
  return Array.from({ length: width * height }, (_, i) => out[4 * i]!);
}

describe('the denoised picture brought back towards the mean', () => {
  test('stays where it is within the noise of the mean', async () => {
    // Variance of one sample: that of the mean, (0.1)^2, is as large as the gap.
    const out = await mixed(() => 0.5, (i) => [i % 2 ? 0.6 : 0.4, 0.01 * (samples - 1)]);
    for (const value of out) expect(value).toBeCloseTo(0.5, 3);
  });

  test('takes the mean where the gap is far above its noise', async () => {
    const out = await mixed(() => 0.5, () => [1, 0]);
    for (const value of out) expect(value).toBeCloseTo(1, 3);
  });

  test('a firefly, all of its pixel from one sample, does not come back', async () => {
    const [firefly, level] = [(9 * 9) >> 1, 1000 / samples];
    // One sample of 1000 among 64: the mean of squares is 1000^2 / 64.
    const out = await mixed(() => 0.1, (i) => (i === firefly ? [level, (1000 * 1000) / samples - level * level] : [0.1, 0]));
    expect(out[firefly]).toBeLessThan(0.2);
  });

  test('a biased edge does not bring grain into the flat area beside it', async () => {
    const edge = (i: number) => i % width >= 6;
    const out = await mixed(
      (i) => (edge(i) ? 3 : 0.5),
      // The flat area: as far as its noise explains. The bright one: far above it.
      (i) => (edge(i) ? [8, 0] : [i % 2 ? 0.56 : 0.44, 0.0036 * (samples - 1)]),
    );
    for (const [i, value] of out.entries()) expect(value, `pixel ${i}`).toBeCloseTo(edge(i) ? 8 : 0.5, 2);
  });

  // Half of such gaps are above their noise by chance: a weight there is grain.
  test('a gap at the level of the noise, by a bright edge, gets next to no weight', async () => {
    const edge = (i: number) => i % width >= 6;
    const gap = 0.02;
    // The variance of the mean: two thirds of the squared gap.
    const variance = (2 / 3) * gap * gap;
    const out = await mixed(
      (i) => (edge(i) ? 3 : 0.5),
      (i) => (edge(i) ? [8, 0] : [0.5 + gap, variance * (samples - 1)]),
    );
    for (const [i, value] of out.entries()) if (!edge(i)) expect((value - 0.5) / gap, `pixel ${i}`).toBeLessThan(0.05);
  });
});
