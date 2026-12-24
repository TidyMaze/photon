import { describe, expect, it } from 'vitest';
import { blur, meanLuminance, median, relMse, slope, timeToError } from '../src/metrics';

const rgb = (...pixels: number[]) => new Float32Array(pixels.flatMap((v) => [v, v, v]));

describe('relMse', () => {
  it('is zero for identical images', () => {
    expect(relMse(rgb(1, 2), rgb(1, 2))).toBe(0);
  });
  it('is the squared error over the squared reference plus 0.01, averaged', () => {
    // Pixel 0: 1 / (1 + 0.01). Pixel 1: 0.
    expect(relMse(rgb(2, 5), rgb(1, 5))).toBeCloseTo(1 / 1.01 / 2, 10);
  });
  it('trims the worst pixels', () => {
    const image = rgb(...Array.from({ length: 1000 }, (_, i) => (i === 7 ? 1000 : 2)));
    const reference = rgb(...new Array(1000).fill(1));
    expect(relMse(image, reference, 0.001)).toBeCloseTo(1 / 1.01, 10);
    expect(relMse(image, reference)).toBeGreaterThan(900);
  });
  it('rejects images of different sizes', () => {
    expect(() => relMse(rgb(1), rgb(1, 2))).toThrow();
  });
});

describe('timing', () => {
  it('takes the median of odd and even counts without reordering the input', () => {
    const values = [5, 1, 3];
    expect(median(values)).toBe(3);
    expect(median([4, 1, 3, 2])).toBe(2.5);
    expect(values).toEqual([5, 1, 3]);
  });
  it('removes the fixed cost with the slope of two timings', () => {
    expect(slope({ samples: 64, ms: 500 + 64 * 3 }, { samples: 320, ms: 500 + 320 * 3 })).toBeCloseTo(3, 10);
  });
  it('interpolates the time to an error in log-log space', () => {
    const curve = [{ ms: 10, error: 1 }, { ms: 1000, error: 0.01 }];
    expect(timeToError(curve, 0.1)).toBeCloseTo(100, 8);
    expect(timeToError(curve, 0.001)).toBeNull();
  });
  it('averages Rec.709 luminance', () => {
    expect(meanLuminance(new Float32Array([1, 0, 0, 0, 1, 0]))).toBeCloseTo((0.2126 + 0.7152) / 2, 6);
  });
});

describe('blur', () => {
  // Gaussian of 1 pixel, cut at 3: what the eye does to noise that neighbours share.
  const kernel = [-3, -2, -1, 0, 1, 2, 3].map((x) => Math.exp((-x * x) / 2));
  const total = kernel.reduce((sum, k) => sum + k);
  const at = (image: Float32Array, x: number, y: number, c = 0) => image[(y * 9 + x) * 3 + c]!;

  it('leaves a flat image as it is, borders included', () => {
    blur(rgb(...new Array(63).fill(2)), 9, 7).forEach((value) => expect(value).toBeCloseTo(2, 5));
  });
  it('spreads one bright pixel as the gaussian does, each channel on its own, and keeps its energy', () => {
    const image = new Float32Array(9 * 9 * 3);
    image[(4 * 9 + 4) * 3 + 1] = 100;
    const out = blur(image, 9, 9);
    expect(at(out, 5, 2, 1)).toBeCloseTo((100 * kernel[4]! * kernel[1]!) / total ** 2, 4);
    expect(at(out, 5, 2, 0)).toBe(0);
    expect(out.reduce((sum, v) => sum + v, 0)).toBeCloseTo(100, 4);
  });
  it('rejects an image that is not of that size', () => {
    expect(() => blur(rgb(1, 2), 3, 1)).toThrow('size');
  });
});
