import { describe, expect, it } from 'vitest';
import { meanLuminance, median, relMse, slope, timeToError } from '../src/metrics';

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
