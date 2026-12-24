/** Images are linear RGB, 3 floats per pixel. */

/** `image` after a gaussian of sigma 1 pixel, cut at 3: noise that neighbours share does not average out there. */
export function blur(image: Float32Array, width: number, height: number): Float32Array {
  if (image.length !== width * height * 3) throw new Error(`Not the size of ${width} by ${height}: ${image.length}`);
  const weights = [-3, -2, -1, 0, 1, 2, 3].map((x) => Math.exp((-x * x) / 2));
  const total = weights.reduce((sum, w) => sum + w);
  /** Along the axis of `count` pixels that are `step` floats apart. The border repeats. */
  const along = (source: Float32Array, step: number, count: number) =>
    source.map((_, i) => {
      const at = Math.floor(i / step) % count;
      let value = 0;
      for (let k = -3; k <= 3; k++) value += weights[k + 3]! * source[i + (Math.min(count - 1, Math.max(0, at + k)) - at) * step]!;
      return value / total;
    });
  return along(along(image, 3, width), 3 * width, height);
}

export function relMse(image: Float32Array, reference: Float32Array, trimmedShare = 0): number {
  if (image.length !== reference.length) throw new Error(`Image sizes differ: ${image.length} and ${reference.length}`);
  const errors = new Float64Array(image.length / 3);
  for (let i = 0; i < image.length; i++) {
    const difference = image[i]! - reference[i]!;
    errors[(i / 3) | 0]! += (difference * difference) / (reference[i]! * reference[i]! + 0.01) / 3;
  }
  const kept = errors.sort().subarray(0, errors.length - Math.floor(errors.length * trimmedShare));
  return kept.reduce((sum, error) => sum + error, 0) / kept.length;
}

export function median(values: number[]): number {
  const sorted = [...values].sort((a, b) => a - b);
  const middle = sorted.length >> 1;
  return sorted.length % 2 ? sorted[middle]! : (sorted[middle - 1]! + sorted[middle]!) / 2;
}

/** Milliseconds per sample, free of whatever both renders paid once. */
export function slope(a: { samples: number; ms: number }, b: { samples: number; ms: number }): number {
  return (b.ms - a.ms) / (b.samples - a.samples);
}

/** Time at which a curve of growing times reaches an error, in log-log space. Null when it never does. */
export function timeToError(curve: { ms: number; error: number }[], target: number): number | null {
  for (let i = 1; i < curve.length; i++) {
    const [a, b] = [curve[i - 1]!, curve[i]!];
    if (a.error >= target && b.error <= target) {
      const t = Math.log(a.error / target) / Math.log(a.error / b.error);
      return a.ms * (b.ms / a.ms) ** t;
    }
  }
  return null;
}

export function meanLuminance(image: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < image.length; i += 3) sum += 0.2126 * image[i]! + 0.7152 * image[i + 1]! + 0.0722 * image[i + 2]!;
  return sum / (image.length / 3);
}
