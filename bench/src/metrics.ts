/** Images are linear RGB, 3 floats per pixel. */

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
