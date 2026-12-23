/** Traced pixels never exceed this: the target machine is fanless. */
export const MAX_TRACED_PIXELS = 2_100_000;
/** Render scales while the camera moves. */
export const SCALES = [0.25, 0.35, 0.5, 0.7, 1];
// Low on purpose: a wrong GPU time must not grow one submit past the watchdog of the GPU.
export const MAX_SAMPLES_PER_FRAME = 8;
// Samples after which the accumulated mean alone is shown.
const BLEND_SAMPLES = 64;
// A frame this far above the budget is too long.
const TOLERANCE = 1.2;

/** Index in `SCALES` for the next frame, from the GPU time of a frame traced at `index`. */
export function nextScale(index: number, ms: number, budget: number): number {
  const timeAt = (other: number) => ms * (SCALES[other]! / SCALES[index]!) ** 2;
  if (ms > budget * TOLERANCE) {
    let lower = Math.max(index - 1, 0);
    while (lower > 0 && timeAt(lower) > budget) lower--;
    return lower;
  }
  return index < SCALES.length - 1 && timeAt(index + 1) < budget ? index + 1 : index;
}

/** Samples per pixel for the next frame of a still image, from the GPU time of a frame of `samples`. */
export function nextSamples(samples: number, ms: number, budget: number): number {
  const perSample = ms / samples;
  const fitting = Math.floor(budget / perSample);
  if (ms > budget * TOLERANCE) return Math.max(1, Math.min(samples - 1, fitting));
  if (perSample * (samples + 1) > budget) return samples;
  return Math.min(MAX_SAMPLES_PER_FRAME, samples * 2, fitting);
}

// Unchanged frames still traced small, so that a pause in a drag does not switch the resolution.
const HOLD_FRAMES = 2;

/** Index in `SCALES` of a preview frame, the `unchanged`th since the last change. */
export function previewLevel(unchanged: number, adapted: number): number {
  // The blend into the mean starts from this frame: stretched, its edges would stay as dots.
  return unchanged > HOLD_FRAMES ? SCALES.length - 1 : adapted;
}

/** Share of the accumulated mean in the picture, against the last denoised frame. */
export function blendWeight(samples: number): number {
  const t = Math.min(samples / BLEND_SAMPLES, 1);
  return t * t * (3 - 2 * t);
}

export function traceSize(cssWidth: number, cssHeight: number, pixelRatio: number): { canvas: [number, number]; trace: [number, number] } {
  const canvas: [number, number] = [
    Math.max(1, Math.round(cssWidth * pixelRatio)),
    Math.max(1, Math.round(cssHeight * pixelRatio)),
  ];
  const shrink = Math.min(1, Math.sqrt(MAX_TRACED_PIXELS / (canvas[0] * canvas[1])));
  return { canvas, trace: [Math.max(1, Math.floor(canvas[0] * shrink)), Math.max(1, Math.floor(canvas[1] * shrink))] };
}
