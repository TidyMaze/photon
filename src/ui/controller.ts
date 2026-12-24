/** Traced pixels never exceed this: the target machine is fanless. */
export const MAX_TRACED_PIXELS = 2_100_000;
/** A phone has less memory, and WebGL2 runs where it is scarce. */
export const PHONE_TRACED_PIXELS = 700_000;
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
export const HOLD_FRAMES = 2;

/** Index in `SCALES` of a preview frame, the `unchanged`th since the last change. */
export function previewLevel(unchanged: number, adapted: number): number {
  // The blend into the mean starts from this frame: stretched, its edges would stay as dots.
  return unchanged > HOLD_FRAMES ? SCALES.length - 1 : adapted;
}

/** A still preview frame of full size from this one on is also a sample of the mean. */
export function joinsMean(unchanged: number): boolean {
  return unchanged > HOLD_FRAMES;
}

// Short, and no step of the fade is larger than with the noisier mean and the 20 frames it replaces.
export const FADE_SECONDS = 0.2;

export function fadeAfter(fade: number, seconds: number): number {
  return Math.min(1, fade + seconds / FADE_SECONDS);
}

/** Share of the accumulated mean in the picture, against the last denoised frame. */
export function blendWeight(samples: number): number {
  const t = Math.min(samples / BLEND_SAMPLES, 1);
  return t * t * (3 - 2 * t);
}

export function traceSize(cssWidth: number, cssHeight: number, pixelRatio: number, maxPixels = MAX_TRACED_PIXELS): { canvas: [number, number]; trace: [number, number] } {
  const canvas: [number, number] = [
    Math.max(1, Math.round(cssWidth * pixelRatio)),
    Math.max(1, Math.round(cssHeight * pixelRatio)),
  ];
  const shrink = Math.min(1, Math.sqrt(maxPixels / (canvas[0] * canvas[1])));
  return { canvas, trace: [Math.max(1, Math.floor(canvas[0] * shrink)), Math.max(1, Math.floor(canvas[1] * shrink))] };
}

/** Milliseconds of a preview frame. Safari's GPU timer reads next to nothing: the clock is right then, if coarser. */
export function frameTime(gpu: number, clock: number): number {
  return gpu < 0.5 ? clock : gpu;
}

/**
 * Where WebGL has no GPU timer: 1 to do more, -1 to do less, from the time a submit took and the refresh period of
 * the display, both in milliseconds. The time is only known to a refresh.
 */
export function pace(ms: number, period: number): -1 | 0 | 1 {
  if (ms > Math.max(25, 1.6 * period)) return -1;
  return ms < Math.max(20, 1.2 * period) ? 1 : 0;
}

/** Rows of pixels for the next submit, from the time of one of `rows`. */
export function nextRows(rows: number, ms: number, period: number, most: number): number {
  const step = pace(ms, period);
  if (step < 0) return Math.max(1, Math.floor(rows / 2));
  return step > 0 ? Math.min(most, Math.ceil(rows * 1.5)) : rows;
}

const NARROW = 4 / 3;
const WIDEST = (75 * Math.PI) / 180;

/**
 * A picture narrower than 4:3 keeps the width it shows at 4:3: a wider vertical angle, up to a ceiling, and the eye
 * `back` times farther for the rest.
 */
export function fitView(fovY: number, aspect: number): { fovY: number; back: number } {
  if (aspect >= NARROW) return { fovY, back: 1 };
  const half = (Math.tan(fovY / 2) * NARROW) / aspect;
  const wanted = 2 * Math.atan(half);
  const widest = Math.max(fovY, WIDEST);
  return wanted <= widest ? { fovY: wanted, back: 1 } : { fovY: widest, back: half / Math.tan(widest / 2) };
}
