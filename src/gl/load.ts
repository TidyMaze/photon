/** Most samples a pixel takes in one draw. */
const MOST_PER_DRAW = 8;

export interface Band {
  first: number;
  count: number;
  samples: number;
  /** It completes the image. */
  whole: boolean;
}

/**
 * The draws of a still submit of `load` rows of one sample. `from` is the next row and the samples per draw of the image
 * under way, `remaining` the samples still wanted. The load grows by rows, then by samples once whole images fit.
 */
export function bands(from: { row: number; samples: number }, load: number, height: number, remaining: number): Band[] {
  let { row, samples } = from;
  let left = load;
  const planned: Band[] = [];
  while (remaining > 0 && left > 0) {
    // Every band of an image holds the same samples: the mean takes one weight for all of it.
    if (row === 0) samples = Math.max(1, Math.min(MOST_PER_DRAW, Math.floor(left / height), remaining));
    if (planned.length > 0 && left < samples) break;
    const count = Math.min(Math.max(1, Math.floor(left / samples)), height - row);
    const whole = row + count === height;
    planned.push({ first: row, count, samples, whole });
    left -= count * samples;
    row += count;
    if (whole) {
      row = 0;
      remaining -= samples;
    }
  }
  return planned;
}
