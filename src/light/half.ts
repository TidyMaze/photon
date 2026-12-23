const float = new Float32Array(1);
const bits = new Uint32Array(float.buffer);
const HALF_MAX_BITS = 0x7bff;
export const HALF_MAX = 65504;

/** Nearest rgba16float channel for a value that is not negative. */
export function toHalf(value: number): number {
  if (value < 2 ** -14) return Math.round(value * 2 ** 24);
  float[0] = value;
  return Math.min(((bits[0]! + 0x1000) >>> 13) - (112 << 10), HALF_MAX_BITS);
}

export function fromHalf(half: number): number {
  const exponent = half >>> 10;
  const mantissa = half & 0x3ff;
  return exponent === 0 ? mantissa * 2 ** -24 : (1024 + mantissa) * 2 ** (exponent - 25);
}
