import type { EnvironmentMap } from './environment';

const MAX_PIXELS = 1 << 25;

/** Radiance .hdr with flat or run length encoded scanlines, rows from top to bottom. */
export function parseHdr(bytes: Uint8Array): EnvironmentMap {
  let position = 0;
  const next = (): number => {
    if (position >= bytes.length) throw new Error('HDR file is truncated');
    return bytes[position++]!;
  };
  const line = (): string => {
    let text = '';
    for (let byte = next(); byte !== 10; byte = next()) text += String.fromCharCode(byte);
    return text;
  };

  if (bytes[0] !== 35 || bytes[1] !== 63) throw new Error('Not a Radiance HDR file');
  for (let text = line(); text !== ''; text = line()) {
    if (text.startsWith('FORMAT=') && text !== 'FORMAT=32-bit_rle_rgbe') throw new Error(`Unsupported HDR format: ${text}`);
  }
  const resolution = line();
  const match = /^-Y (\d+) \+X (\d+)$/.exec(resolution);
  if (!match) throw new Error(`Unsupported HDR resolution line: ${resolution}`);
  const height = Number(match[1]);
  const width = Number(match[2]);
  if (width * height === 0 || width * height > MAX_PIXELS) throw new Error(`Unsupported HDR size: ${width} x ${height}`);

  const data = new Float32Array(width * height * 3);
  const scanline = new Uint8Array(width * 4);
  for (let y = 0; y < height; y++) {
    const encoded =
      width >= 8 && width < 32768 && bytes[position] === 2 && bytes[position + 1] === 2 &&
      ((bytes[position + 2]! << 8) | bytes[position + 3]!) === width;
    if (encoded) {
      position += 4;
      readRuns();
    } else {
      for (let i = 0; i < scanline.length; i++) scanline[i] = next();
    }
    for (let x = 0; x < width; x++) {
      const exponent = scanline[4 * x + 3]!;
      const factor = exponent === 0 ? 0 : 2 ** (exponent - 136);
      for (let c = 0; c < 3; c++) data[(y * width + x) * 3 + c] = scanline[4 * x + c]! * factor;
    }
  }
  return { width, height, data };

  // Each of the four channels is stored on its own, as runs and literal stretches.
  function readRuns(): void {
    for (let c = 0; c < 4; c++) {
      let x = 0;
      while (x < width) {
        const code = next();
        const run = code > 128;
        const length = run ? code - 128 : code;
        if (length === 0 || x + length > width) throw new Error('HDR run does not fit its scanline');
        const repeated = run ? next() : 0;
        for (let i = 0; i < length; i++, x++) scanline[4 * x + c] = run ? repeated : next();
      }
    }
  }
}
