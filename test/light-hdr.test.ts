import { describe, expect, test } from 'vitest';
import { parseHdr } from '../src/light/hdr';

const W = 9;
const H = 3;
// RGBE pixels with a run in the middle of each scanline.
const pixel = (x: number, y: number): number[] => (x >= 2 && x < 7 ? [128, 64, 32, 129 + y] : [200, x * 20, y * 50, 120 + x]);
const linear = ([r, g, b, e]: number[]) => [r!, g!, b!].map((m) => (e ? m * 2 ** (e - 136) : 0));

const header = (resolution = `-Y ${H} +X ${W}`, format = '32-bit_rle_rgbe') =>
  Array.from(new TextEncoder().encode(`#?RADIANCE\n# made by a test\nFORMAT=${format}\n\n${resolution}\n`));

function flat(): number[] {
  const bytes: number[] = [];
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) bytes.push(...pixel(x, y));
  return bytes;
}

function rle(): number[] {
  const bytes: number[] = [];
  for (let y = 0; y < H; y++) {
    bytes.push(2, 2, 0, W);
    for (let c = 0; c < 4; c++) {
      const value = (x: number) => pixel(x, y)[c]!;
      bytes.push(2, value(0), value(1));
      bytes.push(128 + 5, value(2));
      bytes.push(2, value(7), value(8));
    }
  }
  return bytes;
}

const expected = Array.from({ length: W * H }, (_, i) => linear(pixel(i % W, Math.floor(i / W)))).flat();

describe('parseHdr', () => {
  test.each([
    ['flat', flat()],
    ['run length encoded', rle()],
  ])('reads %s scanlines', (_, body) => {
    const image = parseHdr(new Uint8Array([...header(), ...body]));
    expect([image.width, image.height]).toEqual([W, H]);
    expect(Array.from(image.data)).toEqual(expected.map(Math.fround));
  });

  test.each([
    ['truncated flat data', [...header(), ...flat().slice(0, -1)], /truncated/],
    ['truncated run length data', [...header(), ...rle().slice(0, -1)], /truncated/],
    ['a run past the end of a scanline', [...header(), 2, 2, 0, W, 128 + 10, 1, ...rle()], /run/],
    ['a missing signature', Array.from(new TextEncoder().encode('P6\n')), /Radiance/],
    ['an unfinished header', header().slice(0, 20), /truncated/],
    ['another pixel format', [...header(undefined, '32-bit_rle_xyze'), ...flat()], /format/],
    ['another orientation', [...header(`+Y ${H} +X ${W}`), ...flat()], /resolution/],
    ['an absurd size', header('-Y 100000 +X 100000'), /size/],
  ])('rejects %s', (_, bytes, message) => {
    expect(() => parseHdr(new Uint8Array(bytes))).toThrow(message);
  });
});
