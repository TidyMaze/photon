import { expect, test } from '@playwright/test';

test('a program writes every target, reads integers back exactly and keeps to its rows', async ({ page }) => {
  await page.goto('/');
  const result = await page.evaluate(async () => {
    const { createGl, createProgram, createTarget, createTexture, draw } = (await import(
      '/src/gl/context.ts' as string
    )) as typeof import('../src/gl/context');
    const context = createGl(document.createElement('canvas'));
    const { gl } = context;
    const program = await createProgram(
      context,
      `uniform usampler2D words;
      uniform vec4 rows[2];
      uniform uint offset;
      layout(location = 0) out vec4 a;
      layout(location = 1) out vec4 b;
      void main() {
        ivec2 p = ivec2(gl_FragCoord.xy);
        a = vec4(vec2(p), rows[1].w, 1.0);
        b = vec4(uintBitsToFloat(texelFetch(words, ivec2(0), 0).x), float(texelFetch(words, ivec2(1, 0), 0).y + offset), 0.0, 1.0);
      }`,
    );
    const target = createTarget(context, 3, 4, [gl.RGBA32F, gl.RGBA16F]);
    // 1e-40 is a denormal, which a float texture may flush to zero.
    const words = new Uint32Array(8);
    new Float32Array(words.buffer)[0] = 0.1;
    words[5] = 7;
    const texture = createTexture(context, gl.RGBA32UI, 2, 1, words);
    draw(context, program, target, { words: texture }, { rows: [0, 0, 0, 0, 0, 0, 0, 5], offset: 2 }, { first: 1, count: 2 });
    const read = (attachment: number) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
      gl.readBuffer(gl.COLOR_ATTACHMENT0 + attachment);
      const pixels = new Float32Array(3 * 4 * 4);
      gl.readPixels(0, 0, 3, 4, gl.RGBA, gl.FLOAT, pixels);
      return Array.from(pixels);
    };
    return { a: read(0), b: read(1), error: gl.getError() };
  });
  expect(result.error).toBe(0);
  const pixel = (values: number[], x: number, y: number) => values.slice(4 * (3 * y + x), 4 * (3 * y + x) + 4);
  expect(pixel(result.a, 2, 0)).toEqual([0, 0, 0, 0]);
  expect(pixel(result.a, 2, 1)).toEqual([2, 1, 5, 1]);
  expect(pixel(result.a, 0, 2)).toEqual([0, 2, 5, 1]);
  expect(pixel(result.a, 0, 3)).toEqual([0, 0, 0, 0]);
  expect(pixel(result.b, 1, 1)[0]).toBeCloseTo(0.1, 4);
  expect(pixel(result.b, 1, 1)[1]).toBe(9);
});

test('a shader that does not compile says why', async ({ page }) => {
  await page.goto('/');
  const message = await page.evaluate(async () => {
    const { createGl, createProgram } = (await import('/src/gl/context.ts' as string)) as typeof import('../src/gl/context');
    return createProgram(createGl(document.createElement('canvas')), 'void main() { nonsense; }').then(
      () => '',
      (error: Error) => error.message,
    );
  });
  expect(message).toContain('nonsense');
});
