import { expect, test, type Page } from '@playwright/test';

/** The WebGL2 modules in one page, without the application running beside them. */
async function open(page: Page): Promise<string[]> {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/src/types.ts');
  await page.addScriptTag({
    type: 'module',
    content: `
      const [context, compose, accumulator, scene, tracer, demos, camera, half] = await Promise.all(
        ['gl/context', 'gl/compose', 'gl/accumulator', 'gl/scene', 'gl/tracer', 'scene/demos', 'render/camera', 'light/half']
          .map((name) => import('/src/' + name + '.ts')));
      const lab = { ...context, ...compose, ...accumulator, ...scene, ...tracer, ...demos, ...camera };
      lab.context = () => context.createGl(document.createElement('canvas'));
      lab.read = (gl, texture) => {
        const framebuffer = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture.texture, 0);
        const pixels = new Float32Array(texture.width * texture.height * 4);
        gl.readPixels(0, 0, texture.width, texture.height, gl.RGBA, gl.FLOAT, pixels);
        gl.deleteFramebuffer(framebuffer);
        return pixels;
      };
      // A frame of one sample as a tracer leaves it: \`value(x, y)\` everywhere.
      lab.frame = (ctx, width, height, value) => {
        const { gl } = ctx;
        const data = new Uint16Array(width * height * 4);
        for (let y = 0; y < height; y++) {
          for (let x = 0; x < width; x++) data.fill(half.toHalf(value(x, y)), 4 * (y * width + x), 4 * (y * width + x) + 4);
        }
        const texture = context.createTexture(ctx, gl.RGBA16F, width, height, data);
        const depth = context.createTexture(ctx, gl.RG32F, width, height);
        return { textures: [texture, texture, texture, depth] };
      };
      // What \`rng_offset\` of the shaders gives, read back from the GPU.
      lab.offset = async (ctx, sample) => {
        const program = await context.createProgram(ctx, compose.glsl('rng') +
          '\\nuniform uint at; layout(location = 0) out vec4 o; void main() { o = vec4(rng_offset(at), 0.0, 1.0); }');
        const target = context.createTarget(ctx, 1, 1, [ctx.gl.RGBA32F]);
        context.draw(ctx, program, target, {}, { at: sample });
        return lab.read(ctx.gl, target.textures[0]).slice(0, 2);
      };
      window.lab = lab;`,
  });
  await page.waitForFunction('window.lab', undefined, { timeout: 30_000 }).catch(() => {
    throw new Error(`modules did not load: ${errors.join('; ')}`);
  });
  return errors;
}

test('a constant picture stays constant, borders included, in full and half floats', async ({ page }) => {
  const errors = await open(page);
  const result = await page.evaluate(async () => {
    const lab = (window as any).lab;
    const full = lab.context();
    const { gl } = full;
    const worst: number[] = [];
    for (const context of [full, { ...full, meanFormat: gl.RGBA16F, distanceFormat: gl.RG16F }]) {
      const mean = await lab.GlAccumulator.create(context, 16, 12);
      const frame = lab.frame(context, 16, 12, () => 0.3125);
      for (let i = 0; i < 8; i++) mean.add(frame);
      const picture: Float32Array = lab.read(gl, mean.picture);
      worst.push(picture.reduce((most, value, i) => (i % 4 === 3 ? most : Math.max(most, Math.abs(value - 0.3125))), 0));
    }
    return { worst, error: gl.getError() };
  });
  expect(errors).toEqual([]);
  expect(result.error).toBe(0);
  expect(result.worst[0]).toBeLessThan(1e-6);
  expect(result.worst[1]).toBeLessThan(5e-4);
});

test('one bright pixel spreads as the pixel filter says, and keeps its energy', async ({ page }) => {
  const errors = await open(page);
  const result = await page.evaluate(async () => {
    const lab = (window as any).lab;
    const context = lab.context();
    const size = 13;
    const found: { wrong: number; energy: number; reached: number }[] = [];
    // The sample index is the count the mean holds: each pass of the loop sees another offset.
    for (let index = 0; index < 4; index++) {
      const mean = await lab.GlAccumulator.create(context, size, size);
      for (let i = 0; i < index; i++) mean.add(lab.frame(context, size, size, () => 0));
      mean.add(lab.frame(context, size, size, (x: number, y: number) => (x === 6 && y === 6 ? index + 1 : 0)));
      const picture: Float32Array = lab.read(context.gl, mean.picture);
      const [dx, dy] = await lab.offset(context, index);
      const weight = (kx: number, ky: number) => {
        const r2 = (kx + dx) ** 2 + (ky + dy) ** 2;
        return r2 > 2.25 ? 0 : Math.exp(-2 * r2);
      };
      let total = 0;
      for (let ky = -2; ky <= 2; ky++) for (let kx = -2; kx <= 2; kx++) total += weight(kx, ky);
      let wrong = 0;
      let energy = 0;
      let reached = 0;
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const value = picture[4 * (y * size + x)]!;
          if (Math.abs(value - weight(6 - x, 6 - y) / total) > 1e-5) wrong++;
          if (value > 0) reached++;
          energy += value;
        }
      }
      found.push({ wrong, energy, reached });
    }
    return found;
  });
  expect(errors).toEqual([]);
  for (const { wrong, energy, reached } of result) {
    expect(wrong).toBe(0);
    expect(energy).toBeCloseTo(1, 4);
    expect(reached).toBeGreaterThan(3);
  }
});

test('the two outer rings keep their own sample', async ({ page }) => {
  const errors = await open(page);
  const wrong = await page.evaluate(async () => {
    const lab = (window as any).lab;
    const context = lab.context();
    const [width, height] = [10, 8];
    const mean = await lab.GlAccumulator.create(context, width, height);
    mean.add(lab.frame(context, width, height, (x: number, y: number) => (x + 16 * y) / 8));
    const picture: Float32Array = lab.read(context.gl, mean.picture);
    let wrong = 0;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const inner = x >= 2 && y >= 2 && x < width - 2 && y < height - 2;
        if (!inner && picture[4 * (y * width + x)] !== (x + 16 * y) / 8) wrong++;
      }
    }
    return wrong;
  });
  expect(errors).toEqual([]);
  expect(wrong).toBe(0);
});

test('the shared mean of a render is the picture of a long one, with less noise than the plain mean', async ({ page }) => {
  test.setTimeout(120_000);
  const errors = await open(page);
  const result = await page.evaluate(async () => {
    const lab = (window as any).lab;
    const context = lab.context();
    const [width, height] = [160, 90];
    const data = await lab.demos.find((demo: any) => demo.id === 'cornell').load();
    const scene = await lab.createGlScene(context, data);
    const tracer = new lab.GlTracer(context, await lab.compileTracer(context), width, height);
    const camera = lab.cameraUniform(data.camera, width, height);
    const render = async (first: number, count: number) => {
      const mean = await lab.GlAccumulator.create(context, width, height);
      for (let i = 0; i < count; i++) {
        tracer.render(scene, { camera, sample: first + i });
        mean.add(tracer.output);
      }
      return { radiance: lab.read(context.gl, mean.radiance) as Float32Array, picture: lab.read(context.gl, mean.picture) as Float32Array };
    };
    const reference = (await render(1 << 20, 2048)).radiance;
    const few = await render(0, 16);
    const exposure = 2 ** data.camera.exposure;
    const tone = (x: number) => ((x * exposure) / (1 + x * exposure)) ** (1 / 2.2);
    const error = (image: Float32Array) =>
      image.reduce((sum, v, i) => (i % 4 === 3 ? sum : sum + (tone(v) - tone(reference[i]!)) ** 2), 0);
    const level = (image: Float32Array) => image.reduce((sum, v, i) => (i % 4 === 3 ? sum : sum + v), 0);
    return { ratio: error(few.picture) / error(few.radiance), level: level(few.picture) / level(few.radiance) - 1, error: context.gl.getError() };
  });
  console.log(`shared against plain: squared error ${result.ratio.toFixed(3)}, level ${result.level.toExponential(1)}`);
  expect(errors).toEqual([]);
  expect(result.error).toBe(0);
  expect(result.ratio).toBeLessThan(0.6);
  expect(Math.abs(result.level)).toBeLessThan(0.01);
});
