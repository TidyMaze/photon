import { expect, test, type Page } from '@playwright/test';
import type { SceneData } from '../src/types';

const [WIDTH, HEIGHT, SAMPLES] = [320, 180, 64];
// Just above what was measured: RMSE of x / (1 + x) over the image.
const LIMITS: Record<string, number> = { cornell: 5e-5, 'nature-morte': 0.005, materiaux: 2e-4, exterieur: 1e-4 };

/** Both renderers in one page, without the application running beside them. */
async function open(page: Page): Promise<string[]> {
  const errors: string[] = [];
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/src/types.ts');
  await page.addScriptTag({
    type: 'module',
    content: `
      const [{ demos }, context, gpuScene, gpuTracer, glScene, glTracer, camera, half, gpuMean, glMean] = await Promise.all([
        import('/src/scene/demos.ts'), import('/src/gl/context.ts'), import('/src/render/scene-gpu.ts'),
        import('/src/render/path-tracer.ts'), import('/src/gl/scene.ts'), import('/src/gl/tracer.ts'),
        import('/src/render/camera.ts'), import('/src/light/half.ts'), import('/src/render/accumulator.ts'),
        import('/src/gl/accumulator.ts'),
      ]);
      window.photon = { demos, ...context, ...gpuScene, ...gpuTracer, ...glScene, ...glTracer, ...camera, ...half, ...gpuMean, ...glMean };
      window.photon.gl = async (scene, width, height) => {
        const gl = context.createGl(document.createElement('canvas'));
        const program = await glTracer.compileTracer(gl);
        const resources = await glScene.createGlScene(gl, scene);
        const tracer = new glTracer.GlTracer(gl, program, width, height);
        const read = (attachment) => {
          gl.gl.bindFramebuffer(gl.gl.FRAMEBUFFER, tracer.output.framebuffer);
          gl.gl.readBuffer(gl.gl.COLOR_ATTACHMENT0 + attachment);
          const pixels = new Float32Array(width * height * 4);
          gl.gl.readPixels(0, 0, width, height, gl.gl.RGBA, gl.gl.FLOAT, pixels);
          return pixels;
        };
        const view = camera.cameraUniform(scene.camera, width, height);
        // Sum of the radiance of \`samples\` samples, each optionally cut into bands of rows.
        const render = (samples, band = height) => {
          const sum = new Float32Array(width * height * 4);
          for (let sample = 0; sample < samples; sample++) {
            for (let first = 0; first < height; first += band) {
              tracer.render(resources, { camera: view, sample }, { first, count: Math.min(band, height - first) });
            }
            read(0).forEach((value, i) => (sum[i] += value / samples));
          }
          return sum;
        };
        return { context: gl, resources, tracer, read, render, view };
      };
      window.ready = true;`,
  });
  await page.waitForFunction('window.ready', undefined, { timeout: 30_000 }).catch(() => {
    throw new Error(`modules did not load: ${errors.join('; ')}`);
  });
  return errors;
}

for (const id of Object.keys(LIMITS)) {
  test(`${id}: WebGL2 draws what WebGPU draws, sample for sample`, async ({ page }) => {
    test.setTimeout(180_000);
    const errors = await open(page);
    const result = await page.evaluate(
      async ([id, width, height, samples]) => {
        const p = (window as any).photon;
        const scene = await p.demos.find((demo: any) => demo.id === id).load();
        const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
        const device = await adapter!.requestDevice({ requiredLimits: { maxStorageBuffersPerShaderStage: 10 } });
        const gpu = await p.createSceneGpu(device, scene);
        const tracer = await p.PathTracer.create(device, gpu, width, height);
        const camera = p.cameraUniform(scene.camera, width, height);
        // `fromHalf` is for light, which is never negative: normals are.
        const signedHalf = (bits: number) => (bits & 0x8000 ? -p.fromHalf(bits & 0x7fff) : p.fromHalf(bits));
        const trace = async (samples: number) => {
          const encoder = device.createCommandEncoder();
          tracer.encode(encoder, { camera, firstSample: 0, samples });
          const reads = [tracer.radiance, tracer.albedo, tracer.normal, tracer.depth].map((texture: GPUTexture) => {
            const buffer = device.createBuffer({ size: width * 8 * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
            encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: width * 8 }, [width, height]);
            return buffer;
          });
          device.queue.submit([encoder.finish()]);
          await Promise.all(reads.map((buffer) => buffer.mapAsync(GPUMapMode.READ)));
          return reads.map((buffer, i) =>
            i === 3
              ? new Float32Array(buffer.getMappedRange())
              : Float32Array.from(new Uint16Array(buffer.getMappedRange()), signedHalf),
          );
        };
        const gl = await p.gl(scene, width, height);
        const [, albedo, normal, depth] = await trace(1);
        gl.render(1);
        const guides = [gl.read(1), gl.read(2), gl.read(3)];
        const [radiance] = await trace(samples);
        const image = gl.render(samples);

        // The shared means, built one sample at a time as both viewers do.
        const theirs = new p.Accumulator(device, width, height);
        const ours = await p.GlAccumulator.create(gl.context, width, height);
        for (let sample = 0; sample < samples; sample++) {
          const encoder = device.createCommandEncoder();
          tracer.encode(encoder, { camera, firstSample: sample, samples: 1 });
          theirs.encode(encoder, tracer, 1, sample);
          device.queue.submit([encoder.finish()]);
          gl.tracer.render(gl.resources, { camera: gl.view, sample });
          ours.add(gl.tracer.output);
        }
        const bytesPerRow = width * 16;
        const buffer = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        const copy = device.createCommandEncoder();
        copy.copyTextureToBuffer({ texture: theirs.picture }, { buffer, bytesPerRow }, [width, height]);
        device.queue.submit([copy.finish()]);
        await buffer.mapAsync(GPUMapMode.READ);
        const theirPicture = new Float32Array(buffer.getMappedRange());
        const read = (texture: { texture: WebGLTexture }) => {
          const raw = gl.context.gl as WebGL2RenderingContext;
          raw.bindFramebuffer(raw.FRAMEBUFFER, raw.createFramebuffer());
          raw.framebufferTexture2D(raw.FRAMEBUFFER, raw.COLOR_ATTACHMENT0, raw.TEXTURE_2D, texture.texture, 0);
          const pixels = new Float32Array(width * height * 4);
          raw.readPixels(0, 0, width, height, raw.RGBA, raw.FLOAT, pixels);
          return pixels;
        };
        const [ourPicture, plain] = [read(ours.picture), read(ours.radiance)];

        const mean = (pixels: Float32Array) => {
          let sum = 0;
          for (let i = 0; i < width * height; i++) {
            sum += 0.2126 * pixels[4 * i]! + 0.7152 * pixels[4 * i + 1]! + 0.0722 * pixels[4 * i + 2]!;
          }
          return sum / (width * height);
        };
        const rmse = (a: Float32Array, b: Float32Array, map = (x: number) => x) => {
          let sum = 0;
          for (let i = 0; i < width * height; i++) {
            for (let c = 0; c < 3; c++) sum += (map(a[4 * i + c]!) - map(b[4 * i + c]!)) ** 2;
          }
          return Math.sqrt(sum / (3 * width * height));
        };
        // Pixels whose distance or material differ, the GPU value being packed two floats per pixel.
        let apart = 0;
        for (let i = 0; i < width * height; i++) {
          const distance = depth![2 * i]!;
          if (Math.abs(guides[2]![4 * i]! - distance) > 1e-3 * Math.abs(distance) || guides[2]![4 * i + 1] !== depth![2 * i + 1]) {
            apart++;
          }
        }
        return {
          gpu: mean(radiance!),
          gl: mean(image),
          rmse: rmse(image, radiance!, (x) => x / (1 + x)),
          picture: rmse(ourPicture, theirPicture, (x) => x / (1 + x)),
          shared: rmse(ourPicture, plain, (x) => x / (1 + x)),
          albedo: rmse(guides[0]!, albedo!),
          normal: rmse(guides[1]!, normal!),
          apart: apart / (width * height),
          error: gl.context.gl.getError(),
        };
      },
      [id, WIDTH, HEIGHT, SAMPLES] as const,
    );
    console.log(id, JSON.stringify(result));
    expect(errors).toEqual([]);
    expect(result.error).toBe(0);
    expect(Math.abs(result.gl / result.gpu - 1)).toBeLessThan(0.01);
    expect(result.rmse).toBeLessThan(LIMITS[id]!);
    expect(result.picture).toBeLessThan(LIMITS[id]!);
    // And it is not the plain mean.
    expect(result.shared).toBeGreaterThan(2 * result.picture);
    expect(result.albedo).toBeLessThan(0.002);
    expect(result.normal).toBeLessThan(0.002);
    expect(result.apart).toBeLessThan(0.002);
  });
}

test('bands of rows, odd scenes, a new environment and destroy', async ({ page }) => {
  test.setTimeout(120_000);
  const errors = await open(page);
  const result = await page.evaluate(async () => {
    const p = (window as any).photon;
    const load = (): Promise<SceneData> => p.demos.find((demo: any) => demo.id === 'cornell').load();
    const mean = (pixels: Float32Array) => pixels.reduce((sum, x, i) => (i % 4 === 3 ? sum : sum + x), 0) / (pixels.length * 0.75);
    const scene = await load();
    const [width, height] = [96, 64];
    const gl = await p.gl(scene, width, height);
    const whole = gl.render(2);
    const banded = gl.render(2, 17);
    const differing = whole.filter((value: number, i: number) => value !== banded[i]).length;

    await gl.resources.setEnvironment({ kind: 'constant', radiance: [4, 4, 4] });
    const lit = mean(gl.render(2));
    const textures = Object.values(gl.resources.inputs).map((input: any) => input.texture);
    const alive = textures.filter((texture) => gl.context.gl.isTexture(texture)).length;
    gl.resources.destroy();
    const left = textures.filter((texture) => gl.context.gl.isTexture(texture)).length;
    gl.tracer.destroy();

    const bare = await load();
    bare.materials = bare.materials.map((material) => ({ ...material, emissive: [0, 0, 0] }));
    bare.environment = { kind: 'constant', radiance: [0, 0, 0] };
    const dark = await p.gl(bare, width, height);
    const black = mean(dark.render(2));
    await dark.resources.setEnvironment({ kind: 'constant', radiance: [1, 1, 1] });
    const skyOnly = mean(dark.render(2));
    return { differing, whole: mean(whole), lit, alive, left, count: textures.length, black, skyOnly, error: dark.context.gl.getError() };
  });
  expect(errors).toEqual([]);
  expect(result.error).toBe(0);
  expect(result.differing).toBe(0);
  expect(result.whole).toBeGreaterThan(0.05);
  expect(result.lit).toBeGreaterThan(1.3 * result.whole);
  expect(result.alive).toBe(result.count);
  expect(result.left).toBe(0);
  expect(result.black).toBe(0);
  expect(result.skyOnly).toBeGreaterThan(0.05);
});

test('an environment as wide as the graphics card takes lights as a small one does', async ({ page }) => {
  test.setTimeout(120_000);
  // The CDF holds one row more than the map: laid out narrower than the map, it was taller than the card takes.
  await page.addInitScript(() => {
    const { getParameter } = WebGL2RenderingContext.prototype;
    WebGL2RenderingContext.prototype.getParameter = function (name) {
      return name === this.MAX_TEXTURE_SIZE ? 4096 : getParameter.call(this, name);
    };
  });
  const errors = await open(page);
  const means = await page.evaluate(async () => {
    const p = (window as any).photon;
    // A dim sky with one bright window.
    const map = (width: number) => {
      const height = width / 2;
      const run = (length: number, value: number) =>
        Array.from({ length: length / 64 }, () => [128 + 64, value]).flat();
      const line = (inside: boolean) => [
        2, 2, width >> 8, width & 255,
        ...[0, 1, 2].flatMap(() => run(width, 128)),
        ...run(width / 4, 126), ...run(width / 4, inside ? 133 : 126), ...run(width / 2, 126),
      ];
      const [dim, lit] = [new Uint8Array(line(false)), new Uint8Array(line(true))];
      const lines = Array.from({ length: height }, (_, y) => (y >= height / 4 && y < height / 2 ? lit : dim));
      return URL.createObjectURL(new Blob([`#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`, ...lines]));
    };
    const scene: SceneData = await p.demos.find((demo: any) => demo.id === 'materiaux').load();
    const results: number[] = [];
    for (const width of [256, 4096]) {
      scene.environment = { kind: 'hdr', url: map(width), rotation: 1, intensity: 1 };
      const gl = await p.gl(scene, 96, 64);
      const image: Float32Array = gl.render(16);
      results.push(image.reduce((sum, x, i) => (i % 4 === 3 ? sum : sum + x), 0) / (image.length * 0.75));
      gl.resources.destroy();
      gl.tracer.destroy();
    }
    return results;
  });
  expect(errors).toEqual([]);
  expect(means[0]).toBeGreaterThan(0.05);
  expect(Math.abs(means[1]! / means[0]! - 1)).toBeLessThan(0.01);
});

test('an image of another size fills its layer the same way up', async ({ page }) => {
  const errors = await open(page);
  const rows = await page.evaluate(async () => {
    const p = (window as any).photon;
    const scene: SceneData = await p.demos.find((demo: any) => demo.id === 'cornell').load();
    // Red above blue, in a 2 by 2 image beside a 4 by 4 one.
    const small = new Uint8Array([255, 0, 0, 255, 255, 0, 0, 255, 0, 0, 255, 255, 0, 0, 255, 255]);
    scene.colorImages = [{ width: 2, height: 2, data: small }, { width: 4, height: 4, data: new Uint8Array(64) }];
    const { context, resources } = await p.gl(scene, 8, 8);
    const { gl } = context;
    gl.bindFramebuffer(gl.FRAMEBUFFER, gl.createFramebuffer());
    gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, resources.inputs.pathtrace_colour.texture, 0, 0);
    const pixels = new Uint8Array(4 * 4 * 4);
    gl.readPixels(0, 0, 4, 4, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    return [0, 3].map((row) => Array.from(pixels.slice(16 * row, 16 * row + 4)));
  });
  expect(errors).toEqual([]);
  expect(rows).toEqual([[255, 0, 0, 255], [0, 0, 255, 255]]);
});
