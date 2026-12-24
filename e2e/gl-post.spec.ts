import { writeFileSync } from 'node:fs';
import { expect, test, type Page } from '@playwright/test';

/** Runs in the page: WebGPU on one side as the reference, WebGL2 on the other. */
async function install() {
  const load = (path: string) => import(path);
  const { createGl, createTexture } = (await load('/src/gl/context.ts')) as typeof import('../src/gl/context');
  const { demos } = (await load('/src/scene/demos.ts')) as typeof import('../src/scene/demos');
  const { createSceneGpu } = (await load('/src/render/scene-gpu.ts')) as typeof import('../src/render/scene-gpu');
  const { PathTracer } = (await load('/src/render/path-tracer.ts')) as typeof import('../src/render/path-tracer');
  const { cameraUniform } = (await load('/src/render/camera.ts')) as typeof import('../src/render/camera');
  const { toHalf } = (await load('/src/light/half.ts')) as typeof import('../src/light/half');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const device = await adapter!.requestDevice({
    requiredFeatures: ['timestamp-query'],
    requiredLimits: { maxStorageBuffersPerShaderStage: 10 },
  });
  const canvas = document.createElement('canvas');
  const context = createGl(canvas);
  const { gl } = context;

  async function readGpu(source: GPUTexture): Promise<ArrayBuffer> {
    const { width, height, format } = source;
    const texel = format === 'rgba32float' ? 16 : format === 'rgba8unorm' ? 4 : 8;
    const bytesPerRow = Math.ceil((width * texel) / 256) * 256;
    const buffer = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: source }, { buffer, bytesPerRow }, [width, height]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const padded = new Uint8Array(buffer.getMappedRange());
    const out = new Uint8Array(width * height * texel);
    for (let y = 0; y < height; y++) out.set(padded.subarray(y * bytesPerRow, y * bytesPerRow + width * texel), y * width * texel);
    buffer.destroy();
    return out.buffer;
  }

  const fromHalves = (halves: Uint16Array) =>
    Float32Array.from(halves, (h) => {
      const exponent = (h >> 10) & 31;
      const value = exponent === 31 ? Infinity : exponent ? (1 + (h & 1023) / 1024) * 2 ** (exponent - 15) : (h & 1023) * 2 ** -24;
      return h & 0x8000 ? -value : value;
    });
  const halves = (data: ArrayLike<number>) => Uint16Array.from(data, (v) => toHalf(Math.abs(v)) | (v < 0 ? 0x8000 : 0));

  function read(texture: import('../src/gl/context').Texture): Float32Array {
    const framebuffer = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture.texture, 0);
    const pixels = new Float32Array(texture.width * texture.height * 4);
    gl.readPixels(0, 0, texture.width, texture.height, gl.RGBA, gl.FLOAT, pixels);
    gl.deleteFramebuffer(framebuffer);
    return pixels;
  }

  async function open(id: string, width: number, height: number) {
    const scene = await demos.find((demo) => demo.id === id)!.load();
    const tracer = await PathTracer.create(device, await createSceneGpu(device, scene), width, height);
    const camera = (offset = 0) => {
      const [x, y, z] = scene.camera.position;
      return cameraUniform({ ...scene.camera, position: [x + offset, y, z] }, width, height);
    };
    const trace = (sample: number, view = camera()) => {
      const encoder = device.createCommandEncoder();
      tracer.encode(encoder, { camera: view, firstSample: sample, samples: 1 });
      device.queue.submit([encoder.finish()]);
    };
    /** The tracer's outputs as WebGL textures, in the order of a GlTracer target. */
    const copy = async () => {
      const data = await Promise.all([tracer.radiance, tracer.albedo, tracer.normal, tracer.depth].map(readGpu));
      // A GlTracer gives the mean squared luminance in the alpha of its radiance.
      const radiance = fromHalves(new Uint16Array(data[0]!));
      for (let i = 0; i < radiance.length; i += 4) {
        const lum = 0.2126 * radiance[i]! + 0.7152 * radiance[i + 1]! + 0.0722 * radiance[i + 2]!;
        radiance[i + 3] = Math.min(lum * lum, 65000);
      }
      data[0] = halves(radiance).buffer;
      const textures = data.map((bytes, i) =>
        i < 3
          ? createTexture(context, gl.RGBA16F, width, height, new Uint16Array(bytes))
          : createTexture(context, gl.RG32F, width, height, new Float32Array(bytes)),
      );
      const destroy = () => textures.forEach(({ texture }) => gl.deleteTexture(texture));
      return { width, height, textures, destroy } as unknown as import('../src/gl/context').Target;
    };
    return { tracer, camera, trace, copy };
  }

  /** Error on what a viewer sees: values above 1 are compressed. */
  const rmse = (a: Float32Array, b: Float32Array) => {
    let sum = 0;
    for (let i = 0; i < a.length; i++) if (i % 4 !== 3) sum += (a[i]! / (1 + a[i]!) - b[i]! / (1 + b[i]!)) ** 2;
    return Math.sqrt(sum / ((a.length / 4) * 3));
  };
  /** A linear HDR image as a PNG, to look at. */
  const png = (image: Float32Array, width: number, height: number) => {
    const out = new ImageData(width, height);
    out.data.set(Uint8ClampedArray.from(image, (v, i) => (i % 4 === 3 ? 255 : 255 * (v / (1 + v)) ** (1 / 2.2))));
    const c = Object.assign(document.createElement('canvas'), { width, height });
    c.getContext('2d')!.putImageData(out, 0, 0);
    return c.toDataURL('image/png').split(',')[1]!;
  };

  Object.assign(window, { lab: { load, device, canvas, context, readGpu, fromHalves, halves, read, open, rmse, png, createTexture } });
}

type Lab = {
  load: (path: string) => Promise<any>;
  device: GPUDevice;
  canvas: HTMLCanvasElement;
  context: import('../src/gl/context').GlContext;
  readGpu: (t: GPUTexture) => Promise<ArrayBuffer>;
  fromHalves: (h: Uint16Array) => Float32Array;
  halves: (d: ArrayLike<number>) => Uint16Array;
  read: (t: import('../src/gl/context').Texture) => Float32Array;
  open: (id: string, width: number, height: number) => Promise<any>;
  rmse: (a: Float32Array, b: Float32Array) => number;
  png: (image: Float32Array, width: number, height: number) => string;
  createTexture: typeof import('../src/gl/context').createTexture;
};
declare const lab: Lab;

const errors: string[] = [];

async function setUp(page: Page) {
  errors.length = 0;
  page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
  page.on('pageerror', (error) => errors.push(error.message));
  // A page of our own on the dev server, without the application running behind.
  await page.route('**/gl-harness', (route) => route.fulfill({ body: '<body></body>', contentType: 'text/html' }));
  await page.goto('/gl-harness');
  await page.evaluate(install);
}

test.beforeEach(({ page }) => setUp(page));
test.afterEach(() => expect(errors).toEqual([]));

test('GlDisplay draws the picture Display draws', async ({ page }) => {
  const worst = await page.evaluate(async () => {
    const { Display } = await lab.load('/src/post/display.ts');
    const { GlDisplay } = await lab.load('/src/gl/display.ts');
    const { gl } = lab.context;
    const [width, height] = [64, 48];
    const image = new Float32Array(width * height * 4).fill(1);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = 4 * (y * width + x);
        const spot = x > 8 && x < 14 && y > 4 && y < 9 ? 30 : 0;
        image.set([(x / width) * 2 + spot, (y / height) * 1.5 + spot, ((x ^ y) % 7) / 7 + spot], i);
      }
    }
    const source = lab.device.createTexture({ size: [width, height], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const data = lab.halves(image);
    lab.device.queue.writeTexture({ texture: source }, data as Uint16Array<ArrayBuffer>, { bytesPerRow: width * 8 }, [width, height]);
    const glSource = lab.createTexture(lab.context, gl.RGBA16F, width, height, data);
    const reference = new Display(lab.device, 'rgba8unorm');
    const display = await GlDisplay.create(lab.context);
    const results: number[] = [];
    for (const [w, h] of [[width, height], [160, 100]] as const) {
      for (const bloom of [0, 0.04]) {
        const target = lab.device.createTexture({ size: [w, h], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
        const encoder = lab.device.createCommandEncoder();
        reference.encode(encoder, source, target.createView(), { exposure: 0.5, bloom });
        lab.device.queue.submit([encoder.finish()]);
        const expected = new Uint8Array(await lab.readGpu(target));
        lab.canvas.width = w;
        lab.canvas.height = h;
        display.draw(glSource, { exposure: 0.5, bloom });
        const actual = new Uint8Array(w * h * 4);
        gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, actual);
        let max = 0;
        for (let y = 0; y < h; y++) {
          for (let x = 0; x < w * 4; x++) max = Math.max(max, Math.abs(actual[(h - 1 - y) * w * 4 + x]! - expected[y * w * 4 + x]!));
        }
        results.push(max);
      }
    }
    return { results, error: gl.getError() };
  });
  console.log(`display, largest difference in 1/255: ${worst.results.join(' ')}`);
  expect(worst.error).toBe(0);
  expect(Math.max(...worst.results)).toBeLessThanOrEqual(2);
});

test('GlAccumulator keeps the mean and the mean squared luminance', async ({ page }) => {
  const result = await page.evaluate(async () => {
    const { GlAccumulator } = await lab.load('/src/gl/accumulator.ts');
    const { gl } = lab.context;
    const frame = (value: number, distance: number) => {
      // Alpha: the mean squared luminance of the samples of the frame.
      const rgba = (v: number) =>
        lab.createTexture(lab.context, gl.RGBA16F, 2, 1, lab.halves([v, v, v, v * v, 2 * v, 2 * v, 2 * v, 4 * v * v]));
      const depth = lab.createTexture(lab.context, gl.RG32F, 2, 1, new Float32Array([distance, 3, -1, 0]));
      return { textures: [rgba(value), rgba(value / 4), rgba(value / 8), depth] };
    };
    const accumulator = await GlAccumulator.create(lab.context, 2, 1);
    for (const [value, distance] of [[1, 4], [2, 5], [3, 6], [6, 9]] as const) accumulator.add(frame(value, distance));
    const out = {
      samples: accumulator.samples,
      radiance: Array.from(lab.read(accumulator.radiance)),
      albedo: lab.read(accumulator.albedo)[0],
      normal: lab.read(accumulator.normal)[0],
      distance: Array.from(lab.read(accumulator.distance)),
    };
    accumulator.reset();
    accumulator.add(frame(5, 2));
    return { ...out, afterReset: lab.read(accumulator.radiance)[0], error: gl.getError() };
  });
  expect(result.error).toBe(0);
  expect(result.samples).toBe(4);
  // Values 1, 2, 3, 6: mean 3, mean square 12.5.
  expect(result.radiance[0]).toBeCloseTo(3, 4);
  expect(result.radiance[3]).toBeCloseTo(12.5, 3);
  expect(result.radiance[4]).toBeCloseTo(6, 4);
  expect(result.radiance[7]).toBeCloseTo(50, 3);
  expect(result.albedo).toBeCloseTo(0.75, 4);
  expect(result.normal).toBeCloseTo(0.375, 4);
  expect(result.distance[0]).toBeCloseTo(6, 4);
  expect(result.distance[1]).toBe(3);
  expect(result.distance[4]).toBe(-1);
  expect(result.afterReset).toBeCloseTo(5, 4);
});

test('a half float mean is still right at HALF_FLOAT_MAX_SAMPLES', async ({ page }) => {
  test.setTimeout(120_000);
  const result = await page.evaluate(async () => {
    const { GlAccumulator, HALF_FLOAT_MAX_SAMPLES } = await lab.load('/src/gl/accumulator.ts');
    const { gl } = lab.context;
    const size = 32;
    let state = 3;
    const random = () => (state = (Math.imul(state, 1664525) + 1013904223) >>> 0) / 2 ** 32;
    // 61 frames of exponential noise around 0.5, used in turn: what one path per pixel looks like.
    const frames = Array.from({ length: 61 }, () => {
      const data = lab.halves(Array.from({ length: size * size * 4 }, () => -0.5 * Math.log(1 - random())));
      const texture = lab.createTexture(lab.context, gl.RGBA16F, size, size, data);
      return { textures: [texture, texture, texture, lab.createTexture(lab.context, gl.RG32F, size, size)] };
    });
    const half = await GlAccumulator.create({ ...lab.context, meanFormat: gl.RGBA16F, distanceFormat: gl.RG16F }, size, size);
    const full = await GlAccumulator.create(lab.context, size, size);
    const errors: Record<number, { mean: number; worst: number }> = {};
    for (let n = 1; n <= 4 * HALF_FLOAT_MAX_SAMPLES; n++) {
      half.add(frames[n % 61]);
      full.add(frames[n % 61]);
      if (n % (HALF_FLOAT_MAX_SAMPLES / 2) === 0) {
        const [a, b] = [lab.read(half.radiance), lab.read(full.radiance)];
        let mean = 0;
        let worst = 0;
        for (let i = 0; i < a.length; i += 4) {
          mean += (a[i]! - b[i]!) / b[i]! / (size * size);
          worst = Math.max(worst, Math.abs(a[i]! - b[i]!) / b[i]!);
        }
        errors[n] = { mean, worst };
      }
    }
    return { max: HALF_FLOAT_MAX_SAMPLES, errors };
  });
  console.log(`half float mean against float, relative: ${JSON.stringify(result.errors)}`);
  expect(Math.abs(result.errors[result.max]!.mean)).toBeLessThan(0.01);
  expect(result.errors[result.max]!.worst).toBeLessThan(0.05);
});

test('GlDenoiser.moving gives what Denoiser gives over 8 frames of a moving camera', async ({ page }) => {
  test.setTimeout(120_000);
  const result = await page.evaluate(async () => {
    const { Denoiser } = await lab.load('/src/post/denoiser.ts');
    const { GlDenoiser } = await lab.load('/src/gl/denoiser.ts');
    const [width, height] = [320, 180];
    const scene = await lab.open('nature-morte', width, height);
    const reference = new Denoiser(lab.device);
    reference.resize(width, height);
    const denoiser = await GlDenoiser.create(lab.context);
    const errors: number[] = [];
    let previous = scene.camera();
    for (let i = 0; i < 8; i++) {
      const camera = scene.camera(0.004 * i);
      scene.trace(i, camera);
      const inputs = await scene.copy();
      const encoder = lab.device.createCommandEncoder();
      const { radiance, albedo, normal, depth } = scene.tracer;
      const output = reference.encode(encoder, { radiance, albedo, normal, depth, camera, previousCamera: previous, reset: i === 0 });
      lab.device.queue.submit([encoder.finish()]);
      const expected = lab.fromHalves(new Uint16Array(await lab.readGpu(output)));
      const actual = lab.read(denoiser.moving(inputs, camera, previous, i === 0));
      errors.push(lab.rmse(actual, expected));
      previous = camera;
      inputs.destroy();
    }
    return { errors, error: lab.context.gl.getError() };
  });
  console.log(`moving, RMSE against WebGPU per frame: ${result.errors.map((e) => e.toFixed(5)).join(' ')}`);
  expect(result.error).toBe(0);
  expect(Math.max(...result.errors)).toBeLessThan(0.004);
});

// What the published version gives at 8, 16, 32, 64 and 128 samples (this same test, run on it): error to the reference,
// lone dark pixels, and on the floor of `materiaux`, pixels standing out of their 3 x 3 mean as the reference's do not.
// The denoised picture must never be worse at the same sample count.
const PUBLISHED: Record<string, [number, number, number?][]> = {
  'nature-morte': [[0.01978, 7], [0.01599, 2], [0.01298, 1], [0.01041, 0], [0.00823, 0]],
  materiaux: [[0.03668, 1, 298], [0.02956, 2, 247], [0.02493, 1, 256], [0.02173, 0, 260], [0.01762, 0, 199]],
  cornell: [[0.01124, 0], [0.00881, 0], [0.00847, 0], [0.00831, 0], [0.00605, 0]],
  exterieur: [[0.00508, 1], [0.00337, 1], [0.0022, 0], [0.00153, 0], [0.00108, 0]],
};

for (const id of ['nature-morte', 'materiaux', 'cornell', 'exterieur']) {
  test(`GlDenoiser.still helps a young mean and leaves a converged one, ${id}`, async ({ page }, info) => {
    test.setTimeout(400_000);
    const result = await page.evaluate(async (scene_) => {
      const { Accumulator } = await lab.load('/src/render/accumulator.ts');
      const { GlAccumulator } = await lab.load('/src/gl/accumulator.ts');
      const { GlDenoiser } = await lab.load('/src/gl/denoiser.ts');
      const [width, height] = [320, 180];
      const scene = await lab.open(scene_, width, height);
      const truth = new Accumulator(lab.device, width, height);
      for (let i = 0; i < 2048; i++) {
        scene.trace(100_000 + i);
        const encoder = lab.device.createCommandEncoder();
        truth.encode(encoder, scene.tracer, 1);
        lab.device.queue.submit([encoder.finish()]);
        if (i % 64 === 63) await lab.device.queue.onSubmittedWorkDone();
      }
      const reference = new Float32Array(await lab.readGpu(truth.radiance));
      const accumulator = await GlAccumulator.create(lab.context, width, height);
      const denoiser = await GlDenoiser.create(lab.context);
      const rows: { samples: number; raw: number; still: number; specks: number; rawSpecks: number; dark: number; grain: number }[] = [];
      // Isolated bright pixels on screen, that the reference does not have: 1.5 times the brightest of the 8 around.
      // With `dark`, the opposite: 1.5 times darker than the darkest of the 8 around.
      const specksOf = (image: Float32Array, dark = false) => {
        const lum = Float32Array.from({ length: width * height }, (_, i) =>
          [0.2126, 0.7152, 0.0722].reduce((sum, k, c) => sum + k * (image[4 * i + c]! / (1 + image[4 * i + c]!)) ** (1 / 2.2), 0),
        );
        const found = new Set<number>();
        for (let y = 1; y < height - 1; y++) {
          for (let x = 1; x < width - 1; x++) {
            const i = y * width + x;
            const around = [-width - 1, -width, -width + 1, -1, 1, width - 1, width, width + 1].map((d) => lum[i + d]!);
            const [low, high] = dark ? [lum[i]!, Math.min(...around)] : [Math.max(...around), lum[i]!];
            // And by more than 10 steps of 255: a ratio alone counts noise in the blacks.
            if (high > 1.5 * low && high - low > 0.04) found.add(i);
          }
        }
        return found;
      };
      // Grain where the reference is flat, on the floor in front of the spheres: what a young picture shows there first.
      const grainOf = (image: Float32Array) => {
        const lum = (from: Float32Array, i: number) =>
          [0.2126, 0.7152, 0.0722].reduce((sum, k, c) => sum + k * (from[4 * i + c]! / (1 + from[4 * i + c]!)) ** (1 / 2.2), 0);
        const high = (from: Float32Array, i: number) =>
          lum(from, i) - [-width - 1, -width, -width + 1, -1, 0, 1, width - 1, width, width + 1].reduce((sum, d) => sum + lum(from, i + d), 0) / 9;
        let found = 0;
        for (let y = 100; y < 127; y++) {
          for (let x = 145; x < 199; x++) {
            const flat = high(reference, y * width + x);
            if (Math.abs(flat) < 0.015 && Math.abs(high(image, y * width + x) - flat) > 0.015) found++;
          }
        }
        return found;
      };
      const real = specksOf(reference);
      const count = (image: Float32Array) => [...specksOf(image)].filter((i) => !real.has(i)).length;
      const realDark = specksOf(reference, true);
      const darkCount = (image: Float32Array) => [...specksOf(image, true)].filter((i) => !realDark.has(i)).length;
      const pictures: Record<string, string> = { reference: lab.png(reference, width, height) };
      for (let n = 1; n <= 1024; n++) {
        scene.trace(n - 1);
        const inputs = await scene.copy();
        // As in the viewer, the preview has seen this camera before the still picture starts.
        if (n === 1) denoiser.moving(inputs, scene.camera(), scene.camera(), true);
        accumulator.add(inputs);
        inputs.destroy();
        if ([4, 8, 16, 32, 64, 128, 1024].includes(n)) {
          const raw = lab.read(accumulator.radiance);
          const still = lab.read(denoiser.still(accumulator));
          rows.push({ samples: n, raw: lab.rmse(raw, reference), still: lab.rmse(still, reference), specks: count(still), rawSpecks: count(raw), dark: darkCount(still), grain: grainOf(still) });
          pictures[`raw-${n}`] = lab.png(raw, width, height);
          pictures[`still-${n}`] = lab.png(still, width, height);
        }
      }
      return { rows, pictures, error: lab.context.gl.getError() };
    }, id);
    for (const [name, data] of Object.entries(result.pictures)) writeFileSync(info.outputPath(`${name}.png`), Buffer.from(data, 'base64'));
    console.log(`still ${id}: ${result.rows.map((r) => `${r.samples} spp ${r.raw.toFixed(4)} -> ${r.still.toFixed(4)}`).join(', ')}`);
    console.log(`specks ${id}: ${result.rows.map((r) => `${r.samples} spp ${r.rawSpecks} -> ${r.specks}`).join(', ')}`);
    const young = result.rows.filter((row) => row.samples >= 8 && row.samples <= 128);
    console.log(`published ${id}: ${JSON.stringify(young.map((r) => [+r.still.toFixed(5), r.dark, r.grain]))}`);
    expect(result.error).toBe(0);
    for (const { samples, raw, still, specks } of result.rows) {
      // The published picture of the other two scenes does not pass this either.
      if (id === 'nature-morte' || id === 'materiaux') expect(still, `${samples} spp`).toBeLessThan(samples < 1024 ? raw : 1.05 * raw);
      if ((id === 'nature-morte' || id === 'materiaux') && samples >= 8 && samples <= 32) expect(specks, `${samples} spp`).toBe(0);
    }
    young.forEach(({ samples, still, dark, grain }, i) => {
      const [error, lone, rough] = PUBLISHED[id]![i]!;
      expect.soft(still, `error at ${samples} spp`).toBeLessThanOrEqual(error);
      if (id === 'nature-morte' || id === 'materiaux') expect.soft(dark, `dark pixels at ${samples} spp`).toBeLessThanOrEqual(lone);
      if (id === 'materiaux') expect.soft(grain, `grain at ${samples} spp`).toBeLessThanOrEqual(rough!);
    });
  });
}

test('cost at 640x360', async ({ page }) => {
  test.setTimeout(120_000);
  const times = await page.evaluate(async () => {
    const { GlAccumulator } = await lab.load('/src/gl/accumulator.ts');
    const { GlDenoiser } = await lab.load('/src/gl/denoiser.ts');
    const { GlDisplay } = await lab.load('/src/gl/display.ts');
    const { gl } = lab.context;
    const scene = await lab.open('nature-morte', 640, 360);
    scene.trace(0);
    const inputs = await scene.copy();
    const accumulator = await GlAccumulator.create(lab.context, 640, 360);
    const denoiser = await GlDenoiser.create(lab.context);
    const display = await GlDisplay.create(lab.context);
    lab.canvas.width = 1280;
    lab.canvas.height = 720;
    const camera = scene.camera();
    let picture = denoiser.moving(inputs, camera, camera, true);
    const pixel = new Uint8Array(4);
    const time = (work: () => void) => {
      const run = () => {
        work();
        // Reading one pixel back waits for the GPU.
        gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
      };
      run();
      const samples = Array.from({ length: 9 }, () => {
        const start = performance.now();
        for (let i = 0; i < 10; i++) work();
        run();
        return (performance.now() - start) / 11;
      });
      return Number(samples.sort((a, b) => a - b)[4]!.toFixed(2));
    };
    // The display is drawn each time, so that the read back depends on the work timed.
    const show = () => display.draw(picture, { exposure: 0, bloom: 0.03 });
    const alone = time(show);
    const moving = time(() => {
      picture = denoiser.moving(inputs, camera, camera, false);
      show();
    });
    const add = time(() => {
      accumulator.add(inputs);
      picture = accumulator.radiance;
      show();
    });
    const still = time(() => {
      picture = denoiser.still(accumulator);
      show();
    });
    return { display: alone, moving: moving - alone, accumulate: add - alone, still: still - alone };
  });
  console.log(`640x360, ms on this machine: ${JSON.stringify(times)}`);
});
