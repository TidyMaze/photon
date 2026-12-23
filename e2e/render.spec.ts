import { mkdirSync, writeFileSync } from 'node:fs';
import { expect, test } from '@playwright/test';

test('Chrome path traces the Cornell box at 1280x720', async ({ page }) => {
  test.setTimeout(180_000);
  const errors: string[] = [];
  page.on('console', (message) => {
    // The page has no favicon yet.
    if (message.type() === 'error' && !message.location().url.endsWith('favicon.ico')) {
      errors.push(`${message.text()} ${message.location().url}`);
    }
  });
  page.on('pageerror', (error) => errors.push(error.message));
  await page.goto('/');

  const result = await page.evaluate(async () => {
    const load = (path: string) => import(path);
    const { demos } = (await load('/src/scene/demos.ts')) as typeof import('../src/scene/demos');
    const { createSceneGpu } = (await load('/src/render/scene-gpu.ts')) as typeof import('../src/render/scene-gpu');
    const { PathTracer } = (await load('/src/render/path-tracer.ts')) as typeof import('../src/render/path-tracer');
    const { Accumulator } = (await load('/src/render/accumulator.ts')) as typeof import('../src/render/accumulator');
    const { cameraUniform } = (await load('/src/render/camera.ts')) as typeof import('../src/render/camera');
    const [width, height, samples] = [1280, 720, 64];

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    // The path tracer binds 9 storage buffers, one more than the default limit.
    const device = await adapter!.requestDevice({
      requiredFeatures: ['timestamp-query'],
      requiredLimits: { maxStorageBuffersPerShaderStage: 10 },
    });
    device.pushErrorScope('validation');
    const scene = await demos.find((demo) => demo.id === 'cornell')!.load();
    const gpu = await createSceneGpu(device, scene);
    const tracer = await PathTracer.create(device, gpu, width, height);
    const accumulator = new Accumulator(device, width, height);
    const camera = cameraUniform(scene.camera, width, height);

    const querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
    const stamps = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const stampsRead = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const milliseconds: number[] = [];
    for (let firstSample = 0; firstSample < samples; firstSample++) {
      const encoder = device.createCommandEncoder();
      // Times the tracer's own pass, so that it needs no hook for timing.
      const beginPass = encoder.beginComputePass;
      encoder.beginComputePass = () =>
        beginPass.call(encoder, { timestampWrites: { querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } });
      tracer.encode(encoder, { camera, firstSample, samples: 1 });
      encoder.beginComputePass = beginPass;
      accumulator.encode(encoder, tracer, 1);
      encoder.resolveQuerySet(querySet, 0, 2, stamps, 0);
      encoder.copyBufferToBuffer(stamps, 0, stampsRead, 0, 16);
      device.queue.submit([encoder.finish()]);
      await stampsRead.mapAsync(GPUMapMode.READ);
      const [begin, end] = new BigUint64Array(stampsRead.getMappedRange());
      milliseconds.push(Number(end! - begin!) / 1e6);
      stampsRead.unmap();
    }

    const bytesPerRow = width * 16;
    const pixels = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture: accumulator.radiance }, { buffer: pixels, bytesPerRow }, [width, height]);
    device.queue.submit([encoder.finish()]);
    const error = await device.popErrorScope();
    await pixels.mapAsync(GPUMapMode.READ);
    const radiance = new Float32Array(pixels.getMappedRange());

    // Exposure 1 and the sRGB curve: the real tone mapping lives elsewhere.
    const image = new ImageData(width, height);
    let bad = 0;
    const sum = [0, 0, 0];
    for (let i = 0; i < width * height; i++) {
      for (let c = 0; c < 3; c++) {
        const value = radiance[i * 4 + c]!;
        if (!Number.isFinite(value) || value < 0) bad++;
        sum[c]! += value;
        const clipped = Math.min(1, value);
        image.data[i * 4 + c] = 255 * (clipped <= 0.0031308 ? 12.92 * clipped : 1.055 * clipped ** (1 / 2.4) - 0.055);
      }
      image.data[i * 4 + 3] = 255;
    }
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    canvas.getContext('2d')!.putImageData(image, 0, 0);
    const colourAt = (u: number, v: number) => {
      const out = [0, 0, 0];
      for (let y = -8; y < 8; y++) {
        for (let x = -8; x < 8; x++) {
          const at = (Math.floor(v * height) + y) * width + Math.floor(u * width) + x;
          for (let c = 0; c < 3; c++) out[c]! += radiance[at * 4 + c]! / 256;
        }
      }
      return out;
    };
    return {
      error: error?.message ?? null,
      bad,
      mean: sum.map((value) => value / (width * height)),
      redWall: colourAt(0.27, 0.5),
      greenWall: colourAt(0.73, 0.5),
      outside: colourAt(0.03, 0.5),
      milliseconds: milliseconds.sort((a, b) => a - b)[samples / 2]!,
      png: canvas.toDataURL('image/png'),
    };
  });

  mkdirSync('test-results', { recursive: true });
  writeFileSync('test-results/cornell.png', Buffer.from(result.png.split(',')[1]!, 'base64'));
  const { png: _png, ...measured } = result;
  console.log(JSON.stringify(measured));
  expect(errors).toEqual([]);
  expect(result.error).toBeNull();
  expect(result.bad).toBe(0);
  expect(result.redWall[0]).toBeGreaterThan(3 * result.redWall[1]!);
  expect(result.greenWall[1]).toBeGreaterThan(1.5 * result.greenWall[0]!);
  expect(result.outside).toEqual([0, 0, 0]);
});
