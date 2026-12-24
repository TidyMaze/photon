import { buildBvh } from '../../src/bvh/build';
import { Accumulator } from '../../src/render/accumulator';
import { cameraUniform } from '../../src/render/camera';
import { PathTracer } from '../../src/render/path-tracer';
import { createSceneGpu } from '../../src/render/scene-gpu';
import { loadGltf } from '../../src/scene/gltf';
import { type Config, encodeImage, type Engine, fetchBytes, MAX_BOUNCES } from './common';

// Between two waits for the GPU: a bounded queue, and waits too rare to weigh on the time.
const SAMPLES_PER_SYNC = 32;
const REFERENCE_OFFSET = 1 << 20;

export async function load({ glb, meta, width, height, samplesPerDispatch = 1, shared = false }: Config): Promise<Engine> {
  const start = performance.now();
  const scene = await loadGltf(await fetchBytes(glb));
  scene.camera = meta.camera;
  scene.environment = meta.environment
    ? { kind: 'hdr', ...meta.environment }
    : { kind: 'constant', radiance: [0, 0, 0] };
  const adapter = (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }))!;
  // The limits the app asks for in src/ui/viewer.ts.
  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBuffersPerShaderStage: 10,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
  device.addEventListener('uncapturederror', (event) => console.error((event as GPUUncapturedErrorEvent).error.message));
  let bvhMs = 0;
  const gpu = await createSceneGpu(device, scene, async (positions, indices) => {
    const from = performance.now();
    const bvh = await buildBvh(positions, indices);
    bvhMs = performance.now() - from;
    return bvh;
  });
  const tracer = await PathTracer.create(device, gpu, width, height);
  const accumulator = new Accumulator(device, width, height);
  const camera = cameraUniform(scene.camera, width, height);

  const dispatch = (firstSample: number, samples: number) => {
    const encoder = device.createCommandEncoder();
    tracer.encode(encoder, { camera, firstSample, samples, maxBounces: MAX_BOUNCES, clamp: 0 });
    accumulator.encode(encoder, tracer, samples, shared ? firstSample : undefined);
    device.queue.submit([encoder.finish()]);
  };
  const trace = async (from: number, count: number) => {
    for (let done = 0, waited = 0; done < count; ) {
      // Each shared sample has its own offset: one per dispatch.
      const samples = Math.min(shared ? 1 : samplesPerDispatch, count - done);
      dispatch(from + done, samples);
      done += samples;
      if (done - waited >= SAMPLES_PER_SYNC) {
        await device.queue.onSubmittedWorkDone();
        waited = done;
      }
    }
    await device.queue.onSubmittedWorkDone();
  };

  await trace(0, 1);
  const totalMs = performance.now() - start;

  return {
    load: { totalMs, bvhMs },
    async time(seconds) {
      await trace(0, 32);
      const from = performance.now();
      let samples = 0;
      let ms = 0;
      while (ms < seconds * 1000) {
        await trace(32 + samples, SAMPLES_PER_SYNC);
        samples += SAMPLES_PER_SYNC;
        ms = performance.now() - from;
      }
      return { msPerSample: ms / samples, samples, ms };
    },
    async render(samples, reference) {
      accumulator.reset();
      await trace(reference ? REFERENCE_OFFSET : 0, samples);
      const bytesPerRow = width * 16;
      const pixels = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const encoder = device.createCommandEncoder();
      const texture = shared ? accumulator.picture : accumulator.radiance;
      encoder.copyTextureToBuffer({ texture }, { buffer: pixels, bytesPerRow }, [width, height]);
      device.queue.submit([encoder.finish()]);
      await pixels.mapAsync(GPUMapMode.READ);
      const image = encodeImage(new Float32Array(pixels.getMappedRange()), width * height);
      pixels.destroy();
      return image;
    },
  };
}
