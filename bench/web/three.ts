import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { HDRLoader } from 'three/examples/jsm/loaders/HDRLoader.js';
import { MeshBVH, SAH } from 'three-mesh-bvh';
import { rayStruct, wgslTagFn } from 'three-mesh-bvh/webgpu';
import { TRANSMISSIVE_BACKGROUND_ENVIRONMENT, WebGPUPathTracer } from 'three-gpu-pathtracer/webgpu';
import { PhysicalCamera } from 'three-gpu-pathtracer';
import { type Config, encodeImage, type Engine, fetchBytes, MAX_BOUNCES } from './common';

/**
 * The library jitters over the pixel square. This warps the jitter into Photon's filter,
 * a Gaussian of sigma half a pixel cut at three sigma.
 */
function useGaussianFilter(camera: PhysicalCamera): void {
  const base = (PhysicalCamera.prototype as any).getCameraRayFn;
  (camera as any).getCameraRayFn = function (this: PhysicalCamera) {
    const handle = base.call(this);
    handle.fn = wgslTagFn`
      fn getCameraRayGaussian( pixel: vec2u, sample: vec2f, resolution: vec2f, ray: ptr<function, ${rayStruct}> ) -> bool {
        let radius = 0.5 * sqrt( -2.0 * log( 1.0 - sample.x * 0.98889 ) );
        let angle = 6.283185307 * sample.y;
        return ${handle.fn}( pixel, 0.5 + radius * vec2f( cos( angle ), sin( angle ) ), resolution, ray );
      }
    `;
    return handle;
  };
}

export async function load({ glb, meta, width, height, megakernel }: Config): Promise<Engine> {
  const start = performance.now();
  const renderer = new THREE.WebGPURenderer({ antialias: false });
  await renderer.init();
  renderer.setSize(width, height, false);
  renderer.setClearColor(0x000000, 1);
  const gltf = await new GLTFLoader().parseAsync((await fetchBytes(glb)).buffer as ArrayBuffer, '');
  const scene = new THREE.Scene();
  scene.add(gltf.scene);

  if (meta.environment) {
    const map = await new HDRLoader().loadAsync(meta.environment.url);
    map.mapping = THREE.EquirectangularReflectionMapping;
    scene.environment = scene.background = map;
    // Photon turns the map by `rotation` from -Z towards +X, three.js starts it at +X.
    scene.environmentRotation.set(0, Math.PI / 2 - meta.environment.rotation, 0);
    scene.backgroundRotation.copy(scene.environmentRotation);
    scene.environmentIntensity = scene.backgroundIntensity = meta.environment.intensity;
  }

  const { position, target, fovY, lensRadius, focusDistance } = meta.camera;
  const camera = new PhysicalCamera((fovY * 180) / Math.PI, width / height, 0.001, 1000);
  camera.position.set(...position);
  camera.lookAt(...target);
  camera.focusDistance = focusDistance;
  // Diameter in millimetres.
  camera.bokehSize = lensRadius * 2000;
  useGaussianFilter(camera);

  // The same build the library would do in `setScene`, done here so that it can be timed.
  const from = performance.now();
  scene.traverse((object) => {
    const mesh = object as THREE.Mesh;
    if (mesh.isMesh) (mesh.geometry as any).boundsTree = new MeshBVH(mesh.geometry, { strategy: SAH, targetLeafSize: 5 } as any);
  });
  const bvhMs = performance.now() - from;

  const tracer = new WebGPUPathTracer(renderer) as any;
  // First: it replaces the backend, which drops the settings made before.
  if (megakernel) tracer.useMegakernel(true);
  Object.assign(tracer, {
    maxBounces: MAX_BOUNCES,
    filterGlossyFactor: 0,
    clampDirect: 0,
    clampIndirect: 0,
    transmissiveBackground: TRANSMISSIVE_BACKGROUND_ENVIRONMENT,
    renderDelay: 0,
    fadeDuration: 0,
    minSamples: 0,
    dynamicLowRes: false,
    adaptiveFrameBudget: false,
    frameBudget: width * height,
    renderToCanvas: false,
    synchronizeRenderSize: false,
  });
  tracer.setSize(width, height);
  await tracer.setScene(scene, camera);

  const device = (renderer.backend as any).device as GPUDevice;
  device.addEventListener('uncapturederror', (event) => console.error((event as GPUUncapturedErrorEvent).error.message));

  const counts = async (): Promise<{ avg: number; min: number; finished: number }> => tracer.getSampleCountsAsync();
  /** A bounded queue: submits `updates` rounds, then waits for the GPU. */
  const run = async (updates: number) => {
    for (let i = 0; i < updates; i++) tracer.renderSample();
    await device.queue.onSubmittedWorkDone();
  };
  /** Kernels compile asynchronously, and nothing renders until they are ready. */
  const until = async (done: (c: Awaited<ReturnType<typeof counts>>) => boolean, updates: number) => {
    const deadline = performance.now() + 1_800_000;
    for (let c = await counts(); !done(c); c = await counts()) {
      if (performance.now() > deadline) throw new Error(`Stuck at ${c.avg} samples`);
      await run(updates);
      if (tracer.compiling) await new Promise((resolve) => setTimeout(resolve, 20));
    }
  };

  await until((c) => c.avg >= 1, 1);
  const totalMs = performance.now() - start;

  return {
    load: { totalMs, bvhMs },
    async time(seconds) {
      tracer.maxSamples = 0;
      tracer.reset();
      await until((c) => c.avg >= 32, 8);
      const before = await counts();
      const from = performance.now();
      let ms = 0;
      while (ms < seconds * 1000) {
        await run(32);
        ms = performance.now() - from;
      }
      const samples = (await counts()).avg - before.avg;
      return { msPerSample: ms / samples, samples, ms };
    },
    async render(samples, reference) {
      tracer.stableNoise = !reference;
      tracer.maxSamples = samples;
      tracer.reset();
      await until((c) => c.finished >= 1, 8);
      const result = new THREE.RenderTarget(width, height, { type: THREE.FloatType, depthBuffer: false });
      tracer.renderTo(result, { output: 'accumulated' });
      const rgba = (await renderer.readRenderTargetPixelsAsync(result, 0, 0, width, height)) as Float32Array;
      const image = encodeImage(rgba, width * height);
      result.dispose();
      return image;
    },
  };
}
