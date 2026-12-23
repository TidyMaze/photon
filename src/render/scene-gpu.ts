import { buildBvh } from '../bvh/build';
import { createEnvironment } from '../light/environment';
import { buildLights } from '../light/emitters';
import { packScene } from '../scene/pack';
import { uploadTextures } from '../scene/textures';
import type { Bvh, SceneData } from '../types';

export interface SceneGpu {
  /** Group 0, by binding. */
  resources: Record<number, GPUBindingResource>;
  /** Probability that a light sample goes to the environment rather than to a lamp. */
  envProbability: number;
  destroy(): void;
}

export async function createSceneGpu(
  device: GPUDevice,
  scene: SceneData,
  build: (positions: Float32Array, indices: Uint32Array) => Promise<Bvh> = buildBvh,
): Promise<SceneGpu> {
  // The BVH builds in its worker while the rest is packed and uploaded here.
  const building = Promise.allSettled([build(scene.positions, scene.indices), createEnvironment(device, scene.environment)]);
  const made: { destroy(): void }[] = [];
  const keep = <T extends { destroy(): void }>(resource: T): T => {
    made.push(resource);
    return resource;
  };
  try {
    const packed = packScene(scene);
    const lights = buildLights(scene);
    const color = keep(uploadTextures(device, scene.colorImages, 'rgba8unorm-srgb'));
    const data = keep(uploadTextures(device, scene.dataImages, 'rgba8unorm'));
    const [bvh, environment] = await building;
    if (bvh.status === 'rejected') throw bvh.reason;
    if (environment.status === 'rejected') throw environment.reason;
    const { nodes, triangles } = bvh.value;
    const storage = [nodes, triangles, packed.triangles, packed.vertices, packed.materials, new Uint32Array(lights)];
    const buffers = storage.map((content) => keep(upload(device, content)));
    const sampler = device.createSampler({
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
    });

    const resources: Record<number, GPUBindingResource> = {
      ...environment.value.resources,
      10: color.createView({ dimension: '2d-array' }),
      11: data.createView({ dimension: '2d-array' }),
      12: sampler,
    };
    buffers.forEach((buffer, binding) => (resources[binding] = { buffer }));

    const lampCount = new Uint32Array(lights)[0]!;
    const sky = scene.environment;
    const darkSky = sky.kind === 'constant' && sky.radiance.every((value) => value === 0);
    return {
      resources,
      envProbability: lampCount === 0 ? 1 : darkSky ? 0 : 0.5,
      destroy() {
        buffers.forEach((buffer) => buffer.destroy());
        color.destroy();
        data.destroy();
        environment.value.destroy();
      },
    };
  } catch (error) {
    made.forEach((resource) => resource.destroy());
    // The environment may still be on its way: freed when it arrives, without holding the error back.
    void building.then(([, environment]) => environment.status === 'fulfilled' && environment.value.destroy());
    throw error;
  }
}

function upload(device: GPUDevice, data: Uint32Array | Float32Array): GPUBuffer {
  const buffer = device.createBuffer({
    size: Math.max(16, data.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
  return buffer;
}
