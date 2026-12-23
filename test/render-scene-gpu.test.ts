import { describe, expect, test } from 'vitest';
import { createSceneGpu } from '../src/render/scene-gpu';
import { cornell } from '../src/scene/demos/cornell';
import type { Bvh, SceneData } from '../src/types';
import { gpuDevice } from './gpu';

/** A build that only ends when the test says so. */
function heldBuild() {
  let fail!: (error: Error) => void;
  const promise = new Promise<Bvh>((_, reject) => (fail = reject));
  return { build: () => promise, fail };
}

function onImages(scene: SceneData, read: () => void): SceneData {
  return Object.defineProperty(scene, 'colorImages', { get: () => (read(), []) });
}

/** Records what `run` creates on the device, and what of it was destroyed. */
async function resources(device: GPUDevice, run: () => Promise<unknown>) {
  const { createTexture, createBuffer } = device;
  const made: string[] = [];
  const freed: string[] = [];
  const track = <T extends { destroy(): void }>(kind: string, resource: T): T => {
    const name = `${kind} ${made.push(kind)}`;
    const destroy = resource.destroy.bind(resource);
    resource.destroy = () => {
      freed.push(name);
      destroy();
    };
    return resource;
  };
  device.createTexture = (descriptor) => track('texture', createTexture.call(device, descriptor));
  device.createBuffer = (descriptor) => track('buffer', createBuffer.call(device, descriptor));
  try {
    await run();
  } finally {
    Object.assign(device, { createTexture, createBuffer });
  }
  return { made: made.map((kind, i) => `${kind} ${i + 1}`).sort(), freed: freed.sort() };
}

describe('loading a scene', () => {
  test('a failed BVH build leaves no texture or buffer behind', async () => {
    const device = await gpuDevice();
    const failure = new Error('build failed');
    const { made, freed } = await resources(device, () =>
      expect(createSceneGpu(device, cornell(), () => Promise.reject(failure))).rejects.toBe(failure),
    );
    expect(made.length).toBeGreaterThan(3);
    expect(freed).toEqual(made);
  });

  test('a failed upload leaves no texture or buffer behind', async () => {
    const device = await gpuDevice();
    const scene = cornell();
    // Refused after the colour textures were made.
    Object.defineProperty(scene, 'dataImages', {
      get: () => {
        throw new Error('upload failed');
      },
    });
    const { build, fail } = heldBuild();
    const { made, freed } = await resources(device, async () => {
      await expect(createSceneGpu(device, scene, build)).rejects.toThrow('upload failed');
      fail(new Error('build failed'));
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    expect(freed).toEqual(made);
  });

  test('the textures are prepared while the BVH builds', async () => {
    const device = await gpuDevice();
    const { build, fail } = heldBuild();
    let read = false;
    const loading = createSceneGpu(device, onImages(cornell(), () => (read = true)), build);
    expect(read).toBe(true);
    fail(new Error('build failed'));
    await expect(loading).rejects.toThrow('build failed');
  });

  // Vitest fails the run on a rejection nobody handled.
  test('a build that fails after the packing did is still handled', async () => {
    const device = await gpuDevice();
    const { build, fail } = heldBuild();
    const broken = onImages(cornell(), () => {
      throw new Error('packing failed');
    });
    await expect(createSceneGpu(device, broken, build)).rejects.toThrow('packing failed');
    fail(new Error('build failed'));
    await new Promise((resolve) => setTimeout(resolve, 20));
  });
});
