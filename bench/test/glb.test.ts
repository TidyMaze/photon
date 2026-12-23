import { WebIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, type IOR, type Specular, type Transmission, type Volume } from '@gltf-transform/extensions';
import { describe, expect, it } from 'vitest';
import { createScene, quad } from '../../src/scene/mesh';
import { sceneToGlb } from '../src/glb';

const png = async () => new Uint8Array([137, 80, 78, 71]);

function sample() {
  const scene = createScene();
  const glass = scene.material({ transmission: 1, ior: 1.36, attenuationColor: [0.5, 0.25, 0.1], attenuationDistance: 0.04 });
  const image = { width: 1, height: 1, data: new Uint8Array([255, 255, 255, 255]) };
  const floor = scene.material({ ior: 1, baseColorTexture: scene.colorImage(image), uvScale: [0.4, 0.4] });
  const lamp = scene.material({ emissive: [17, 12, 4] });
  for (const material of [glass, floor, lamp, floor]) {
    scene.add(quad([0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]), material);
  }
  return scene.build(
    { kind: 'constant', radiance: [0, 0, 0] },
    { position: [1, 2, 3], target: [0, 0, 0], fovY: 0.7, lensRadius: 0.01, focusDistance: 2, exposure: 1 },
  );
}

async function read() {
  return new WebIO().registerExtensions(ALL_EXTENSIONS).readBinary(await sceneToGlb(sample(), png));
}

describe('sceneToGlb', () => {
  it('keeps every triangle', async () => {
    const primitives = (await read()).getRoot().listMeshes().flatMap((mesh) => mesh.listPrimitives());
    expect(primitives.reduce((sum, p) => sum + p.getIndices()!.getCount() / 3, 0)).toBe(8);
    expect(primitives).toHaveLength(3);
  });
  it('keeps glass with transmission, ior and volume', async () => {
    const glass = (await read()).getRoot().listMaterials()[0]!;
    expect(glass.getExtension<Transmission>('KHR_materials_transmission')!.getTransmissionFactor()).toBe(1);
    expect(glass.getExtension<IOR>('KHR_materials_ior')!.getIOR()).toBeCloseTo(1.36, 6);
    const volume = glass.getExtension<Volume>('KHR_materials_volume')!;
    expect(volume.getThicknessFactor()).toBeGreaterThan(0);
    expect(volume.getAttenuationDistance()).toBeCloseTo(0.04, 6);
  });
  it('removes the specular lobe of an index 1 material, keeps emission above 1 and the texture scale', async () => {
    const [, floor, lamp] = (await read()).getRoot().listMaterials();
    expect(floor!.getExtension<Specular>('KHR_materials_specular')!.getSpecularFactor()).toBe(0);
    expect(floor!.getBaseColorTextureInfo()!.getExtension('KHR_texture_transform')).not.toBeNull();
    const strength = lamp!.getExtension('KHR_materials_emissive_strength') as unknown as { getEmissiveStrength(): number };
    expect(lamp!.getEmissiveFactor()[0]! * strength.getEmissiveStrength()).toBeCloseTo(17, 4);
  });
  it('holds the camera', async () => {
    const document = await read();
    const camera = document.getRoot().listCameras()[0]!;
    expect(camera.getYFov()).toBeCloseTo(0.7, 6);
    const node = document.getRoot().listNodes().find((n) => n.getCamera())!;
    expect(node.getTranslation()).toEqual([1, 2, 3]);
    // The camera looks along -Z of its node, towards the target.
    const [x, y, z, w] = node.getRotation();
    const forward = [-2 * (x * z + w * y), -2 * (y * z - w * x), -(1 - 2 * (x * x + y * y))];
    forward.forEach((value, i) => expect(value).toBeCloseTo(-[1, 2, 3][i]! / Math.hypot(1, 2, 3), 6));
  });
});
