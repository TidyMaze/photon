import { demos } from '../../src/scene/demos';
import type { EnvironmentDesc, ImageSource } from '../../src/types';
import { sceneToGlb } from '../src/glb';
import { type SceneMeta, toBase64 } from './common';

async function encodePng(image: ImageSource): Promise<Uint8Array> {
  const canvas = new OffscreenCanvas(image.width, image.height);
  const context = canvas.getContext('2d')!;
  if ('data' in image) context.putImageData(new ImageData(new Uint8ClampedArray(image.data), image.width, image.height), 0, 0);
  else context.drawImage(image, 0, 0);
  return new Uint8Array(await (await canvas.convertToBlob({ type: 'image/png' })).arrayBuffer());
}

function environmentOf(id: string, environment: EnvironmentDesc): SceneMeta['environment'] {
  // None of the references has Photon's procedural sky, so all three light `exterieur` with the same photograph.
  if (environment.kind === 'sky') return { url: '/assets/hdri/lythwood_room.hdr', rotation: 0, intensity: 1 };
  if (environment.kind === 'hdr') return environment;
  if (environment.radiance.some((x) => x !== 0)) throw new Error(`Constant environment not handled: ${id}`);
  return null;
}

export async function exportScene(id: string) {
  const scene = await demos.find((demo) => demo.id === id)!.load();
  const glb = await sceneToGlb(scene, encodePng);
  const meta: SceneMeta = { camera: scene.camera, environment: environmentOf(id, scene.environment) };
  return { glb: toBase64(glb), meta, triangles: scene.indices.length / 3, materials: scene.materials };
}
