import type { MaterialDesc, SceneData, Vec3 } from '../../types';
import { loadGltf } from '../gltf';
import { createScene, placement, transformPositions } from '../mesh';

export type SceneBuilder = ReturnType<typeof createScene>;

async function loadImage(url: string): Promise<ImageBitmap> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Image ${url}: HTTP ${response.status}`);
  return createImageBitmap(await response.blob(), { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
}

/** A Poly Haven texture set as a material. `arm` holds occlusion, roughness and metalness. */
export async function texturedMaterial(scene: SceneBuilder, id: string, desc: Partial<MaterialDesc>): Promise<number> {
  const [diffuse, normal, arm] = await Promise.all(
    ['diff', 'nor', 'arm'].map((map) => loadImage(`${import.meta.env.BASE_URL}assets/textures/${id}/${map}.jpg`)),
  );
  return scene.material({
    baseColor: [0.9, 0.9, 0.9],
    roughness: 1,
    baseColorTexture: scene.colorImage(diffuse!),
    normalTexture: scene.dataImage(normal!),
    metallicRoughnessTexture: scene.dataImage(arm!),
    ...desc,
  });
}

export const loadModel = (id: string): Promise<SceneData> => loadGltf(`${import.meta.env.BASE_URL}assets/models/${id}/${id}.gltf`);

/** Places a model so the centre of its footprint is at (x, z) and its lowest point at height y. */
export function rest(
  scene: SceneBuilder,
  model: SceneData,
  { at: [x, y, z], rotationY = 0, scale = 1 }: { at: Vec3; rotationY?: number; scale?: number },
): void {
  const turned = transformPositions(model.positions, placement({ rotationY, scale }));
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  turned.forEach((value, i) => {
    min[i % 3] = Math.min(min[i % 3]!, value);
    max[i % 3] = Math.max(max[i % 3]!, value);
  });
  const position: Vec3 = [x - (min[0]! + max[0]!) / 2, y - min[1]!, z - (min[2]! + max[2]!) / 2];
  scene.addScene(model, placement({ position, rotationY, scale }));
}
