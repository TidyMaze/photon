import { WebIO, type Document, type Material, type Node, type Primitive, type Texture, type TextureInfo } from '@gltf-transform/core';
import {
  KHRMaterialsClearcoat,
  KHRMaterialsEmissiveStrength,
  KHRMaterialsIOR,
  KHRMaterialsSheen,
  KHRMaterialsTransmission,
  KHRMaterialsVolume,
  KHRMeshQuantization,
  KHRTextureTransform,
  type Clearcoat,
  type EmissiveStrength,
  type IOR,
  type Sheen,
  type Transform,
  type Transmission,
  type Volume,
} from '@gltf-transform/extensions';
import type { CameraDesc, ImageSource, MaterialDesc, SceneData, Vec3 } from '../types';
import { computeNormals, computeTangents, createScene, type Mesh } from './mesh';

const EXTENSIONS = [
  KHRMaterialsClearcoat,
  KHRMaterialsEmissiveStrength,
  KHRMaterialsIOR,
  KHRMaterialsSheen,
  KHRMaterialsTransmission,
  KHRMaterialsVolume,
  KHRMeshQuantization,
  KHRTextureTransform,
];
const TRIANGLES = 4;

/** Loads a .gltf or .glb URL, or the bytes of a .glb. The camera frames the whole model. */
export async function loadGltf(source: string | Uint8Array): Promise<SceneData> {
  try {
    const io = new WebIO().registerExtensions(EXTENSIONS);
    const document = typeof source === 'string' ? await io.read(source) : await io.readBinary(source);
    return await toScene(document);
  } catch (error) {
    throw new Error(`Cannot read this glTF file: ${error instanceof Error ? error.message : String(error)}`);
  }
}

async function toScene(document: Document): Promise<SceneData> {
  const scene = createScene();
  const color = imageList(scene.colorImage);
  const data = imageList(scene.dataImage);
  const materials = new Map<Material | null, number>();

  const materialIndex = async (material: Material | null): Promise<number> => {
    let index = materials.get(material);
    if (index === undefined) {
      index = scene.material(material ? await describe(material, color, data) : { baseColor: [1, 1, 1], roughness: 1, metallic: 1 });
      materials.set(material, index);
    }
    return index;
  };

  const root = document.getRoot();
  const nodes: Node[] = [];
  const shown = root.getDefaultScene() ?? root.listScenes()[0];
  shown?.listChildren().forEach((child) => child.traverse((node) => nodes.push(node)));

  const bounds = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] };
  let triangles = 0;
  for (const node of nodes) {
    // shortcut: strips, fans, skins and morph targets are ignored; add them if a model needs them.
    for (const primitive of node.getMesh()?.listPrimitives() ?? []) {
      if (primitive.getMode() !== TRIANGLES) continue;
      const mesh = readPrimitive(primitive);
      const matrix = node.getWorldMatrix();
      scene.add(mesh, await materialIndex(primitive.getMaterial()), matrix);
      triangles += mesh.indices.length / 3;
      growBounds(bounds, mesh.positions, matrix);
    }
  }
  if (triangles === 0) throw new Error('it holds no triangle');
  return scene.build({ kind: 'constant', radiance: [0.8, 0.8, 0.8] }, framing(bounds.min as Vec3, bounds.max as Vec3));
}

function readPrimitive(primitive: Primitive): Mesh {
  const read = (semantic: string, size: number): Float32Array | undefined => {
    const accessor = primitive.getAttribute(semantic);
    if (!accessor) return undefined;
    const out = new Float32Array(accessor.getCount() * size);
    const element: number[] = [];
    for (let i = 0; i < accessor.getCount(); i++) out.set(accessor.getElement(i, element).slice(0, size), i * size);
    return out;
  };
  const positions = read('POSITION', 3);
  if (!positions) throw new Error('a primitive has no positions');
  const count = positions.length / 3;
  const accessor = primitive.getIndices();
  const indices = accessor
    ? Uint32Array.from({ length: accessor.getCount() }, (_, i) => accessor.getScalar(i))
    : Uint32Array.from({ length: count }, (_, i) => i);
  if (indices.length % 3 !== 0 || indices.some((i) => i >= count)) throw new Error('its indices do not match its vertices');

  const normals = read('NORMAL', 3) ?? computeNormals(positions, indices);
  const uvs = read('TEXCOORD_0', 2) ?? new Float32Array(count * 2);
  if (normals.length !== count * 3 || uvs.length !== count * 2) throw new Error('its attributes differ in length');
  const tangents = read('TANGENT', 4) ?? computeTangents({ positions, normals, uvs, indices });
  return { positions, normals, tangents, uvs, indices };
}

/** Decodes each texture once and returns its index in one of the two image lists, -1 when absent. */
function imageList(add: (image: ImageSource) => number) {
  const indices = new Map<Texture, number>();
  return async (texture: Texture | null): Promise<number> => {
    if (!texture) return -1;
    let index = indices.get(texture);
    if (index === undefined) {
      const bytes = texture.getImage() as Uint8Array<ArrayBuffer> | null;
      if (!bytes) throw new Error(`the image "${texture.getURI() || texture.getName()}" is missing`);
      const blob = new Blob([bytes], { type: texture.getMimeType() });
      index = add(await createImageBitmap(blob, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' }));
      indices.set(texture, index);
    }
    return index;
  };
}

async function describe(
  material: Material,
  color: (texture: Texture | null) => Promise<number>,
  data: (texture: Texture | null) => Promise<number>,
): Promise<Partial<MaterialDesc>> {
  const emissiveStrength =
    material.getExtension<EmissiveStrength>('KHR_materials_emissive_strength')?.getEmissiveStrength() ?? 1;
  const transmission = material.getExtension<Transmission>('KHR_materials_transmission')?.getTransmissionFactor() ?? 0;
  const volume = material.getExtension<Volume>('KHR_materials_volume');
  const clearcoat = material.getExtension<Clearcoat>('KHR_materials_clearcoat');
  const sheen = material.getExtension<Sheen>('KHR_materials_sheen');
  const attenuationDistance = volume?.getAttenuationDistance() ?? 0;
  return {
    baseColor: material.getBaseColorFactor().slice(0, 3) as Vec3,
    roughness: material.getRoughnessFactor(),
    metallic: material.getMetallicFactor(),
    emissive: material.getEmissiveFactor().map((x) => x * emissiveStrength) as Vec3,
    ior: material.getExtension<IOR>('KHR_materials_ior')?.getIOR() ?? 1.5,
    transmission,
    thinWalled: transmission > 0 && !volume?.getThicknessFactor(),
    attenuationColor: (volume?.getAttenuationColor() ?? [1, 1, 1]) as Vec3,
    attenuationDistance: Number.isFinite(attenuationDistance) ? attenuationDistance : 0,
    clearcoat: clearcoat?.getClearcoatFactor() ?? 0,
    clearcoatRoughness: clearcoat?.getClearcoatRoughnessFactor() ?? 0,
    sheenColor: (sheen?.getSheenColorFactor() ?? [0, 0, 0]) as Vec3,
    sheenRoughness: sheen?.getSheenRoughnessFactor() ?? 0,
    normalScale: material.getNormalScale(),
    uvScale: uvScale(material),
    baseColorTexture: await color(material.getBaseColorTexture()),
    emissiveTexture: await color(material.getEmissiveTexture()),
    metallicRoughnessTexture: await data(material.getMetallicRoughnessTexture()),
    normalTexture: await data(material.getNormalTexture()),
  };
}

/** One scale per material: the first texture that has a transform gives it. */
function uvScale(material: Material): [number, number] {
  const infos: (TextureInfo | null)[] = [
    material.getBaseColorTextureInfo(),
    material.getMetallicRoughnessTextureInfo(),
    material.getNormalTextureInfo(),
    material.getEmissiveTextureInfo(),
  ];
  for (const info of infos) {
    const scale = info?.getExtension<Transform>('KHR_texture_transform')?.getScale();
    if (scale) return [scale[0], scale[1]];
  }
  return [1, 1];
}

function growBounds(bounds: { min: number[]; max: number[] }, positions: Float32Array, m: ArrayLike<number>): void {
  for (let i = 0; i < positions.length; i += 3) {
    for (let k = 0; k < 3; k++) {
      const x = m[k]! * positions[i]! + m[4 + k]! * positions[i + 1]! + m[8 + k]! * positions[i + 2]! + m[12 + k]!;
      bounds.min[k] = Math.min(bounds.min[k]!, x);
      bounds.max[k] = Math.max(bounds.max[k]!, x);
    }
  }
}

function framing(min: Vec3, max: Vec3): CameraDesc {
  const target = min.map((x, k) => (x + max[k]!) / 2) as Vec3;
  const radius = Math.hypot(...max.map((x, k) => x - min[k]!)) / 2;
  const fovY = (35 * Math.PI) / 180;
  const distance = radius / Math.sin(fovY / 2);
  return {
    position: [target[0], target[1] + distance * 0.3, target[2] + distance * 0.95],
    target,
    fovY,
    lensRadius: 0,
    focusDistance: distance,
    exposure: 0,
  };
}
