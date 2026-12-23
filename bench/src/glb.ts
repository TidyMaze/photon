import { Document, WebIO, type Texture } from '@gltf-transform/core';
import {
  KHRMaterialsClearcoat,
  KHRMaterialsEmissiveStrength,
  KHRMaterialsIOR,
  KHRMaterialsSheen,
  KHRMaterialsSpecular,
  KHRMaterialsTransmission,
  KHRMaterialsVolume,
  KHRTextureTransform,
} from '@gltf-transform/extensions';
import type { ImageSource, SceneData, Vec3 } from '../../src/types';

/** One mesh per material, the camera, the materials and their textures. The environment travels beside the file. */
export async function sceneToGlb(scene: SceneData, encodePng: (image: ImageSource) => Promise<Uint8Array>): Promise<Uint8Array> {
  const document = new Document();
  const buffer = document.createBuffer();
  const root = document.createScene();
  const textures = async (images: ImageSource[]) => {
    const out: Texture[] = [];
    for (const image of images) {
      const bytes = (await encodePng(image)) as Uint8Array<ArrayBuffer>;
      out.push(document.createTexture().setMimeType('image/png').setImage(bytes));
    }
    return out;
  };
  const color = await textures(scene.colorImages);
  const data = await textures(scene.dataImages);

  const transform = document.createExtension(KHRTextureTransform);
  const extensions = {
    clearcoat: document.createExtension(KHRMaterialsClearcoat),
    strength: document.createExtension(KHRMaterialsEmissiveStrength),
    ior: document.createExtension(KHRMaterialsIOR),
    sheen: document.createExtension(KHRMaterialsSheen),
    specular: document.createExtension(KHRMaterialsSpecular),
    transmission: document.createExtension(KHRMaterialsTransmission),
    volume: document.createExtension(KHRMaterialsVolume),
  };

  scene.materials.forEach((m, index) => {
    const peak = Math.max(1, ...m.emissive);
    const material = document
      .createMaterial(`material-${index}`)
      .setBaseColorFactor([...m.baseColor, 1])
      .setRoughnessFactor(m.roughness)
      .setMetallicFactor(m.metallic)
      .setEmissiveFactor(m.emissive.map((x) => x / peak) as Vec3)
      .setNormalScale(m.normalScale)
      // Photon shades and emits on both sides.
      .setDoubleSided(true)
      .setBaseColorTexture(color[m.baseColorTexture] ?? null)
      .setEmissiveTexture(color[m.emissiveTexture] ?? null)
      .setMetallicRoughnessTexture(data[m.metallicRoughnessTexture] ?? null)
      .setNormalTexture(data[m.normalTexture] ?? null);
    for (const info of [
      material.getBaseColorTextureInfo(),
      material.getEmissiveTextureInfo(),
      material.getMetallicRoughnessTextureInfo(),
      material.getNormalTextureInfo(),
    ]) {
      if (info && (m.uvScale[0] !== 1 || m.uvScale[1] !== 1)) {
        info.setExtension('KHR_texture_transform', transform.createTransform().setScale(m.uvScale));
      }
    }
    material.setExtension('KHR_materials_ior', extensions.ior.createIOR().setIOR(m.ior));
    // At index 1 Photon reflects nothing, while the specular lobe of glTF still reflects at grazing angles.
    if (m.ior === 1) material.setExtension('KHR_materials_specular', extensions.specular.createSpecular().setSpecularFactor(0));
    if (peak > 1) {
      material.setExtension('KHR_materials_emissive_strength', extensions.strength.createEmissiveStrength().setEmissiveStrength(peak));
    }
    if (m.transmission > 0) {
      material.setExtension('KHR_materials_transmission', extensions.transmission.createTransmission().setTransmissionFactor(m.transmission));
      if (!m.thinWalled) {
        const volume = extensions.volume.createVolume().setThicknessFactor(0.01).setAttenuationColor(m.attenuationColor);
        if (m.attenuationDistance > 0) volume.setAttenuationDistance(m.attenuationDistance);
        material.setExtension('KHR_materials_volume', volume);
      }
    }
    if (m.clearcoat > 0) {
      const coat = extensions.clearcoat.createClearcoat().setClearcoatFactor(m.clearcoat).setClearcoatRoughnessFactor(m.clearcoatRoughness);
      material.setExtension('KHR_materials_clearcoat', coat);
    }
    if (m.sheenColor.some((x) => x > 0)) {
      const sheen = extensions.sheen.createSheen().setSheenColorFactor(m.sheenColor).setSheenRoughnessFactor(m.sheenRoughness);
      material.setExtension('KHR_materials_sheen', sheen);
    }
  });

  const materials = document.getRoot().listMaterials();
  materials.forEach((material, index) => {
    const primitive = primitiveOf(scene, index);
    if (!primitive) return;
    const accessor = (array: Float32Array | Uint32Array, type: 'SCALAR' | 'VEC2' | 'VEC3' | 'VEC4') =>
      document.createAccessor().setArray(array as Float32Array<ArrayBuffer>).setType(type).setBuffer(buffer);
    const mesh = document.createMesh().addPrimitive(
      document
        .createPrimitive()
        .setMaterial(material)
        .setIndices(accessor(primitive.indices, 'SCALAR'))
        .setAttribute('POSITION', accessor(primitive.positions, 'VEC3'))
        .setAttribute('NORMAL', accessor(primitive.normals, 'VEC3'))
        .setAttribute('TANGENT', accessor(primitive.tangents, 'VEC4'))
        .setAttribute('TEXCOORD_0', accessor(primitive.uvs, 'VEC2')),
    );
    root.addChild(document.createNode(`mesh-${index}`).setMesh(mesh));
  });

  const { position, target, fovY } = scene.camera;
  const lens = document.createCamera().setType('perspective').setYFov(fovY).setAspectRatio(16 / 9).setZNear(0.001).setZFar(1000);
  root.addChild(document.createNode('camera').setCamera(lens).setTranslation(position).setRotation(lookRotation(position, target)));

  const used = document.getRoot().listExtensionsUsed().map((extension) => extension.constructor as typeof KHRMaterialsIOR);
  return new WebIO().registerExtensions(used).writeBinary(document);
}

/** The triangles of one material, with their own vertex list. Null when it has none. */
function primitiveOf(scene: SceneData, material: number) {
  const remap = new Map<number, number>();
  const indices: number[] = [];
  scene.triangleMaterials.forEach((used, triangle) => {
    if (used !== material) return;
    for (let corner = 0; corner < 3; corner++) {
      const vertex = scene.indices[triangle * 3 + corner]!;
      let index = remap.get(vertex);
      if (index === undefined) remap.set(vertex, (index = remap.size));
      indices.push(index);
    }
  });
  if (indices.length === 0) return null;
  const pick = (source: Float32Array, size: number) => {
    const out = new Float32Array(remap.size * size);
    for (const [from, to] of remap) out.set(source.subarray(from * size, (from + 1) * size), to * size);
    return out;
  };
  return {
    indices: new Uint32Array(indices),
    positions: pick(scene.positions, 3),
    normals: pick(scene.normals, 3),
    tangents: pick(scene.tangents, 4),
    uvs: pick(scene.uvs, 2),
  };
}

/** Quaternion that turns -Z towards the target and keeps +Y up. */
function lookRotation(position: Vec3, target: Vec3): [number, number, number, number] {
  const [x, y, z] = [target[0] - position[0], target[1] - position[1], target[2] - position[2]];
  const yaw = Math.atan2(-x, -z) / 2;
  const pitch = Math.atan2(y, Math.hypot(x, z)) / 2;
  const [sy, cy, sp, cp] = [Math.sin(yaw), Math.cos(yaw), Math.sin(pitch), Math.cos(pitch)];
  return [cy * sp, sy * cp, -sy * sp, cy * cp];
}
