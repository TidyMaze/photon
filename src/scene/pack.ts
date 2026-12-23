import type { MaterialDesc, SceneData } from '../types';

/** Bytes of group 0 bindings 2, 3 and 4. */
export interface PackedScene {
  triangles: Uint32Array;
  vertices: Uint32Array;
  materials: Uint32Array;
}

const MATERIAL_WORDS = 32;

export function packScene(scene: SceneData): PackedScene {
  return {
    triangles: packTriangles(scene),
    vertices: packVertices(scene),
    materials: packMaterials(scene.materials),
  };
}

function packTriangles({ indices, triangleMaterials }: SceneData): Uint32Array {
  const out = new Uint32Array(triangleMaterials.length * 4);
  triangleMaterials.forEach((material, i) => {
    out.set(indices.subarray(i * 3, i * 3 + 3), i * 4);
    out[i * 4 + 3] = material;
  });
  return out;
}

function packVertices({ normals, tangents, uvs }: SceneData): Uint32Array {
  const count = normals.length / 3;
  const out = new Uint32Array(count * 4);
  const uvBits = new Uint32Array(uvs.buffer, uvs.byteOffset, uvs.length);
  for (let i = 0; i < count; i++) {
    out[i * 4] = octEncode(normals[i * 3]!, normals[i * 3 + 1]!, normals[i * 3 + 2]!);
    const tangent = octEncode(tangents[i * 4]!, tangents[i * 4 + 1]!, tangents[i * 4 + 2]!);
    // Bit 0 set: handedness -1.
    out[i * 4 + 1] = tangents[i * 4 + 3]! < 0 ? tangent | 1 : tangent & ~1;
    out[i * 4 + 2] = uvBits[i * 2]!;
    out[i * 4 + 3] = uvBits[i * 2 + 1]!;
  }
  return out;
}

/** Unit vector to the 2x16 snorm word that WGSL `unpack2x16snorm` then `oct_decode` read back. */
function octEncode(x: number, y: number, z: number): number {
  const scale = 1 / (Math.abs(x) + Math.abs(y) + Math.abs(z));
  let u = x * scale;
  let v = y * scale;
  if (z < 0) {
    const foldedU = (1 - Math.abs(v)) * (u >= 0 ? 1 : -1);
    v = (1 - Math.abs(u)) * (v >= 0 ? 1 : -1);
    u = foldedU;
  }
  return ((snorm16(v) << 16) | snorm16(u)) >>> 0;
}

function snorm16(value: number): number {
  return Math.round(Math.max(-1, Math.min(1, value)) * 32767) & 0xffff;
}

/** Mirrors the WGSL struct `Material` in common.wgsl. */
function packMaterials(materials: MaterialDesc[]): Uint32Array {
  const buffer = new ArrayBuffer(materials.length * MATERIAL_WORDS * 4);
  const floats = new Float32Array(buffer);
  const ints = new Int32Array(buffer);
  materials.forEach((m, i) => {
    const at = i * MATERIAL_WORDS;
    floats.set(
      [
        ...m.baseColor, m.roughness,
        ...m.emissive, m.metallic,
        ...m.attenuationColor, m.attenuationDistance,
        ...m.sheenColor, m.sheenRoughness,
        m.ior, m.transmission, m.clearcoat, m.clearcoatRoughness,
      ],
      at,
    );
    ints.set([m.baseColorTexture, m.metallicRoughnessTexture, m.normalTexture, m.emissiveTexture], at + 20);
    floats.set([...m.uvScale, m.normalScale], at + 24);
    ints[at + 27] = m.thinWalled ? 1 : 0;
  });
  return new Uint32Array(buffer);
}
