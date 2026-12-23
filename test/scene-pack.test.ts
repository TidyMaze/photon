import { describe, expect, test } from 'vitest';
import { packScene } from '../src/scene/pack';
import { shader } from '../src/shaders/compose';
import { DEFAULT_MATERIAL, type MaterialDesc, type SceneData } from '../src/types';
import { compute, gpuBuffer } from './gpu';

function sceneWith(normals: number[], materials: MaterialDesc[], handedness: number[] = []): SceneData {
  const count = normals.length / 3;
  const tangents = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    // Any unit vector does: only the encoding is under test.
    tangents.set([normals[i * 3 + 1]!, normals[i * 3 + 2]!, normals[i * 3]!, handedness[i] ?? 1], i * 4);
  }
  return {
    positions: new Float32Array(count * 3),
    normals: new Float32Array(normals),
    tangents,
    uvs: Float32Array.from({ length: count * 2 }, (_, i) => i * 0.25 - 3),
    indices: new Uint32Array([0, 1, 2, 3, 4, 5]),
    triangleMaterials: new Uint32Array([0, materials.length - 1]),
    materials,
    colorImages: [],
    dataImages: [],
    environment: { kind: 'constant', radiance: [0, 0, 0] },
    camera: { position: [0, 0, 1], target: [0, 0, 0], fovY: 1, lensRadius: 0, focusDistance: 1, exposure: 0 },
  };
}

function directions(count: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < count; i++) {
    const z = 1 - (2 * (i + 0.5)) / count;
    const phi = i * 2.39996323;
    out.push(Math.sqrt(1 - z * z) * Math.cos(phi), Math.sqrt(1 - z * z) * Math.sin(phi), z);
  }
  return out;
}

describe('packScene', () => {
  test('a triangle holds its three indices and its material', () => {
    const scene = sceneWith(directions(6), [DEFAULT_MATERIAL, DEFAULT_MATERIAL]);
    expect([...packScene(scene).triangles]).toEqual([0, 1, 2, 0, 3, 4, 5, 1]);
  });

  test('WGSL decodes normal, tangent, handedness and uv of every vertex', async () => {
    const count = 512;
    const normals = directions(count);
    const handedness = Array.from({ length: count }, (_, i) => (i % 3 === 0 ? -1 : 1));
    const scene = sceneWith(normals, [DEFAULT_MATERIAL], handedness);
    const code = `${shader('common')}
      @group(0) @binding(0) var<storage> vertices: array<vec4u>;
      @group(3) @binding(0) var<storage, read_write> out: array<f32>;
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
        let v = vertices[id.x];
        let n = oct_decode(unpack2x16snorm(v.x));
        let t = oct_decode(unpack2x16snorm(v.y));
        let o = id.x * 9u;
        out[o] = n.x; out[o + 1u] = n.y; out[o + 2u] = n.z;
        out[o + 3u] = t.x; out[o + 4u] = t.y; out[o + 5u] = t.z;
        out[o + 6u] = select(1.0, -1.0, (v.y & 1u) == 1u);
        out[o + 7u] = bitcast<f32>(v.z); out[o + 8u] = bitcast<f32>(v.w);
      }`;
    const buffer = await gpuBuffer(packScene(scene).vertices);
    const out = new Float32Array(
      await compute({ code, outputBytes: count * 36, workgroups: [8], resources: { 0: { 0: { buffer } } } }),
    );
    const degrees = (got: ArrayLike<number>, want: ArrayLike<number>) =>
      (Math.hypot(got[0]! - want[0]!, got[1]! - want[1]!, got[2]! - want[2]!) * 180) / Math.PI;
    for (let i = 0; i < count; i++) {
      const o = i * 9;
      expect(degrees(out.subarray(o, o + 3), normals.slice(i * 3, i * 3 + 3))).toBeLessThan(0.01);
      expect(degrees(out.subarray(o + 3, o + 6), scene.tangents.subarray(i * 4, i * 4 + 3))).toBeLessThan(0.01);
      expect(out[o + 6]).toBe(handedness[i]);
      expect([out[o + 7], out[o + 8]]).toEqual([scene.uvs[i * 2], scene.uvs[i * 2 + 1]]);
    }
  });

  test('WGSL reads every field of a material back through the Material struct', async () => {
    const material: MaterialDesc = {
      baseColor: [0.1, 0.2, 0.3],
      roughness: 0.4,
      metallic: 0.5,
      emissive: [6, 7, 8],
      ior: 1.33,
      transmission: 0.9,
      attenuationColor: [0.11, 0.12, 0.13],
      attenuationDistance: 0.14,
      clearcoat: 0.15,
      clearcoatRoughness: 0.16,
      sheenColor: [0.17, 0.18, 0.19],
      sheenRoughness: 0.21,
      thinWalled: true,
      normalScale: 0.22,
      uvScale: [2.5, 3.5],
      baseColorTexture: 1,
      metallicRoughnessTexture: 2,
      normalTexture: 3,
      emissiveTexture: -1,
    };
    const fields = [
      'baseColor.x', 'baseColor.y', 'baseColor.z', 'roughness', 'emissive.x', 'emissive.y', 'emissive.z', 'metallic',
      'attenuationColor.x', 'attenuationColor.y', 'attenuationColor.z', 'attenuationDistance',
      'sheenColor.x', 'sheenColor.y', 'sheenColor.z', 'sheenRoughness', 'ior', 'transmission', 'clearcoat',
      'clearcoatRoughness', 'baseColorTexture', 'metallicRoughnessTexture', 'normalTexture', 'emissiveTexture',
      'uvScale.x', 'uvScale.y', 'normalScale', 'thinWalled',
    ];
    const code = `${shader('common')}
      @group(0) @binding(0) var<storage> materials: array<Material>;
      @group(3) @binding(0) var<storage, read_write> out: array<f32>;
      @compute @workgroup_size(1) fn main() {
        ${fields.map((field, i) => `out[${i}] = f32(materials[1].${field});`).join('\n')}
      }`;
    const packed = packScene(sceneWith(directions(6), [DEFAULT_MATERIAL, material])).materials;
    expect(packed.byteLength).toBe(256);
    const buffer = await gpuBuffer(packed);
    const out = new Float32Array(
      await compute({ code, outputBytes: fields.length * 4, workgroups: [1], resources: { 0: { 0: { buffer } } } }),
    );
    const want = [
      0.1, 0.2, 0.3, 0.4, 6, 7, 8, 0.5, 0.11, 0.12, 0.13, 0.14, 0.17, 0.18, 0.19, 0.21, 1.33, 0.9, 0.15, 0.16,
      1, 2, 3, -1, 2.5, 3.5, 0.22, 1,
    ];
    want.forEach((value, i) => expect(out[i], fields[i]).toBeCloseTo(value, 6));
  });
});
