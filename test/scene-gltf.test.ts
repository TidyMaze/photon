import { Document, WebIO, type Material, type Primitive } from '@gltf-transform/core';
import {
  ALL_EXTENSIONS, KHRMaterialsClearcoat, KHRMaterialsEmissiveStrength, KHRMaterialsIOR, KHRMaterialsSheen,
  KHRMaterialsTransmission, KHRMaterialsVolume, KHRTextureTransform, type Transform,
} from '@gltf-transform/extensions';
import { beforeAll, describe, expect, test, vi } from 'vitest';
import { loadGltf } from '../src/scene/gltf';

beforeAll(() => {
  // Node has no image decoder: the stand-in keeps the first byte to tell images apart.
  vi.stubGlobal('createImageBitmap', async (blob: Blob) => ({ width: new Uint8Array(await blob.arrayBuffer())[0], height: 1 }));
});

// A unit square in the XY plane facing +Z, u along +X, v down.
const POSITIONS = [0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0];
const UVS = [0, 1, 1, 1, 1, 0, 0, 0];
const INDICES = [0, 1, 2, 0, 2, 3];

function square(document: Document, options: { normals?: boolean; indices?: number[] | null } = {}): Primitive {
  const buffer = document.getRoot().listBuffers()[0] ?? document.createBuffer();
  const accessor = (array: Float32Array<ArrayBuffer> | Uint16Array<ArrayBuffer>, type: 'VEC3' | 'VEC2' | 'SCALAR') =>
    document.createAccessor().setArray(array).setType(type).setBuffer(buffer);
  const primitive = document.createPrimitive()
    .setAttribute('POSITION', accessor(new Float32Array(POSITIONS), 'VEC3'))
    .setAttribute('TEXCOORD_0', accessor(new Float32Array(UVS), 'VEC2'));
  if (options.normals !== false) {
    primitive.setAttribute('NORMAL', accessor(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]), 'VEC3'));
  }
  if (options.indices !== null) primitive.setIndices(accessor(new Uint16Array(options.indices ?? INDICES), 'SCALAR'));
  return primitive;
}

const load = async (document: Document) => loadGltf(await new WebIO().registerExtensions(ALL_EXTENSIONS).writeBinary(document));

function single(primitive: (document: Document) => Primitive, document = new Document()) {
  const node = document.createNode().setMesh(document.createMesh().addPrimitive(primitive(document)));
  document.createScene().addChild(node);
  return { document, node };
}

const point = (data: Float32Array, i: number, stride = 3) => [...data.subarray(i * stride, i * stride + 3)].map((x) => +x.toFixed(5) + 0);

function faceNormal(scene: { positions: Float32Array; indices: Uint32Array }, triangle: number): number[] {
  const [a, b, c] = [0, 1, 2].map((k) => point(scene.positions, scene.indices[triangle * 3 + k]!));
  const e1 = b!.map((x, k) => x - a![k]!);
  const e2 = c!.map((x, k) => x - a![k]!);
  const n = [e1[1]! * e2[2]! - e1[2]! * e2[1]!, e1[2]! * e2[0]! - e1[0]! * e2[2]!, e1[0]! * e2[1]! - e1[1]! * e2[0]!];
  return n.map((x) => +(x / Math.hypot(...n)).toFixed(5) + 0);
}

describe('loadGltf', () => {
  test('applies nested node transforms', async () => {
    const { document, node } = single(square);
    node.setRotation([0, Math.SQRT1_2, 0, Math.SQRT1_2]).setScale([2, 1, 1]);
    const parent = document.createNode().setTranslation([10, 0, 0]).addChild(node);
    document.getRoot().listScenes()[0]!.addChild(parent);
    const scene = await load(document);
    expect(point(scene.positions, 1)).toEqual([10, 0, -2]);
    expect(point(scene.normals, 0)).toEqual([1, 0, 0]);
    expect(faceNormal(scene, 0)).toEqual([1, 0, 0]);
    expect(point(scene.tangents, 0, 4)).toEqual([0, 0, -1]);
  });

  test('a non-uniform scale transforms normals by the inverse transpose', async () => {
    const { document, node } = single(square);
    node.setRotation([0, Math.sin(Math.PI / 8), 0, Math.cos(Math.PI / 8)]);
    const parent = document.createNode().setScale([3, 1, 1]).addChild(node);
    document.getRoot().listScenes()[0]!.addChild(parent);
    const scene = await load(document);
    expect(point(scene.normals, 0)).toEqual(faceNormal(scene, 0));
  });

  test('a negative scale flips the winding and the handedness', async () => {
    const { document, node } = single(square);
    node.setScale([-1, 1, 1]);
    const scene = await load(document);
    expect(faceNormal(scene, 0)).toEqual([0, 0, 1]);
    expect(point(scene.normals, 0)).toEqual([0, 0, 1]);
    expect(scene.tangents[3]).toBe(-1);
  });

  test('computes missing normals and tangents, flat for a non-indexed primitive', async () => {
    const buffered = single((document) => square(document, { normals: false, indices: null }));
    // The first three corners only: one triangle.
    const primitive = buffered.document.getRoot().listMeshes()[0]!.listPrimitives()[0]!;
    primitive.getAttribute('POSITION')!.setArray(new Float32Array(POSITIONS.slice(0, 9)));
    primitive.getAttribute('TEXCOORD_0')!.setArray(new Float32Array(UVS.slice(0, 6)));
    const scene = await load(buffered.document);
    expect([...scene.indices]).toEqual([0, 1, 2]);
    expect(point(scene.normals, 2)).toEqual([0, 0, 1]);
    expect(point(scene.tangents, 2, 4)).toEqual([1, 0, 0]);
    expect(scene.tangents[11]).toBe(1);
  });

  test('a primitive without material gets the glTF default', async () => {
    const scene = await load(single(square).document);
    expect(scene.materials[0]).toMatchObject({ baseColor: [1, 1, 1], roughness: 1, metallic: 1, ior: 1.5 });
    expect([...scene.triangleMaterials]).toEqual([0, 0]);
  });

  test('reads factors and every supported extension', async () => {
    const document = new Document();
    const ext = <T extends new (d: Document) => any>(type: T): InstanceType<T> => document.createExtension(type);
    const material: Material = document.createMaterial()
      .setBaseColorFactor([0.1, 0.2, 0.3, 1])
      .setRoughnessFactor(0.4)
      .setMetallicFactor(0.5)
      .setEmissiveFactor([1, 0.5, 0.25])
      .setExtension('KHR_materials_emissive_strength', ext(KHRMaterialsEmissiveStrength).createEmissiveStrength().setEmissiveStrength(8))
      .setExtension('KHR_materials_ior', ext(KHRMaterialsIOR).createIOR().setIOR(1.33))
      .setExtension('KHR_materials_transmission', ext(KHRMaterialsTransmission).createTransmission().setTransmissionFactor(0.9))
      .setExtension('KHR_materials_volume', ext(KHRMaterialsVolume).createVolume().setThicknessFactor(0.01)
        .setAttenuationColor([0.6, 0.7, 0.8]).setAttenuationDistance(0.25))
      .setExtension('KHR_materials_clearcoat', ext(KHRMaterialsClearcoat).createClearcoat().setClearcoatFactor(0.7).setClearcoatRoughnessFactor(0.1))
      .setExtension('KHR_materials_sheen', ext(KHRMaterialsSheen).createSheen().setSheenColorFactor([0.3, 0.2, 0.1]).setSheenRoughnessFactor(0.6));
    const scene = await load(single((d) => square(d).setMaterial(material), document).document);
    const got = scene.materials[0]!;
    const close = (values: number[]) => values.map((x) => expect.closeTo(x, 5));
    expect(got).toMatchObject({
      baseColor: close([0.1, 0.2, 0.3]),
      emissive: close([8, 4, 2]),
      attenuationColor: close([0.6, 0.7, 0.8]),
      sheenColor: close([0.3, 0.2, 0.1]),
      thinWalled: false,
    });
    for (const [key, value] of Object.entries({
      roughness: 0.4, metallic: 0.5, ior: 1.33, transmission: 0.9, attenuationDistance: 0.25, clearcoat: 0.7,
      clearcoatRoughness: 0.1, sheenRoughness: 0.6,
    })) expect(got[key as 'ior'], key).toBeCloseTo(value, 5);
  });

  test('transmission without a volume is thin walled, and an infinite attenuation distance means none', async () => {
    const document = new Document();
    const transmission = document.createExtension(KHRMaterialsTransmission).createTransmission().setTransmissionFactor(1);
    const material = document.createMaterial().setExtension('KHR_materials_transmission', transmission);
    const scene = await load(single((d) => square(d).setMaterial(material), document).document);
    expect(scene.materials[0]).toMatchObject({ thinWalled: true, attenuationDistance: 0 });
  });

  test('textures go to the colour or data list once each, with the uv scale of the transform', async () => {
    const document = new Document();
    const texture = (tag: number) => document.createTexture().setImage(new Uint8Array([tag])).setMimeType('image/png');
    const [color, arm, normal] = [texture(1), texture(2), texture(3)];
    const material = () => document.createMaterial().setBaseColorTexture(color).setEmissiveTexture(color)
      .setMetallicRoughnessTexture(arm).setNormalTexture(normal).setNormalScale(0.5);
    const first = material();
    const transform = document.createExtension(KHRTextureTransform).createTransform().setScale([3, 4]);
    first.getBaseColorTextureInfo()!.setExtension<Transform>('KHR_texture_transform', transform);
    const { node } = single((d) => square(d).setMaterial(first), document);
    node.getMesh()!.addPrimitive(square(document).setMaterial(material()));
    const scene = await load(document);
    expect(scene.colorImages.map((image) => image.width)).toEqual([1]);
    expect(scene.dataImages.map((image) => image.width)).toEqual([2, 3]);
    expect(scene.materials[0]).toMatchObject({
      baseColorTexture: 0, emissiveTexture: 0, metallicRoughnessTexture: 0, normalTexture: 1, normalScale: 0.5, uvScale: [3, 4],
    });
    expect(scene.materials[1]).toMatchObject({ baseColorTexture: 0, uvScale: [1, 1] });
    expect([...scene.triangleMaterials]).toEqual([0, 0, 1, 1]);
  });

  test('a file that is not glTF gives a readable message', async () => {
    await expect(loadGltf(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]))).rejects.toThrow(/^Cannot read this glTF file/);
  });

  test('an index beyond the vertices is refused', async () => {
    const { document } = single((d) => square(d, { indices: [0, 1, 9] }));
    await expect(load(document)).rejects.toThrow(/^Cannot read this glTF file/);
  });

  test('a file without triangles is refused', async () => {
    const document = new Document();
    document.createScene();
    await expect(load(document)).rejects.toThrow(/no triangle/);
  });
});
