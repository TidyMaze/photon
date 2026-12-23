import { describe, expect, test } from 'vitest';
import {
  createScene, fillet, lathe, plane, quad, roundedBox, transformMesh, transformPositions, placement, uvSphere, type Mesh,
} from '../src/scene/mesh';

type V = [number, number, number];
const sub = (a: V, b: V): V => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: V, b: V) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: V, b: V): V => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const at = (data: Float32Array, i: number, stride = 3): V => [data[i * stride]!, data[i * stride + 1]!, data[i * stride + 2]!];

function triangles(mesh: Mesh): [number, number, number][] {
  return Array.from({ length: mesh.indices.length / 3 }, (_, i) => [...mesh.indices.subarray(i * 3, i * 3 + 3)] as V);
}

/** Every directed edge of a closed, consistently wound surface appears once, and its opposite once. */
function expectClosed(mesh: Mesh): void {
  const key = (i: number) => at(mesh.positions, i).map((c) => Math.round(c * 1e6)).join(',');
  const edges = new Map<string, number>();
  for (const [a, b, c] of triangles(mesh)) {
    for (const [from, to] of [[a, b], [b, c], [c, a]] as const) {
      const edge = `${key(from)}>${key(to)}`;
      edges.set(edge, (edges.get(edge) ?? 0) + 1);
    }
  }
  const wrong = [...edges].filter(([edge, count]) => count !== 1 || edges.get(edge.split('>').reverse().join('>')) !== 1);
  expect(wrong).toEqual([]);
}

function volume(mesh: Mesh): number {
  return triangles(mesh).reduce(
    (sum, [a, b, c]) => sum + dot(at(mesh.positions, a), cross(at(mesh.positions, b), at(mesh.positions, c))) / 6,
    0,
  );
}

function expectValidFrames(mesh: Mesh): void {
  for (const [a, b, c] of triangles(mesh)) {
    const face = cross(sub(at(mesh.positions, b), at(mesh.positions, a)), sub(at(mesh.positions, c), at(mesh.positions, a)));
    const area = Math.hypot(...face);
    expect(area).toBeGreaterThan(1e-12);
    for (const i of [a, b, c]) expect(dot(face, at(mesh.normals, i)) / area).toBeGreaterThan(0.5);
  }
  for (let i = 0; i < mesh.positions.length / 3; i++) {
    const n = at(mesh.normals, i);
    const t = at(mesh.tangents, i, 4);
    expect(Math.hypot(...n)).toBeCloseTo(1, 5);
    expect(Math.hypot(...t)).toBeCloseTo(1, 5);
    expect(dot(n, t)).toBeCloseTo(0, 5);
    expect(Math.abs(mesh.tangents[i * 4 + 3]!)).toBe(1);
  }
}

/** The tangent follows +u and `cross(n, t) * w` follows -v, the glTF normal map convention. */
function expectTangentsFollowUv(mesh: Mesh): void {
  let checked = 0;
  for (const [a, b, c] of triangles(mesh)) {
    const e1 = sub(at(mesh.positions, b), at(mesh.positions, a));
    const e2 = sub(at(mesh.positions, c), at(mesh.positions, a));
    const du1 = mesh.uvs[b * 2]! - mesh.uvs[a * 2]!;
    const dv1 = mesh.uvs[b * 2 + 1]! - mesh.uvs[a * 2 + 1]!;
    const du2 = mesh.uvs[c * 2]! - mesh.uvs[a * 2]!;
    const dv2 = mesh.uvs[c * 2 + 1]! - mesh.uvs[a * 2 + 1]!;
    const det = du1 * dv2 - du2 * dv1;
    if (Math.abs(det) < 1e-12) continue;
    const dPdu = e1.map((x, k) => (x * dv2 - e2[k]! * dv1) / det) as V;
    const dPdv = e1.map((x, k) => (e2[k]! * du1 - x * du2) / det) as V;
    const n = at(mesh.normals, a);
    const t = at(mesh.tangents, a, 4);
    // Near a pole the triangle is a poor estimate of the surface derivative.
    if (Math.abs(n[1]) > 0.98 && Math.hypot(...dPdu) < 0.5) continue;
    const bitangent = cross(n, t).map((x) => x * mesh.tangents[a * 4 + 3]!) as V;
    expect(dot(t, dPdu)).toBeGreaterThan(0);
    expect(dot(bitangent, dPdv)).toBeLessThan(0);
    checked++;
  }
  expect(checked).toBeGreaterThan(0);
}

// A drinking glass: thick base, outer wall, rim, inner wall.
const glass: [number, number][] = [[0, 0], [0.04, 0], [0.04, 0.1], [0.036, 0.1], [0.036, 0.012], [0, 0.012]];
const prismArea = (segments: number) => (segments / 2) * Math.sin((2 * Math.PI) / segments);

describe('procedural meshes', () => {
  const closed: [string, () => Mesh][] = [
    ['sphere', () => uvSphere(0.5, 64, 32)],
    ['rounded box', () => roundedBox(0.4, 0.2, 0.3, 0.02, 4)],
    ['lathe', () => lathe(glass, 48)],
    ['filleted lathe', () => lathe(fillet(glass, 0.0015, 3), 48)],
  ];

  test.each(closed)('%s is closed, faces outwards and has valid frames', (_name, build) => {
    const mesh = build();
    expectClosed(mesh);
    expectValidFrames(mesh);
    expectTangentsFollowUv(mesh);
    expect(volume(mesh)).toBeGreaterThan(0);
  });

  test('plane faces +Y and quad follows its winding', () => {
    for (const mesh of [plane(2, 3), quad([0, 0, 0], [0, 0, 1], [1, 0, 1], [1, 0, 0])]) {
      expectValidFrames(mesh);
      expectTangentsFollowUv(mesh);
      expect(mesh.normals[1]).toBeCloseTo(1, 6);
    }
    expect(plane(2, 3).positions.reduce((max, x) => Math.max(max, x), 0)).toBeCloseTo(1.5, 6);
  });

  test('sphere normals are radial and its volume matches 4/3 pi r^3', () => {
    const mesh = uvSphere(0.5, 128, 64);
    for (let i = 0; i < mesh.positions.length / 3; i++) {
      expect(dot(at(mesh.normals, i), at(mesh.positions, i)) / 0.5).toBeCloseTo(1, 4);
    }
    expect(volume(mesh) / ((4 / 3) * Math.PI * 0.125)).toBeCloseTo(1, 2);
  });

  test('the lathe volume is the one of the prism it approximates', () => {
    const expected = prismArea(48) * (0.04 ** 2 * 0.1 - 0.036 ** 2 * (0.1 - 0.012));
    expect(volume(lathe(glass, 48)) / expected).toBeCloseTo(1, 4);
  });

  test('a rounded box spans its size and loses a little volume to the bevel', () => {
    const mesh = roundedBox(0.4, 0.2, 0.3, 0.02, 8);
    const xs = mesh.positions.filter((_, i) => i % 3 === 0);
    expect(Math.max(...xs) - Math.min(...xs)).toBeCloseTo(0.4, 6);
    // Steiner formula: inner box, slabs on its faces, quarter cylinders on its edges, a sphere.
    const [a, b, c, r] = [0.36, 0.16, 0.26, 0.02];
    const steiner = a * b * c + 2 * r * (a * b + b * c + c * a) + Math.PI * r * r * (a + b + c) + (4 / 3) * Math.PI * r ** 3;
    expect(volume(mesh) / steiner).toBeCloseTo(1, 3);
  });

  test('a mirrored placement keeps the faces outwards', () => {
    const mesh = transformMesh(lathe(glass, 24), placement({ position: [1, 2, 3], scale: [-2, 1, 1], rotationY: 0.7 }));
    expectClosed(mesh);
    expectValidFrames(mesh);
    expectTangentsFollowUv(mesh);
    expect(volume(transformMesh(mesh, placement({ position: [-1, -2, -3] })))).toBeGreaterThan(0);
  });

  test('a model added twice keeps one copy of its images', () => {
    const image = (width: number) => ({ width, height: 1, data: new Uint8Array(width * 4) });
    const environment = { kind: 'constant', radiance: [0, 0, 0] } as const;
    const camera = { position: [0, 0, 1], target: [0, 0, 0], fovY: 1, lensRadius: 0, focusDistance: 1, exposure: 0 } as const;
    const model = createScene();
    model.add(plane(1, 1), model.material({
      baseColorTexture: model.colorImage(image(1)), normalTexture: model.dataImage(image(2)),
    }));
    const built = model.build({ ...environment, radiance: [0, 0, 0] }, { ...camera, position: [0, 0, 1], target: [0, 0, 0] });
    const scene = createScene();
    scene.colorImage(image(3));
    scene.addScene(built);
    scene.addScene(built);
    const data = scene.build(built.environment, built.camera);
    expect([data.colorImages.length, data.dataImages.length]).toEqual([2, 1]);
    expect(data.materials.map((m) => [m.baseColorTexture, m.normalTexture, m.emissiveTexture])).toEqual([[1, 0, -1], [1, 0, -1]]);
  });

  test('createScene merges meshes and remaps indices', () => {
    const scene = createScene();
    const red = scene.material({ baseColor: [0.5, 0, 0] });
    const blue = scene.material({ baseColor: [0, 0, 0.5] });
    scene.add(plane(1, 1), red);
    scene.add(plane(1, 1), blue, placement({ position: [0, 1, 0] }));
    const data = scene.build(
      { kind: 'constant', radiance: [0, 0, 0] },
      { position: [0, 0, 1], target: [0, 0, 0], fovY: 1, lensRadius: 0, focusDistance: 1, exposure: 0 },
    );
    expect([...data.triangleMaterials]).toEqual([0, 0, 1, 1]);
    expect([...data.indices.subarray(6)].every((i) => i >= 4 && i < 8)).toBe(true);
    expect(data.positions[4 * 3 + 1]).toBe(1);
    expect(data.materials[1]!.baseColor).toEqual([0, 0, 0.5]);
    expect(data.materials[1]!.roughness).toBe(0.5);
  });
});

test('transformPositions moves points without building a whole mesh', () => {
  // A quarter turn about +Y, twice the size, then moved: +X goes to -Z.
  const moved = transformPositions(new Float32Array([1, 0, 0, 0, 1, 0]), placement({ position: [1, 2, 3], scale: 2, rotationY: Math.PI / 2 }));
  [1, 2, 1, 1, 4, 3].forEach((value, i) => expect(moved[i]).toBeCloseTo(value, 6));
});
