import { createScene, plane, quad, uvSphere, type Mesh } from '../src/scene/mesh';
import type { CameraDesc, EnvironmentDesc, MaterialDesc, SceneData, Vec3 } from '../src/types';

export const WHITE_SKY: EnvironmentDesc = { kind: 'constant', radiance: [1, 1, 1] };
export const NO_SKY: EnvironmentDesc = { kind: 'constant', radiance: [0, 0, 0] };

export const camera = (position: Vec3, target: Vec3, degrees: number, extra: Partial<CameraDesc> = {}): CameraDesc => ({
  position,
  target,
  fovY: (degrees * Math.PI) / 180,
  lensRadius: 0,
  focusDistance: 1,
  exposure: 0,
  ...extra,
});

/** Lambertian: with an index of 1 there is no specular reflection. */
export const matte = (albedo: Vec3): Partial<MaterialDesc> => ({ baseColor: albedo, roughness: 1, ior: 1 });
export const glass = (ior: number, extra: Partial<MaterialDesc> = {}): Partial<MaterialDesc> => ({
  baseColor: [1, 1, 1],
  roughness: 0,
  transmission: 1,
  ior,
  ...extra,
});
export const lamp = (emissive: Vec3): Partial<MaterialDesc> => ({ baseColor: [0, 0, 0], emissive, roughness: 1, ior: 1 });

/** A square facing +z, centred on `centre`. */
export const facingZ = ([x, y, z]: Vec3, side: number): Mesh => {
  const h = side / 2;
  return quad([x - h, y - h, z], [x + h, y - h, z], [x + h, y + h, z], [x - h, y + h, z]);
};

/** The same surface seen from the other side. */
export function insideOut(mesh: Mesh): Mesh {
  const indices = mesh.indices.slice();
  for (let i = 0; i < indices.length; i += 3) indices.set([indices[i + 2]!, indices[i + 1]!], i + 1);
  return { ...mesh, indices, normals: mesh.normals.map((n) => -n) };
}

export function build(
  view: CameraDesc,
  environment: EnvironmentDesc,
  objects: [Mesh, Partial<MaterialDesc>][],
): SceneData {
  const scene = createScene();
  // Objects given the same description share a material: the two faces of a glass shell are one solid.
  const materials = new Map<Partial<MaterialDesc>, number>();
  for (const [mesh, material] of objects) {
    if (!materials.has(material)) materials.set(material, scene.material(material));
    scene.add(mesh, materials.get(material)!);
  }
  return scene.build(environment, view);
}

export const sphereView = camera([0, 0, 4], [0, 0, 0], 40);
export const ball = uvSphere(1, 64);

/** A closed cube of side 2, faces turned inwards. */
export function room(): Mesh[] {
  const faces: Vec3[][] = [];
  for (let axis = 0; axis < 3; axis++) {
    for (const side of [-1, 1]) {
      faces.push(
        [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([u, v]) => {
          const p: Vec3 = [0, 0, 0];
          p[axis] = side;
          p[(axis + 1) % 3] = u!;
          p[(axis + 2) % 3] = v! * -side;
          return p;
        }),
      );
    }
  }
  return faces.map(([a, b, c, d]) => quad(a!, b!, c!, d!));
}

/** Floor of albedo 0.5 under a lamp of side 1 and radiance 5, one metre up. */
export function lampOverFloor(): SceneData {
  const above = quad([-0.5, 1, -0.5], [0.5, 1, -0.5], [0.5, 1, 0.5], [-0.5, 1, 0.5]);
  // A narrow view: seen this low, a pixel stretches along the floor.
  return build(camera([0, 0.5, 3], [0, 0, 0], 0.2), NO_SKY, [
    [plane(10, 10), matte([0.5, 0.5, 0.5])],
    [above, lamp([5, 5, 5])],
  ]);
}
