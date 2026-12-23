import {
  DEFAULT_MATERIAL,
  type CameraDesc,
  type EnvironmentDesc,
  type ImageSource,
  type MaterialDesc,
  type SceneData,
  type Vec3,
} from '../types';

/** The vertex and index arrays of `SceneData`, for one object. */
export type Mesh = Pick<SceneData, 'positions' | 'normals' | 'tangents' | 'uvs' | 'indices'>;

/** Procedural uvs are in metres: a material tiles them with `uvScale` = tiles per metre. */
interface Vertex {
  p: Vec3;
  n: Vec3;
  t: Vec3;
  uv: [number, number];
}

const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const normalize = (a: Vec3): Vec3 => scale(a, 1 / (Math.hypot(...a) || 1));
const vec3At = (data: Float32Array, i: number, stride = 3): Vec3 => [
  data[i * stride]!,
  data[i * stride + 1]!,
  data[i * stride + 2]!,
];

/** A unit vector orthogonal to `n`, as close to `t` as possible. */
function orthogonalize(t: Vec3, n: Vec3): Vec3 {
  const projected = sub(t, scale(n, dot(n, t)));
  if (Math.hypot(...projected) > 1e-8) return normalize(projected);
  return normalize(cross(Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], n));
}

function toMesh(vertices: Vertex[], indices: number[]): Mesh {
  return {
    positions: new Float32Array(vertices.flatMap((v) => v.p)),
    normals: new Float32Array(vertices.flatMap((v) => v.n)),
    tangents: new Float32Array(vertices.flatMap((v) => [...v.t, 1])),
    uvs: new Float32Array(vertices.flatMap((v) => v.uv)),
    indices: new Uint32Array(indices),
  };
}

/** Quads between consecutive rows and columns. Collapsed triangles (poles, creases) are dropped. */
function grid(columns: number, rows: number, vertex: (i: number, j: number) => Vertex): Mesh {
  const vertices: Vertex[] = [];
  for (let j = 0; j < rows; j++) for (let i = 0; i < columns; i++) vertices.push(vertex(i, j));
  const same = (a: number, b: number) => Math.hypot(...sub(vertices[a]!.p, vertices[b]!.p)) < 1e-9;
  const indices: number[] = [];
  const triangle = (a: number, b: number, c: number) => {
    if (!same(a, b) && !same(b, c) && !same(c, a)) indices.push(a, b, c);
  };
  for (let j = 0; j + 1 < rows; j++) {
    for (let i = 0; i + 1 < columns; i++) {
      const at = j * columns + i;
      triangle(at, at + 1, at + columns + 1);
      triangle(at, at + columns + 1, at + columns);
    }
  }
  return toMesh(vertices, indices);
}

function concat(meshes: Mesh[]): Mesh {
  const join = (key: 'positions' | 'normals' | 'tangents' | 'uvs') => {
    const out = new Float32Array(meshes.reduce((sum, mesh) => sum + mesh[key].length, 0));
    let at = 0;
    for (const mesh of meshes) {
      out.set(mesh[key], at);
      at += mesh[key].length;
    }
    return out;
  };
  const indices = new Uint32Array(meshes.reduce((sum, mesh) => sum + mesh.indices.length, 0));
  let at = 0;
  let firstVertex = 0;
  for (const mesh of meshes) {
    for (const index of mesh.indices) indices[at++] = index + firstVertex;
    firstVertex += mesh.positions.length / 3;
  }
  return {
    positions: join('positions'),
    normals: join('normals'),
    tangents: join('tangents'),
    uvs: join('uvs'),
    indices,
  };
}

/** A flat parallelogram or convex quad, front face counter-clockwise. */
export function quad(a: Vec3, b: Vec3, c: Vec3, d: Vec3): Mesh {
  const n = normalize(cross(sub(b, a), sub(c, a)));
  const t = orthogonalize(sub(b, a), n);
  const bitangent = cross(n, t);
  const vertices = [a, b, c, d].map(
    (p): Vertex => ({ p, n, t, uv: [dot(sub(p, a), t), -dot(sub(p, a), bitangent)] }),
  );
  return toMesh(vertices, [0, 1, 2, 0, 2, 3]);
}

/** Horizontal, centred on the origin, facing +Y. */
export function plane(width: number, depth: number): Mesh {
  const [x, z] = [width / 2, depth / 2];
  return quad([-x, 0, z], [x, 0, z], [x, 0, -z], [-x, 0, -z]);
}

export function roundedBox(width: number, height: number, depth: number, radius: number, segments = 4): Mesh {
  const half: Vec3 = [width / 2, height / 2, depth / 2];
  const inner = half.map((h) => h - radius) as Vec3;
  const bevel = Array.from({ length: segments + 1 }, (_, k) => radius * Math.tan((k / segments) * (Math.PI / 4)));
  const coordinates = (axis: Vec3) => {
    const flat = Math.abs(dot(axis, inner));
    return [...bevel.map((x) => -flat - x).reverse(), ...bevel.map((x) => flat + x)];
  };
  // Outward normal, then the u and v directions of each face.
  const faces: [Vec3, Vec3, Vec3][] = [
    [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
    [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
    [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    [[0, 0, -1], [-1, 0, 0], [0, 1, 0]],
  ];
  return concat(
    faces.map(([normal, u, v]) => {
      const us = coordinates(u);
      const vs = coordinates(v);
      return grid(us.length, vs.length, (i, j) => {
        const onBox = add(add(scale(normal, Math.abs(dot(normal, half))), scale(u, us[i]!)), scale(v, vs[j]!));
        const core = onBox.map((x, k) => Math.max(-inner[k]!, Math.min(inner[k]!, x))) as Vec3;
        const n = normalize(sub(onBox, core));
        return { p: add(core, scale(n, radius)), n, t: orthogonalize(u, n), uv: [us[i]!, -vs[j]!] };
      });
    }),
  );
}

/** Radius and height of a point of a profile. */
export type ProfilePoint = [number, number];

/** Rounds every corner of a profile, cutting at most `radius` into each side. */
export function fillet(profile: ProfilePoint[], radius: number, steps = 4): ProfilePoint[] {
  return profile.flatMap((corner, i) => {
    const before = profile[i - 1];
    const after = profile[i + 1];
    if (!before || !after) return [corner];
    const towards = (other: ProfilePoint): ProfilePoint => {
      const length = Math.hypot(other[0] - corner[0], other[1] - corner[1]);
      const cut = Math.min(radius, length * 0.45) / length;
      return [corner[0] + (other[0] - corner[0]) * cut, corner[1] + (other[1] - corner[1]) * cut];
    };
    const from = towards(before);
    const to = towards(after);
    return Array.from({ length: steps + 1 }, (_, k): ProfilePoint => {
      const s = k / steps;
      const blend = (axis: 0 | 1) =>
        (1 - s) * (1 - s) * from[axis] + 2 * (1 - s) * s * corner[axis] + s * s * to[axis];
      return [blend(0), blend(1)];
    });
  });
}

const CREASE_COSINE = Math.cos((50 * Math.PI) / 180);

/**
 * Surface of revolution around +Y. The profile is traversed with the outside on its right:
 * from the bottom of the axis outwards, up, and back to the axis for a closed solid.
 */
export function lathe(profile: ProfilePoint[], segments: number): Mesh {
  const lengths = profile.slice(1).map((p, i) => Math.hypot(p[0] - profile[i]![0], p[1] - profile[i]![1]));
  const normals = lengths.map((length, i): ProfilePoint => {
    const [from, to] = [profile[i]!, profile[i + 1]!];
    return [(to[1] - from[1]) / length, (from[0] - to[0]) / length];
  });

  const rows: { point: ProfilePoint; normal: ProfilePoint; s: number }[] = [];
  let s = 0;
  profile.forEach((point, i) => {
    const before = normals[i - 1];
    const after = normals[i];
    const push = (normal: ProfilePoint) => rows.push({ point, normal, s });
    if (before && after) {
      if (before[0] * after[0] + before[1] * after[1] < CREASE_COSINE) {
        push(before);
        push(after);
      } else {
        // Weighted by length, so a long flat side keeps its normal next to a small fillet.
        const r = before[0] * lengths[i - 1]! + after[0] * lengths[i]!;
        const y = before[1] * lengths[i - 1]! + after[1] * lengths[i]!;
        const length = Math.hypot(r, y);
        push([r / length, y / length]);
      }
    } else {
      const end = (before ?? after)!;
      push(point[0] === 0 && Math.abs(end[1]) > 0.1 ? [0, Math.sign(end[1])] : end);
    }
    s += lengths[i] ?? 0;
  });

  const widest = Math.max(...profile.map((p) => p[0]));
  return grid(segments + 1, rows.length, (i, j) => {
    const { point, normal, s } = rows[j]!;
    const angle = ((i % segments) / segments) * 2 * Math.PI;
    const [sin, cos] = [Math.sin(angle), Math.cos(angle)];
    return {
      p: [point[0] * sin, point[1], point[0] * cos],
      n: [normal[0] * sin, normal[1], normal[0] * cos],
      t: [cos, 0, -sin],
      uv: [(i / segments) * 2 * Math.PI * widest, -s],
    };
  });
}

export function uvSphere(radius: number, segments = 64, rings = segments / 2): Mesh {
  const profile = Array.from({ length: rings + 1 }, (_, k): ProfilePoint => {
    const latitude = (k / rings - 0.5) * Math.PI;
    const onAxis = k === 0 || k === rings;
    return [onAxis ? 0 : radius * Math.cos(latitude), radius * Math.sin(latitude)];
  });
  return lathe(profile, segments);
}

/** Column-major 4x4: scale, then rotation around +Y, then translation. */
export function placement({
  position = [0, 0, 0],
  rotationY = 0,
  scale: size = 1,
}: { position?: Vec3; rotationY?: number; scale?: number | Vec3 }): number[] {
  const [sx, sy, sz] = typeof size === 'number' ? [size, size, size] : size;
  const [sin, cos] = [Math.sin(rotationY), Math.cos(rotationY)];
  return [cos * sx, 0, -sin * sx, 0, 0, sy, 0, 0, sin * sz, 0, cos * sz, 0, ...position, 1];
}

/** The positions of `transformMesh` alone, for callers that only need to know where the points land. */
export function transformPositions(positions: Float32Array, m: ArrayLike<number>): Float32Array {
  const out = new Float32Array(positions.length);
  // No temporary vectors: this runs for every vertex of every placed model.
  for (let i = 0; i < positions.length; i += 3) {
    const [a, b, c] = [positions[i]!, positions[i + 1]!, positions[i + 2]!];
    out[i] = m[0]! * a + m[4]! * b + m[8]! * c + m[12]!;
    out[i + 1] = m[1]! * a + m[5]! * b + m[9]! * c + m[13]!;
    out[i + 2] = m[2]! * a + m[6]! * b + m[10]! * c + m[14]!;
  }
  return out;
}

/** Applies an affine column-major 4x4. A mirroring matrix flips the winding and the handedness. */
export function transformMesh(mesh: Mesh, m: ArrayLike<number>): Mesh {
  const x: Vec3 = [m[0]!, m[1]!, m[2]!];
  const y: Vec3 = [m[4]!, m[5]!, m[6]!];
  const z: Vec3 = [m[8]!, m[9]!, m[10]!];
  const linear = (v: Vec3) => add(add(scale(x, v[0]), scale(y, v[1])), scale(z, v[2]));
  const side = Math.sign(dot(x, cross(y, z)));
  // Cofactors: the inverse transpose up to the determinant.
  const [cx, cy, cz] = [cross(y, z), cross(z, x), cross(x, y)];

  const out: Mesh = {
    positions: transformPositions(mesh.positions, m),
    normals: new Float32Array(mesh.normals.length),
    tangents: new Float32Array(mesh.tangents.length),
    uvs: mesh.uvs.slice(),
    indices: mesh.indices.slice(),
  };
  for (let i = 0; i < mesh.positions.length / 3; i++) {
    const [a, b, c] = vec3At(mesh.normals, i);
    const n = normalize(scale(add(add(scale(cx, a), scale(cy, b)), scale(cz, c)), side));
    out.normals.set(n, i * 3);
    const t = orthogonalize(linear(vec3At(mesh.tangents, i, 4)), n);
    out.tangents.set([...t, mesh.tangents[i * 4 + 3]! * side], i * 4);
  }
  if (side < 0) {
    for (let i = 0; i < out.indices.length; i += 3) {
      out.indices[i + 1] = mesh.indices[i + 2]!;
      out.indices[i + 2] = mesh.indices[i + 1]!;
    }
  }
  return out;
}

/** Area-weighted vertex normals: smooth where triangles share vertices, flat where they do not. */
export function computeNormals(positions: Float32Array, indices: Uint32Array): Float32Array {
  const sums = new Float64Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const corners = [indices[i]!, indices[i + 1]!, indices[i + 2]!];
    const [a, b, c] = corners.map((v) => vec3At(positions, v)) as [Vec3, Vec3, Vec3];
    const weighted = cross(sub(b, a), sub(c, a));
    for (const v of corners) for (let k = 0; k < 3; k++) sums[v * 3 + k]! += weighted[k]!;
  }
  const normals = new Float32Array(positions.length);
  for (let i = 0; i < positions.length; i += 3) {
    const sum: Vec3 = [sums[i]!, sums[i + 1]!, sums[i + 2]!];
    normals.set(Math.hypot(...sum) > 0 ? normalize(sum) : [0, 1, 0], i);
  }
  return normals;
}

/** Tangents along +u, with `cross(n, t) * w` along -v. */
export function computeTangents({ positions, normals, uvs, indices }: Omit<Mesh, 'tangents'>): Float32Array {
  const count = positions.length / 3;
  const along = { u: new Float64Array(count * 3), v: new Float64Array(count * 3) };
  for (let i = 0; i < indices.length; i += 3) {
    const corners = [indices[i]!, indices[i + 1]!, indices[i + 2]!];
    const [a, b, c] = corners as [number, number, number];
    const e1 = sub(vec3At(positions, b), vec3At(positions, a));
    const e2 = sub(vec3At(positions, c), vec3At(positions, a));
    const du1 = uvs[b * 2]! - uvs[a * 2]!;
    const dv1 = uvs[b * 2 + 1]! - uvs[a * 2 + 1]!;
    const du2 = uvs[c * 2]! - uvs[a * 2]!;
    const dv2 = uvs[c * 2 + 1]! - uvs[a * 2 + 1]!;
    const det = du1 * dv2 - du2 * dv1;
    if (det === 0) continue;
    const dPdu = scale(sub(scale(e1, dv2), scale(e2, dv1)), 1 / det);
    const dPdv = scale(sub(scale(e2, du1), scale(e1, du2)), 1 / det);
    for (const corner of corners) {
      for (let k = 0; k < 3; k++) {
        along.u[corner * 3 + k]! += dPdu[k]!;
        along.v[corner * 3 + k]! += dPdv[k]!;
      }
    }
  }
  const tangents = new Float32Array(count * 4);
  for (let i = 0; i < count; i++) {
    const n = vec3At(normals, i);
    const t = orthogonalize([along.u[i * 3]!, along.u[i * 3 + 1]!, along.u[i * 3 + 2]!], n);
    const dPdv: Vec3 = [along.v[i * 3]!, along.v[i * 3 + 1]!, along.v[i * 3 + 2]!];
    tangents.set([...t, dot(cross(n, t), dPdv) > 0 ? -1 : 1], i * 4);
  }
  return tangents;
}

/** Merges placed meshes and their materials into one `SceneData`. */
export function createScene() {
  const meshes: Mesh[] = [];
  const triangleMaterials: number[][] = [];
  const materials: MaterialDesc[] = [];
  const colorImages: ImageSource[] = [];
  const dataImages: ImageSource[] = [];

  const push = (mesh: Mesh, perTriangle: number[]) => {
    meshes.push(mesh);
    triangleMaterials.push(perTriangle);
  };

  const indexOf = (images: ImageSource[], image: ImageSource): number => {
    const known = images.indexOf(image);
    return known < 0 ? images.push(image) - 1 : known;
  };
  const colorImage = (image: ImageSource) => indexOf(colorImages, image);
  const dataImage = (image: ImageSource) => indexOf(dataImages, image);

  return {
    material(desc: Partial<MaterialDesc>): number {
      return materials.push({ ...DEFAULT_MATERIAL, ...desc }) - 1;
    },
    colorImage,
    dataImage,
    add(mesh: Mesh, material: number, matrix?: ArrayLike<number>): void {
      push(matrix ? transformMesh(mesh, matrix) : mesh, new Array(mesh.indices.length / 3).fill(material));
    },
    /** Another scene's geometry, materials and images, for example a loaded model. */
    addScene(other: SceneData, matrix: ArrayLike<number> = placement({})): void {
      const firstMaterial = materials.length;
      const color = other.colorImages.map(colorImage);
      const data = other.dataImages.map(dataImage);
      for (const material of other.materials) {
        materials.push({
          ...material,
          baseColorTexture: color[material.baseColorTexture] ?? -1,
          emissiveTexture: color[material.emissiveTexture] ?? -1,
          metallicRoughnessTexture: data[material.metallicRoughnessTexture] ?? -1,
          normalTexture: data[material.normalTexture] ?? -1,
        });
      }
      push(
        transformMesh(other, matrix),
        Array.from(other.triangleMaterials, (m) => m + firstMaterial),
      );
    },
    build(environment: EnvironmentDesc, camera: CameraDesc): SceneData {
      return {
        ...concat(meshes),
        triangleMaterials: new Uint32Array(triangleMaterials.flat()),
        materials,
        colorImages,
        dataImages,
        environment,
        camera,
      };
    },
  };
}
