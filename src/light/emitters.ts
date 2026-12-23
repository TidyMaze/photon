import type { SceneData, Vec3 } from '../types';
import { buildAliasTable } from './alias';

const HEADER_WORDS = 4;
// v0, tri, e1, probability, e2, alias, emissive, pad: `LightTriangle` in lights.wgsl.
const TRIANGLE_WORDS = 16;

type LightScene = Pick<SceneData, 'positions' | 'indices' | 'triangleMaterials' | 'materials'>;

interface Emitter {
  tri: number;
  v0: Vec3;
  e1: Vec3;
  e2: Vec3;
  emissive: Vec3;
  power: number;
}

/** The content of binding 5. */
export function buildLights(scene: LightScene): ArrayBuffer {
  const emitters = findEmitters(scene);
  const { table, total } = buildAliasTable(Float32Array.from(emitters, (emitter) => emitter.power));
  // A runtime-sized array needs room for one element to be bindable.
  const buffer = new ArrayBuffer((HEADER_WORDS + Math.max(emitters.length, 1) * TRIANGLE_WORDS) * 4);
  const floats = new Float32Array(buffer);
  const uints = new Uint32Array(buffer);
  uints[0] = emitters.length;
  floats[1] = total;
  emitters.forEach(({ tri, v0, e1, e2, emissive }, i) => {
    const at = HEADER_WORDS + i * TRIANGLE_WORDS;
    floats.set(v0, at);
    uints[at + 3] = tri;
    floats.set(e1, at + 4);
    uints[at + 7] = table[2 * i]!;
    floats.set(e2, at + 8);
    uints[at + 11] = table[2 * i + 1]!;
    floats.set(emissive, at + 12);
  });
  return buffer;
}

function findEmitters({ positions, indices, triangleMaterials, materials }: LightScene): Emitter[] {
  const emitters: Emitter[] = [];
  const corner = (i: number): Vec3 => {
    const at = indices[i]! * 3;
    return [positions[at]!, positions[at + 1]!, positions[at + 2]!];
  };
  triangleMaterials.forEach((materialIndex, tri) => {
    const { emissive, emissiveTexture } = materials[materialIndex]!;
    const brightness = luminance(emissive);
    if (brightness <= 0 || emissiveTexture >= 0) return;
    const v0 = corner(3 * tri);
    const e1 = subtract(corner(3 * tri + 1), v0);
    const e2 = subtract(corner(3 * tri + 2), v0);
    const area = 0.5 * Math.hypot(...cross(e1, e2));
    if (area > 0) emitters.push({ tri, v0, e1, e2, emissive, power: brightness * area });
  });
  return emitters;
}

export function luminance([r, g, b]: Vec3): number {
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

const subtract = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
