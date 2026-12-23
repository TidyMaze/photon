import type { MaterialDesc, SceneData } from '../../types';
import { createScene, placement, plane, uvSphere } from '../mesh';
import { texturedMaterial } from './assets';

const RADIUS = 0.09;
const SPACING = 0.205;
// Just above the floor, so the two surfaces never share a point.
const LIFT = 0.0001;

// From left to right.
const SPHERES: Partial<MaterialDesc>[] = [
  // Gold.
  { baseColor: [0.9, 0.66, 0.29], metallic: 1, roughness: 0.08 },
  // Copper.
  { baseColor: [0.9, 0.6, 0.46], metallic: 1, roughness: 0.18 },
  // Rough aluminium.
  { baseColor: [0.82, 0.83, 0.85], metallic: 1, roughness: 0.45 },
  // Glass.
  { baseColor: [0.9, 0.9, 0.9], transmission: 1, roughness: 0 },
  // Frosted glass.
  { baseColor: [0.9, 0.9, 0.9], transmission: 1, roughness: 0.3 },
  // Bottle green glass.
  { baseColor: [0.9, 0.9, 0.9], transmission: 1, roughness: 0, attenuationColor: [0.15, 0.65, 0.35], attenuationDistance: 0.08 },
  // Car paint.
  { baseColor: [0.45, 0.015, 0.02], metallic: 0.5, roughness: 0.35, clearcoat: 1, clearcoatRoughness: 0.02 },
  // Velvet.
  { baseColor: [0.06, 0.012, 0.09], roughness: 1, sheenColor: [0.45, 0.25, 0.65], sheenRoughness: 0.4 },
  // Porcelain.
  { baseColor: [0.8, 0.78, 0.74], roughness: 0.07 },
];

export async function materiaux(): Promise<SceneData> {
  const scene = createScene();
  const marble = await texturedMaterial(scene, 'marble_01', { uvScale: [0.8, 0.8] });
  scene.add(plane(8, 6), marble);

  const sphere = uvSphere(RADIUS, 96, 48);
  SPHERES.forEach((desc, i) => {
    const x = (i - (SPHERES.length - 1) / 2) * SPACING;
    scene.add(sphere, scene.material(desc), placement({ position: [x, RADIUS + LIFT, 0] }));
  });

  return scene.build(
    { kind: 'hdr', url: `${import.meta.env.BASE_URL}assets/hdri/studio_small_08.hdr`, rotation: 3.04, intensity: 1 },
    {
      position: [0, 0.68, 2.6],
      target: [0, 0.06, 0],
      fovY: (22 * Math.PI) / 180,
      lensRadius: 0.006,
      focusDistance: Math.hypot(0.68 - RADIUS, 2.6),
      exposure: 0,
    },
  );
}
