import type { SceneData, Vec3 } from '../../types';
import { createScene, fillet, lathe, placement, roundedBox, transformMesh, type ProfilePoint } from '../mesh';
import { loadModel, rest, texturedMaterial } from './assets';

// Contact without coincident surfaces.
const LIFT = 0.0001;
// A quarter turn around +Z: the lemon is scanned standing on its tip.
const ON_ITS_SIDE = [0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];

// A heavy tumbler: the base, the outer wall, the lip, the inner wall.
const TUMBLER: ProfilePoint[] = [[0, 0], [0.038, 0], [0.043, 0.096], [0.0402, 0.096], [0.0362, 0.016], [0, 0.014]];
// The liquid reaches a fifth of a millimetre into the glass, so no sliver of air separates them.
const WHISKY: ProfilePoint[] = [[0, 0.0138], [0.0364, 0.0158], [0.0381, 0.05], [0, 0.05]];
const JIGGER: ProfilePoint[] = [[0, 0], [0.022, 0], [0.011, 0.036], [0.025, 0.076], [0.0232, 0.076], [0.0092, 0.04], [0, 0.04]];
const GLAZED_VASE: ProfilePoint[] = [
  [0, 0], [0.035, 0], [0.062, 0.035], [0.064, 0.085], [0.046, 0.125], [0.022, 0.15], [0.021, 0.18], [0.029, 0.195],
  [0.025, 0.196], [0.017, 0.18], [0.018, 0.15], [0.041, 0.122], [0.058, 0.085], [0.056, 0.037], [0.032, 0.006], [0, 0.006],
];

export async function natureMorte(): Promise<SceneData> {
  const scene = createScene();
  // The table is material 0: everything else rests on it.
  const wood = await texturedMaterial(scene, 'wood_table_001', { uvScale: [1, 1] });
  scene.add(roundedBox(1.5, 0.05, 0.8, 0.006), wood, placement({ position: [0, -0.025, 0] }));

  const [pot, vase, lemon, apple, bowl] = await Promise.all(
    ['brass_pot_01', 'ceramic_vase_01', 'lemon', 'food_apple_01', 'wooden_bowl_01'].map(loadModel),
  );

  const glass = scene.material({ baseColor: [0.9, 0.9, 0.9], transmission: 1, roughness: 0, ior: 1.52 });
  const whisky = scene.material({
    baseColor: [0.9, 0.9, 0.9],
    transmission: 1,
    roughness: 0,
    ior: 1.36,
    attenuationColor: [0.78, 0.4, 0.09],
    attenuationDistance: 0.04,
  });
  const steel = scene.material({ baseColor: [0.62, 0.6, 0.57], metallic: 1, roughness: 0.16 });
  const glaze = scene.material({ baseColor: [0.02, 0.09, 0.13], roughness: 0.06 });

  const glassAt: Vec3 = [0.01, LIFT, 0.07];
  scene.add(lathe(fillet(TUMBLER, 0.0012, 4), 128), glass, placement({ position: glassAt }));
  scene.add(lathe(fillet(WHISKY, 0.0008, 3), 128), whisky, placement({ position: glassAt }));
  scene.add(lathe(fillet(JIGGER, 0.0008, 3), 96), steel, placement({ position: [-0.095, LIFT, 0.1] }));
  scene.add(lathe(fillet(GLAZED_VASE, 0.006, 5), 128), glaze, placement({ position: [-0.02, LIFT, -0.15] }));

  rest(scene, pot!, { at: [-0.2, LIFT, -0.07], rotationY: 0.6, scale: 0.6 });
  rest(scene, vase!, { at: [0.12, LIFT, -0.22], scale: 0.48 });
  rest(scene, { ...lemon!, ...transformMesh(lemon!, ON_ITS_SIDE) }, { at: [0.11, LIFT, 0.085], rotationY: 0.4 });
  rest(scene, apple!, { at: [0.125, LIFT, -0.03], rotationY: 2.1 });
  rest(scene, bowl!, { at: [0.27, LIFT, -0.09], scale: 0.6 });

  const position: Vec3 = [0.02, 0.25, 0.68];
  const [x, , z] = glassAt;
  return scene.build(
    { kind: 'hdr', url: `${import.meta.env.BASE_URL}assets/hdri/lythwood_room.hdr`, rotation: -1.73, intensity: 1 },
    {
      position,
      target: [0, 0.055, 0],
      fovY: (32 * Math.PI) / 180,
      lensRadius: 0.007,
      // The front of the glass, half way up.
      focusDistance: Math.hypot(position[0] - x, position[1] - 0.05, position[2] - z) - 0.04,
      exposure: 0,
    },
  );
}
