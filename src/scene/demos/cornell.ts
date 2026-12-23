import type { SceneData, Vec3 } from '../../types';
import { createScene, quad } from '../mesh';

// The published Cornell data, in millimetres.
const FLOOR = [[552.8, 0, 0], [0, 0, 0], [0, 0, 559.2], [549.6, 0, 559.2]];
const CEILING = [[556, 548.8, 0], [556, 548.8, 559.2], [0, 548.8, 559.2], [0, 548.8, 0]];
const BACK = [[549.6, 0, 559.2], [0, 0, 559.2], [0, 548.8, 559.2], [556, 548.8, 559.2]];
const GREEN_WALL = [[0, 0, 559.2], [0, 0, 0], [0, 548.8, 0], [0, 548.8, 559.2]];
const RED_WALL = [[552.8, 0, 0], [549.6, 0, 559.2], [556, 548.8, 559.2], [556, 548.8, 0]];
// Lowered by 0.1 mm so it does not share its plane with the ceiling.
const LIGHT = [[343, 548.7, 227], [343, 548.7, 332], [213, 548.7, 332], [213, 548.7, 227]];
const SHORT_BLOCK = [
  [[130, 165, 65], [82, 165, 225], [240, 165, 272], [290, 165, 114]],
  [[290, 0, 114], [290, 165, 114], [240, 165, 272], [240, 0, 272]],
  [[130, 0, 65], [130, 165, 65], [290, 165, 114], [290, 0, 114]],
  [[82, 0, 225], [82, 165, 225], [130, 165, 65], [130, 0, 65]],
  [[240, 0, 272], [240, 165, 272], [82, 165, 225], [82, 0, 225]],
];
const TALL_BLOCK = [
  [[423, 330, 247], [265, 330, 296], [314, 330, 456], [472, 330, 406]],
  [[423, 0, 247], [423, 330, 247], [472, 330, 406], [472, 0, 406]],
  [[472, 0, 406], [472, 330, 406], [314, 330, 456], [314, 0, 456]],
  [[314, 0, 456], [314, 330, 456], [265, 330, 296], [265, 0, 296]],
  [[265, 0, 296], [265, 330, 296], [423, 330, 247], [423, 0, 247]],
];

export function cornell(): SceneData {
  const scene = createScene();
  const white = scene.material({ baseColor: [0.725, 0.71, 0.68], roughness: 1, ior: 1 });
  const red = scene.material({ baseColor: [0.63, 0.065, 0.05], roughness: 1, ior: 1 });
  const green = scene.material({ baseColor: [0.14, 0.45, 0.091], roughness: 1, ior: 1 });
  const light = scene.material({ baseColor: [0, 0, 0], emissive: [17, 12, 4], roughness: 1, ior: 1 });

  const wall = (corners: number[][], material: number) => {
    const [a, b, c, d] = corners.map((p) => p.map((x) => x / 1000) as Vec3) as [Vec3, Vec3, Vec3, Vec3];
    scene.add(quad(a, b, c, d), material);
  };
  for (const face of [FLOOR, CEILING, BACK, ...SHORT_BLOCK, ...TALL_BLOCK]) wall(face, white);
  wall(GREEN_WALL, green);
  wall(RED_WALL, red);
  wall(LIGHT, light);

  return scene.build(
    { kind: 'constant', radiance: [0, 0, 0] },
    {
      position: [0.278, 0.273, -0.8],
      target: [0.278, 0.273, 0],
      fovY: 2 * Math.atan(12.5 / 35),
      lensRadius: 0,
      focusDistance: 1.08,
      exposure: 1,
    },
  );
}
