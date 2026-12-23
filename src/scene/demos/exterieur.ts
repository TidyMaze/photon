import type { SceneData, Vec3 } from '../../types';
import { computeNormals, computeTangents, createScene, type Mesh } from '../mesh';
import { loadModel, rest, texturedMaterial } from './assets';

const SIZE = 60;
const CELLS = 640;

/** Flat around the origin, rolling further out. */
function height(x: number, z: number): number {
  const hills = Math.sin(x * 0.21 + 1.3) * Math.cos(z * 0.17) * 1.4 + Math.sin(x * 0.53 + z * 0.41) * 0.35;
  const pebbles = Math.sin(x * 2.3 + Math.sin(z * 1.7)) * Math.sin(z * 2.9 + Math.sin(x * 1.1)) * 0.03;
  const away = Math.min(1, Math.max(0, (Math.hypot(x, z) - 4) / 10));
  return hills * away * away + pebbles;
}

function terrain(): Mesh {
  const side = CELLS + 1;
  const positions = new Float32Array(side * side * 3);
  const uvs = new Float32Array(side * side * 2);
  for (let j = 0; j < side; j++) {
    for (let i = 0; i < side; i++) {
      const x = (i / CELLS - 0.5) * SIZE;
      const z = (j / CELLS - 0.5) * SIZE;
      positions.set([x, height(x, z), z], (j * side + i) * 3);
      uvs.set([x, z], (j * side + i) * 2);
    }
  }
  const indices = new Uint32Array(CELLS * CELLS * 6);
  for (let j = 0; j < CELLS; j++) {
    for (let i = 0; i < CELLS; i++) {
      const a = j * side + i;
      indices.set([a, a + side, a + side + 1, a, a + side + 1, a + 1], (j * CELLS + i) * 6);
    }
  }
  const normals = computeNormals(positions, indices);
  return { positions, normals, uvs, indices, tangents: computeTangents({ positions, normals, uvs, indices }) };
}

export async function exterieur(): Promise<SceneData> {
  const scene = createScene();
  // Everything is asked for first: the files arrive while the ground is computed.
  const loading = Promise.all([
    Promise.all(['boulder_01', 'tree_stump_01'].map(loadModel)),
    texturedMaterial(scene, 'rocky_terrain_02', { uvScale: [0.4, 0.4] }),
  ]);
  const soil = terrain();
  const [[boulder, stump], ground] = await loading;
  scene.add(soil, ground);

  // x, z, rotation, scale.
  const rocks: [number, number, number, number][] = [
    [-2.4, -1.5, 0.4, 1], [2.9, -3.2, 2.2, 1.6], [-7.8, -8.5, 4, 2.4], [7.5, -10, 1.1, 3], [1.4, 0.9, 5.2, 0.35],
  ];
  for (const [x, z, rotationY, scale] of rocks) {
    // Rocks sit a little in the soil.
    const at: Vec3 = [x, height(x, z) - 0.16 * scale, z];
    rest(scene, boulder!, { at, rotationY, scale });
  }
  rest(scene, stump!, { at: [-0.5, height(-0.5, -0.8) - 0.04, -0.8], rotationY: 0.8 });

  return scene.build(
    { kind: 'sky', sunElevation: (14 * Math.PI) / 180, sunAzimuth: (-112 * Math.PI) / 180, turbidity: 3, intensity: 1 },
    {
      position: [0.3, 1.35, 4.4],
      target: [-0.2, 0.55, -1],
      fovY: (42 * Math.PI) / 180,
      lensRadius: 0,
      focusDistance: 5.5,
      exposure: 1.2,
    },
  );
}
