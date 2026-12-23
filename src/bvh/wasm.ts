import { build_bvh } from '../../crates/photon-bvh/pkg/photon_bvh.js';
import type { Bvh } from '../types';

/** Runs the WASM builder, once the module has been instantiated. */
export function runBuilder(positions: Float32Array, indices: Uint32Array): Bvh {
  const built = build_bvh(positions, indices);
  const bvh = { nodes: built.take_nodes(), triangles: built.take_triangles() };
  built.free();
  return bvh;
}
