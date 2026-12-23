import { initSync } from '../../crates/photon-bvh/pkg/photon_bvh.js';
import type { Bvh } from '../types';
import { runBuilder } from './wasm';

/** Builds in a Worker that lives for one mesh, so the WASM memory is given back afterwards. */
export function buildBvh(positions: Float32Array, indices: Uint32Array): Promise<Bvh> {
  const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
  const built = new Promise<Bvh>((resolve, reject) => {
    worker.onmessage = ({ data }: MessageEvent<{ bvh?: Bvh; error?: string }>) =>
      data.bvh ? resolve(data.bvh) : reject(new Error(data.error));
    worker.onerror = (event) => reject(new Error(`BVH worker failed: ${event.message}`));
    worker.postMessage({ positions, indices });
  });
  return built.finally(() => worker.terminate());
}

/** Same build on the calling thread, for Node, which hands over the WASM bytes itself. */
export function buildBvhDirect(wasm: BufferSource, positions: Float32Array, indices: Uint32Array): Bvh {
  initSync({ module: wasm });
  return runBuilder(positions, indices);
}
