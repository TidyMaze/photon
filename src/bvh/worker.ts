import init from '../../crates/photon-bvh/pkg/photon_bvh.js';
import { runBuilder } from './wasm';

self.onmessage = async ({ data }: MessageEvent<{ positions: Float32Array; indices: Uint32Array }>) => {
  try {
    await init();
    const bvh = runBuilder(data.positions, data.indices);
    self.postMessage({ bvh }, { transfer: [bvh.nodes.buffer as ArrayBuffer, bvh.triangles.buffer as ArrayBuffer] });
  } catch (error) {
    self.postMessage({ error: String(error) });
  }
};
