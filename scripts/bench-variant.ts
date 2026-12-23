import type { PathTracer } from '../src/render/path-tracer';
import type { SceneGpu } from '../src/render/scene-gpu';
import type { Bvh } from '../src/types';

/** What one side of `bench-render.ts` changes in the current source. */
export interface Variant {
  /** Replacements in the WGSL source of the tracer. Each must match. */
  edits?: [string | RegExp, string][];
  build?: (positions: Float32Array, indices: Uint32Array) => Promise<Bvh>;
  create?: (device: GPUDevice, scene: SceneGpu, width: number, height: number) => Promise<Pick<PathTracer, 'encode' | 'radiance' | 'albedo' | 'normal'>>;
}
