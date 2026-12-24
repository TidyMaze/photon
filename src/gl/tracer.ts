import { createProgram, createTarget, draw, type GlContext, type Program, type Target } from './context';
import type { GlScene } from './scene';
import { glsl } from './compose';

export interface GlFrame {
  /** `cameraUniform` words. */
  camera: Float32Array;
  /** Samples per pixel already traced: this one is the next of the sequence. */
  sample: number;
  /** Samples per pixel of this draw, 1 by default. */
  samples?: number;
  maxBounces?: number;
  /** Highest luminance an indirect contribution may have, 0 to keep them all. */
  clamp?: number;
}

/** The scene plays no part: one program serves every tracer of a context. */
export function compileTracer(context: GlContext): Promise<Program> {
  return createProgram(context, glsl('pathtrace'));
}

/** Writes radiance, albedo, normal and depth as `PathTracer` does, and in the alpha of radiance the mean squared luminance. */
export class GlTracer {
  readonly output: Target;

  constructor(
    private readonly context: GlContext,
    private readonly program: Program,
    width: number,
    height: number,
  ) {
    const { gl } = context;
    this.output = createTarget(context, width, height, [gl.RGBA16F, gl.RGBA16F, gl.RGBA16F, context.distanceFormat]);
  }

  /** `rows` traces a band of the image only, so that one draw stays short. */
  render(scene: GlScene, frame: GlFrame, rows?: { first: number; count: number }): void {
    const values = {
      ...scene.values,
      camera: frame.camera,
      frame_size: [this.output.width, this.output.height],
      frame_sample: frame.sample,
      frame_samples: frame.samples ?? 1,
      frame_maxBounces: frame.maxBounces ?? 12,
      frame_clamp: frame.clamp ?? 0,
    };
    draw(this.context, this.program, this.output, scene.inputs, values, rows);
  }

  destroy(): void {
    this.output.destroy();
  }
}
