import { glsl } from './compose';
import { createProgram, createTarget, draw, type GlContext, type Program, type Target, type Texture } from './context';

/**
 * Last sample when `meanFormat` is RGBA16F. The mean is rounded at random to stay unbiased, and that noise grows with
 * the count: past this many samples it costs more than the samples bring.
 */
export const HALF_FLOAT_MAX_SAMPLES = 1024;

/** Running mean of the path tracer's frames, two targets swapped. */
export class GlAccumulator {
  samples = 0;
  private current = 0;

  private constructor(
    private readonly context: GlContext,
    private readonly program: Program,
    private readonly targets: [Target, Target],
    private readonly share: Program,
    private readonly pictures: [Target, Target],
  ) {}

  static async create(context: GlContext, width: number, height: number): Promise<GlAccumulator> {
    const { gl, meanFormat, distanceFormat } = context;
    const half = meanFormat === gl.RGBA16F ? '#define ACCUMULATE_HALF\n' : '';
    const [program, share] = await Promise.all(
      [glsl('accumulate'), glsl('share')].map((source) => createProgram(context, half + source)),
    );
    const target = () => createTarget(context, width, height, [meanFormat, meanFormat, meanFormat, distanceFormat]);
    const picture = () => createTarget(context, width, height, [meanFormat]);
    return new GlAccumulator(context, program!, [target(), target()], share!, [picture(), picture()]);
  }

  /** rgb: mean radiance, a: mean squared luminance. */
  get radiance(): Texture {
    return this.targets[this.current]!.textures[0]!;
  }

  /**
   * The mean where each sample serves every pixel its filter reaches: less noise at no ray, but noise that neighbours
   * share, which the denoisers do not take out.
   */
  get picture(): Texture {
    return this.pictures[this.current]!.textures[0]!;
  }

  get albedo(): Texture {
    return this.targets[this.current]!.textures[1]!;
  }

  get normal(): Texture {
    return this.targets[this.current]!.textures[2]!;
  }

  get distance(): Texture {
    return this.targets[this.current]!.textures[3]!;
  }

  /**
   * Adds a frame of one sample: the radiance, albedo, normal and distance textures of the tracer. It is taken to be
   * sample number `samples` of the sequence, whose offset `picture` needs.
   */
  add(output: Target): void {
    const sample = this.samples++;
    const [radiance, albedo, normal, distance] = output.textures as [Texture, Texture, Texture, Texture];
    const next = 1 - this.current;
    draw(
      this.context,
      this.program,
      this.targets[next]!,
      {
        accumulate_radiance: radiance,
        accumulate_albedo: albedo,
        accumulate_normal: normal,
        accumulate_distance: distance,
        accumulate_mean_radiance: this.radiance,
        accumulate_mean_albedo: this.albedo,
        accumulate_mean_normal: this.normal,
        accumulate_mean_distance: this.distance,
      },
      { accumulate_weight: 1 / this.samples, accumulate_seed: this.samples },
    );
    draw(
      this.context,
      this.share,
      this.pictures[next]!,
      { share_radiance: radiance, share_mean: this.picture },
      {
        share_sample: sample,
        share_weight: 1 / this.samples,
        share_seed: this.samples,
      },
    );
    this.current = next;
  }

  /** The next frame replaces the mean. */
  reset(): void {
    this.samples = 0;
  }

  destroy(): void {
    [...this.targets, ...this.pictures].forEach((target) => target.destroy());
    this.context.gl.deleteProgram(this.program.program);
    this.context.gl.deleteProgram(this.share.program);
  }
}
