import type { GlAccumulator } from './accumulator';
import { glsl } from './compose';
import { createProgram, createTarget, draw, type GlContext, type Program, type Target, type Texture } from './context';

const ITERATIONS = 5;
/** How many variances of the mean the still filter may move a pixel by (squared change over variance). */
const STILL_TRUST = 4;

/** The members of the GLSL struct `Camera` named `name`, from the 16 words of `cameraUniform`. */
function cameraValues(name: string, camera: Float32Array): Record<string, Float32Array> {
  return {
    [`${name}.position`]: camera.subarray(0, 3),
    [`${name}.lensRadius`]: camera.subarray(3, 4),
    [`${name}.right`]: camera.subarray(4, 7),
    [`${name}.focusDistance`]: camera.subarray(7, 8),
    [`${name}.up`]: camera.subarray(8, 11),
    [`${name}.pixelAngle`]: camera.subarray(11, 12),
    [`${name}.forward`]: camera.subarray(12, 15),
    [`${name}.pad`]: camera.subarray(15, 16),
  };
}

/** Everything sized with the image. */
interface Buffers {
  /** Irradiance, moments and geometry, one set per history. */
  reprojected: Target[];
  /** What the next frame accumulates on: the first a-trous iteration. */
  history: Target[];
  a: Target;
  b: Target;
  output: Target;
  all: Target[];
}

interface StillBuffers {
  prepared: Target;
  a: Target;
  b: Target;
  filtered: Target;
  output: Target;
  all: Target[];
}

/** SVGF for the moving preview, the same filter on the mean for the still picture. */
export class GlDenoiser {
  private buffers?: Buffers;
  private stillBuffers?: StillBuffers;
  private camera?: Float32Array;
  private current = 0;
  private hasHistory = false;

  private constructor(
    private readonly context: GlContext,
    private readonly reproject: Program,
    private readonly atrous: Program,
    private readonly prepare: Program,
    private readonly resolve: Program,
  ) {}

  static async create(context: GlContext): Promise<GlDenoiser> {
    const still = `#define STILL_TRUST float(${STILL_TRUST})\n`;
    const [reproject, atrous, prepare, resolve] = await Promise.all(
      [glsl('reproject'), glsl('atrous'), still + glsl('still'), `${still}#define STILL_RESOLVE\n${glsl('still')}`].map(
        (source) => createProgram(context, source),
      ),
    );
    return new GlDenoiser(context, reproject!, atrous!, prepare!, resolve!);
  }

  /** Reprojection and a-trous on one sample. The returned texture is overwritten by the next call. */
  moving(inputs: Target, camera: Float32Array, previousCamera: Float32Array, reset: boolean): Texture {
    const [radiance, albedo, normal, depth] = inputs.textures as [Texture, Texture, Texture, Texture];
    const buffers = this.sized(radiance.width, radiance.height);
    // Kept for still(), which the viewer calls once the camera has stopped here.
    this.camera = camera.slice();
    const previous = this.current;
    this.current ^= 1;
    const next = buffers.reprojected[this.current]!;
    draw(
      this.context,
      this.reproject,
      next,
      {
        reproject_radiance: radiance,
        reproject_albedo: albedo,
        reproject_normal: normal,
        reproject_depth: depth,
        reproject_history: buffers.history[previous]!.textures[0]!,
        reproject_previous_moments: buffers.reprojected[previous]!.textures[1]!,
        reproject_previous_geometry: buffers.reprojected[previous]!.textures[2]!,
      },
      {
        ...cameraValues('camera', camera),
        ...cameraValues('previous', previousCamera),
        historyValid: this.hasHistory && !reset ? 1 : 0,
      },
    );
    this.hasHistory = true;
    this.filter(next, albedo, radiance, [buffers.history[this.current]!, buffers.a, buffers.b, buffers.a, buffers.output]);
    return buffers.output.textures[0]!;
  }

  /** The mean, filtered as far as it is still noisy. The returned texture is overwritten by the next call. */
  still(accumulator: GlAccumulator): Texture {
    const { radiance, albedo, normal, distance, samples } = accumulator;
    const buffers = this.stillSized(radiance.width, radiance.height);
    const inputs = { still_radiance: radiance, still_albedo: albedo, still_depth: distance };
    const values = { still_samples: samples };
    draw(this.context, this.prepare, buffers.prepared, { ...inputs, still_normal: normal }, values);
    const { a, b, filtered, output, prepared } = buffers;
    this.filter(prepared, albedo, radiance, [a, b, a, b, filtered]);
    draw(
      this.context,
      this.resolve,
      output,
      { ...inputs, still_filtered: filtered.textures[0]!, still_prepared: prepared.textures[0]!, still_picture: accumulator.picture },
      values,
    );
    return output.textures[0]!;
  }

  destroy(): void {
    [...(this.buffers?.all ?? []), ...(this.stillBuffers?.all ?? [])].forEach((target) => target.destroy());
    [this.reproject, this.atrous, this.prepare, this.resolve].forEach(({ program }) => this.context.gl.deleteProgram(program));
  }

  /** `source` holds irradiance, moments and geometry; the iterations write `chain` in turn. */
  private filter(source: Target, albedo: Texture, radiance: Texture, chain: Target[]): void {
    const [color, moments, geometry] = source.textures as [Texture, Texture, Texture];
    const camera = this.camera;
    let input = color;
    for (let i = 0; i < ITERATIONS; i++) {
      draw(
        this.context,
        this.atrous,
        chain[i]!,
        { atrous_color: input, atrous_geometry: geometry, atrous_albedo: albedo, atrous_radiance: radiance, atrous_moments: moments },
        {
          ...cameraValues('camera', camera ?? new Float32Array(16).fill(1)),
          atrous_plane: camera ? 1 : 0,
          atrous_stride: 1 << i,
          atrous_last: i === ITERATIONS - 1 ? 1 : 0,
          atrous_diagonal: i % 2,
        },
      );
      input = chain[i]!.textures[0]!;
    }
  }

  private sized(width: number, height: number): Buffers {
    if (this.buffers?.output.width === width && this.buffers.output.height === height) return this.buffers;
    this.buffers?.all.forEach((target) => target.destroy());
    this.hasHistory = false;
    const { gl, meanFormat } = this.context;
    const all: Target[] = [];
    const make = (formats: GLenum[]) => {
      const target = createTarget(this.context, width, height, formats);
      all.push(target);
      return target;
    };
    const reprojected = () => make([gl.RGBA16F, meanFormat, gl.RG32UI]);
    const color = () => make([gl.RGBA16F]);
    this.buffers = { reprojected: [reprojected(), reprojected()], history: [color(), color()], a: color(), b: color(), output: color(), all };
    return this.buffers;
  }

  private stillSized(width: number, height: number): StillBuffers {
    if (this.stillBuffers?.output.width === width && this.stillBuffers.output.height === height) return this.stillBuffers;
    this.stillBuffers?.all.forEach((target) => target.destroy());
    const { gl, meanFormat } = this.context;
    const all: Target[] = [];
    const make = (formats: GLenum[]) => {
      const target = createTarget(this.context, width, height, formats);
      all.push(target);
      return target;
    };
    // The variance of a converged mean is below what a half float holds.
    const prepared = make([meanFormat, meanFormat, gl.RG32UI]);
    const color = () => make([gl.RGBA16F]);
    this.stillBuffers = { prepared, a: color(), b: color(), filtered: color(), output: color(), all };
    return this.stillBuffers;
  }
}
