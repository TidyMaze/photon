import { glsl } from './compose';
import { createProgram, createTarget, createTexture, draw, type GlContext, type Program, type Target, type Texture } from './context';

const LEVELS = 6;
const SMALLEST = 8;

export interface GlDisplaySettings {
  /** In stops. */
  exposure: number;
  /** Share of the blurred image in the result, 0 to skip it. */
  bloom: number;
}

/** Last step of the frame: bloom, exposure, AgX tone mapping, sRGB and dithering, to the canvas. */
export class GlDisplay {
  private downs: Target[] = [];
  private ups: Target[] = [];
  private size = '';
  private readonly black: Texture;

  private constructor(
    private readonly context: GlContext,
    private readonly display: Program,
    private readonly bloom: Program,
  ) {
    this.black = createTexture(context, context.gl.RGBA16F, 1, 1);
  }

  static async create(context: GlContext): Promise<GlDisplay> {
    const [display, bloom] = await Promise.all([createProgram(context, glsl('display')), createProgram(context, glsl('bloom'))]);
    return new GlDisplay(context, display, bloom);
  }

  /** The canvas may be larger than `source`: it is then upscaled. */
  draw(source: Texture, { exposure, bloom }: GlDisplaySettings): void {
    const { gl } = this.context;
    const glow = bloom > 0 ? this.blur(source) : this.black;
    draw(this.context, this.display, null, { display_source: source, display_glow: glow }, {
      display_settings: [2 ** exposure, bloom],
      display_target: [gl.drawingBufferWidth, gl.drawingBufferHeight],
    });
  }

  destroy(): void {
    this.release();
    this.context.gl.deleteTexture(this.black.texture);
    [this.display, this.bloom].forEach(({ program }) => this.context.gl.deleteProgram(program));
  }

  private blur(source: Texture): Texture {
    this.allocate(source.width, source.height);
    const run = (up: number, from: Texture, wide: Texture, target: Target) =>
      draw(this.context, this.bloom, target, { bloom_source: from, bloom_wide: wide }, { bloom_up: up });
    this.downs.forEach((target, i) => {
      const from = i === 0 ? source : this.downs[i - 1]!.textures[0]!;
      run(0, from, from, target);
    });
    let wide = this.downs.at(-1)!.textures[0]!;
    for (let i = this.ups.length - 1; i >= 0; i--) {
      run(1, this.downs[i]!.textures[0]!, wide, this.ups[i]!);
      wide = this.ups[i]!.textures[0]!;
    }
    return wide;
  }

  private allocate(width: number, height: number): void {
    if (this.size === `${width}x${height}`) return;
    this.release();
    this.size = `${width}x${height}`;
    const { gl } = this.context;
    const level = (w: number, h: number) => {
      const target = createTarget(this.context, w, h, [gl.RGBA16F]);
      // The display reads the widest level between its texels.
      gl.bindTexture(gl.TEXTURE_2D, target.textures[0]!.texture);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      return target;
    };
    let w = width;
    let h = height;
    do {
      w = Math.ceil(w / 2);
      h = Math.ceil(h / 2);
      this.downs.push(level(w, h));
    } while (this.downs.length < LEVELS && Math.min(w, h) > SMALLEST);
    this.ups = this.downs.slice(0, -1).map((down) => level(down.width, down.height));
  }

  private release(): void {
    [...this.downs, ...this.ups].forEach((target) => target.destroy());
    this.downs = [];
    this.ups = [];
    this.size = '';
  }
}
