import type { EnvironmentDesc, SceneData } from '../types';
import { BaseViewer, BLOOM, MAX_SAMPLES, MOVING_CLAMP, SETTLE_FRAMES } from '../ui/base-viewer';
import { blendWeight, nextRows, pace, PHONE_TRACED_PIXELS, SCALES, traceSize } from '../ui/controller';
import type { Callbacks, Status, View } from '../ui/viewer';
import { GlAccumulator, HALF_FLOAT_MAX_SAMPLES } from './accumulator';
import { createGl, createProgram, createTarget, draw, type GlContext, type Program, type Target, type Texture } from './context';
import { GlDenoiser } from './denoiser';
import { GlDisplay } from './display';
import { bands } from './load';
import { createGlScene, type GlScene } from './scene';
import { compileTracer, GlTracer } from './tracer';

const FULL = SCALES.length - 1;
// A phone kills the page over a long draw: a still sample starts this many bands thin.
const FIRST_BANDS = 32;
const MOST_SAMPLES_PER_SUBMIT = 8;
// Submits to wait before a larger preview is tried again, so the resolution does not flicker.
const HOLD_SUBMITS = 60;
// The preview is gone after a quarter of the samples the WebGPU one takes: it is smaller.
const BLEND_SPEED = 4;

// Upscales the preview with Catmull-Rom, then mixes it into the accumulated picture.
const BLEND = `
uniform sampler2D from_image;
uniform sampler2D to_image;
uniform vec2 size;
uniform float weight;
layout(location = 0) out vec4 colour;

vec4 cubic(float t) {
  return 0.5 * vec4(t * (-1.0 + t * (2.0 - t)), 2.0 + t * t * (-5.0 + 3.0 * t), t * (1.0 + t * (4.0 - 3.0 * t)), t * t * (t - 1.0));
}

void main() {
  ivec2 last = textureSize(from_image, 0) - 1;
  vec2 at = gl_FragCoord.xy / size * vec2(last + 1) - 0.5;
  ivec2 base = ivec2(floor(at));
  vec4 wx = cubic(fract(at.x));
  vec4 wy = cubic(fract(at.y));
  vec3 from_colour = vec3(0.0);
  for (int y = 0; y < 4; y++) {
    for (int x = 0; x < 4; x++) {
      from_colour += wx[x] * wy[y] * texelFetch(from_image, clamp(base + ivec2(x, y) - 1, ivec2(0), last), 0).rgb;
    }
  }
  vec3 to_colour = texelFetch(to_image, min(ivec2(gl_FragCoord.xy), textureSize(to_image, 0) - 1), 0).rgb;
  colour = vec4(mix(max(from_colour, vec3(0.0)), to_colour, weight), 1.0);
}`;

/** Everything whose size depends on the scene or on the traced size. */
interface Targets {
  scene: GlScene;
  program: Program;
  width: number;
  height: number;
  /** By index in `SCALES`, built when first needed. */
  tracers: (GlTracer | undefined)[];
  accumulator: GlAccumulator;
  /** The last preview at full size, and the blend that leaves it. */
  from: Target;
  picture: Target;
}

/** A submit the GPU has not finished. */
interface Submit {
  sync: WebGLSync;
  submitted: number;
  /** What it traced: rows of a still sample, or the level of a preview. */
  rows?: number;
  level?: number;
  drawn: (() => void)[];
}

/** The WebGL2 twin of `Viewer`. No compute and no GPU timer: draws are cut into bands and timed by fences. */
export class GlViewer extends BaseViewer {
  private targets?: Targets;
  private settledFrames = 0;
  private resetHistory = true;
  private movingSamples = 0;
  private previousCamera?: Float32Array;
  private preview?: Texture;
  private previewKept = false;
  private shown?: Texture;
  /** The tracer of the last whole image, whose distances a double tap reads. */
  private seen?: GlTracer;

  // Adaptive load: rows of one sample per still submit.
  private rows = 1;
  private row = 0;
  /** Samples per draw of the image under way. */
  private rowSamples = 1;
  private level = 0;
  private hold = 0;
  private submits: Submit[] = [];
  private lastMs = 0;
  private lastDone = 0;
  private lastTick = 0;
  /** Shortest time between two frames: the refresh of the display. */
  private period = 1000 / 30;

  private readonly observer: ResizeObserver;

  static async create(canvas: HTMLCanvasElement, callbacks: Callbacks): Promise<GlViewer> {
    const context = createGl(canvas);
    // Compiled while the first scene loads. A failure is reported by that load.
    const program = compileTracer(context);
    program.catch(() => undefined);
    const [denoiser, display, blend] = await Promise.all([
      GlDenoiser.create(context),
      GlDisplay.create(context),
      createProgram(context, BLEND),
    ]);
    return new GlViewer(canvas, callbacks, context, program, denoiser, display, blend);
  }

  private constructor(
    canvas: HTMLCanvasElement,
    callbacks: Callbacks,
    private readonly context: GlContext,
    private readonly program: Promise<Program>,
    private readonly denoiser: GlDenoiser,
    private readonly display: GlDisplay,
    private readonly blendProgram: Program,
  ) {
    super(canvas, callbacks);
    canvas.addEventListener('webglcontextlost', (event) => {
      event.preventDefault();
      if (this.stopped) return;
      this.stopped = true;
      callbacks.lost();
    });
    this.resize();
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas);
    requestAnimationFrame((now) => this.tick(now));
  }

  /** Leaves the page to another viewer. */
  dispose(): void {
    this.stopped = true;
    this.observer.disconnect();
    this.submits.splice(0).forEach(({ sync }) => this.context.gl.deleteSync(sync));
    if (this.targets) {
      this.free(this.targets);
      this.targets.scene.destroy();
      this.targets = undefined;
    }
    this.denoiser.destroy();
    this.display.destroy();
  }

  /** Replaces the scene, seen as `view` says or from its own camera. The previous picture stays until it is ready. */
  load(scene: SceneData, view?: View): Promise<void> {
    return this.queue(async () => {
      const gpu = await createGlScene(this.context, scene);
      const targets = await this.createTargets(gpu).catch((error: unknown) => {
        gpu.destroy();
        throw error;
      });
      const old = this.targets;
      this.look(scene, view);
      this.swap(targets);
      old?.scene.destroy();
    });
  }

  setEnvironment(description: EnvironmentDesc): Promise<void> {
    return this.queue(async () => {
      const { targets, scene } = this;
      if (!targets || !scene) return;
      await targets.scene.setEnvironment(description);
      scene.environment = description;
      this.invalidate(true);
    });
  }

  /** Focuses on what is seen at (u, v), (0, 0) being the top left. Null on the sky. */
  async focusAt(u: number, v: number): Promise<number | null> {
    if (!this.seen) return null;
    const { gl } = this.context;
    const { framebuffer, width, height } = this.seen.output;
    const pixel = new Float32Array(4);
    const at = (share: number, size: number) => Math.min(size - 1, Math.floor(share * size));
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    gl.readBuffer(gl.COLOR_ATTACHMENT3);
    // Waits for the GPU: only ever on a double tap.
    gl.readPixels(at(u, width), at(v, height), 1, 1, gl.RGBA, gl.FLOAT, pixel);
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    return this.focusOn(pixel[0]!, u, v);
  }

  private get maxSamples(): number {
    const { gl, meanFormat } = this.context;
    return meanFormat === gl.RGBA16F ? HALF_FLOAT_MAX_SAMPLES : MAX_SAMPLES;
  }

  protected invalidate(resetHistory: boolean): void {
    this.settledFrames = 0;
    this.resetHistory ||= resetHistory;
    this.previewKept = false;
    this.row = 0;
    this.targets?.accumulator.reset();
  }

  private resize(): void {
    const { canvas } = traceSize(this.canvas.clientWidth, this.canvas.clientHeight, devicePixelRatio);
    if (canvas[0] === this.canvas.width && canvas[1] === this.canvas.height) return;
    [this.canvas.width, this.canvas.height] = canvas;
    void this.queue(async () => {
      if (!this.targets || this.stopped) return;
      this.swap(await this.createTargets(this.targets.scene));
    }).catch((error: unknown) => this.callbacks.error(String(error)));
  }

  private async createTargets(scene: GlScene): Promise<Targets> {
    const [width, height] = traceSize(this.canvas.width, this.canvas.height, 1, PHONE_TRACED_PIXELS).trace;
    const program = await this.program;
    const tracers: (GlTracer | undefined)[] = SCALES.map(() => undefined);
    tracers[FULL] = new GlTracer(this.context, program, width, height);
    const { gl } = this.context;
    const target = () => createTarget(this.context, width, height, [gl.RGBA16F]);
    const accumulator = await GlAccumulator.create(this.context, width, height);
    return { scene, program, width, height, tracers, accumulator, from: target(), picture: target() };
  }

  private swap(targets: Targets): void {
    const old = this.targets;
    this.targets = targets;
    this.shown = this.seen = this.preview = this.previousCamera = undefined;
    this.rows = Math.ceil(targets.height / FIRST_BANDS);
    this.invalidate(true);
    if (old) this.free(old);
  }

  private free({ tracers, accumulator, from, picture }: Targets): void {
    tracers.forEach((tracer) => tracer?.destroy());
    accumulator.destroy();
    from.destroy();
    picture.destroy();
  }

  private tick(now: number): void {
    if (this.stopped) return;
    requestAnimationFrame((next) => this.tick(next));
    const elapsed = now - this.lastTick;
    this.lastTick = now;
    if (elapsed >= 8) this.period = Math.min(this.period, elapsed);
    if (document.hidden || this.context.gl.isContextLost()) return;
    try {
      this.collect();
      this.frame(Math.min(elapsed / 1000, 0.1));
    } catch (error) {
      this.stopped = true;
      console.error(error);
      this.callbacks.error('Erreur de la carte graphique : le rendu est arrêté. Rechargez la page.');
    }
  }

  private frame(seconds: number): void {
    const targets = this.targets;
    if (!targets) return;
    this.follow(seconds);
    // Never more than two submits waiting for the GPU.
    if (this.submits.length >= 2) return;
    const moving = this.settledFrames < (this.settings.denoise ? SETTLE_FRAMES : 1);
    const tracing = moving || targets.accumulator.samples < this.maxSamples;
    if (!tracing && !this.redisplay) return;

    const submit: Omit<Submit, 'sync' | 'submitted'> = { drawn: [] };
    let fresh: Texture | undefined;
    if (moving) {
      this.settledFrames++;
      submit.level = this.level;
      fresh = this.traceMoving(targets);
    } else if (tracing) {
      submit.rows = this.rows;
      if (this.traceStill(targets)) {
        fresh = this.compose(targets);
        submit.drawn = this.waiting.splice(0);
      }
    }
    this.shown = fresh ?? this.shown;
    if (this.shown && (fresh || this.redisplay)) {
      this.display.draw(this.shown, { exposure: this.settings.exposure, bloom: BLOOM });
      this.redisplay = false;
      this.download();
    }
    const { gl } = this.context;
    const sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    // Null on a context just lost.
    if (sync) this.submits.push({ ...submit, sync, submitted: performance.now() });
    this.report(targets, moving);
  }

  private traceMoving(targets: Targets): Texture {
    const size = (full: number) => Math.max(1, Math.round(full * SCALES[this.level]!));
    const tracer = (targets.tracers[this.level] ??= new GlTracer(
      this.context,
      targets.program,
      size(targets.width),
      size(targets.height),
    ));
    const camera = this.camera(tracer.output.width, tracer.output.height);
    tracer.render(targets.scene, { camera, sample: this.movingSamples++, clamp: MOVING_CLAMP });
    this.seen = tracer;
    if (!this.settings.denoise) this.preview = tracer.output.textures[0]!;
    else {
      this.preview = this.denoiser.moving(tracer.output, camera, this.previousCamera ?? camera, this.resetHistory);
      this.resetHistory = false;
    }
    this.previousCamera = camera;
    return this.preview!;
  }

  /** Traces the next rows of the accumulated image. True once at least one more sample covers it all. */
  private traceStill(targets: Targets): boolean {
    const { accumulator, width, height, scene } = targets;
    if (!this.previewKept && this.preview) {
      // The denoiser is about to reuse what holds the preview.
      this.blend(this.preview, this.preview, 0, targets.from);
      this.previewKept = true;
    }
    const tracer = targets.tracers[FULL]!;
    const camera = this.camera(width, height);
    let whole = false;
    const from = { row: this.row, samples: this.rowSamples };
    for (const { first, count, samples, whole: last } of bands(from, this.rows, height, this.maxSamples - accumulator.samples)) {
      tracer.render(scene, { camera, sample: accumulator.samples, samples }, { first, count });
      this.row = last ? 0 : first + count;
      this.rowSamples = samples;
      if (!last) continue;
      accumulator.add(tracer.output, samples);
      this.seen = tracer;
      whole = true;
    }
    return whole;
  }

  private compose(targets: Targets): Texture {
    const { accumulator, from, picture } = targets;
    if (!this.settings.denoise) return accumulator.radiance;
    const cleaned = this.denoiser.still(accumulator);
    const weight = this.previewKept ? blendWeight(accumulator.samples * BLEND_SPEED) : 1;
    if (weight === 1) return cleaned;
    this.blend(from.textures[0]!, cleaned, weight, picture);
    return picture.textures[0]!;
  }

  private blend(from_image: Texture, to_image: Texture, weight: number, target: Target): void {
    const size = [target.width, target.height];
    draw(this.context, this.blendProgram, target, { from_image, to_image }, { size, weight });
  }

  /** Reads the fences the GPU has passed, and adapts the load to the time each submit took. */
  private collect(): void {
    const { gl } = this.context;
    let count = 0;
    while (count < this.submits.length && gl.getSyncParameter(this.submits[count]!.sync, gl.SYNC_STATUS) === gl.SIGNALED) count++;
    if (count === 0) return;
    const passed = this.submits.splice(0, count);
    // The GPU started on them when it was done with what came before. Passed together, they share the time.
    const now = performance.now();
    const ms = (now - Math.max(passed[0]!.submitted, this.lastDone)) / count;
    this.lastDone = now;
    this.lastMs = ms;
    for (const { sync, rows, level, drawn } of passed) {
      gl.deleteSync(sync);
      drawn.forEach((resolve) => resolve());
      // Only a submit made at the present load says anything about it.
      if (rows !== undefined && rows === this.rows) {
        this.rows = nextRows(rows, ms, this.period, MOST_SAMPLES_PER_SUBMIT * this.targets!.height);
      }
      if (level !== undefined && level === this.level) this.adaptLevel(ms);
    }
  }

  private adaptLevel(ms: number): void {
    const step = pace(ms, this.period);
    this.hold = Math.max(0, this.hold - 1);
    if (step < 0 && this.level > 0) {
      this.level--;
      this.hold = HOLD_SUBMITS;
    } else if (step > 0 && this.hold === 0 && this.level < FULL) this.level++;
  }

  private report(targets: Targets, moving: boolean): void {
    const { samples } = targets.accumulator;
    let picture: Status['picture'] = 'mean';
    if (moving) picture = 'preview';
    else if (samples >= this.maxSamples) picture = 'done';
    else if (this.settings.denoise && this.previewKept && blendWeight(samples * BLEND_SPEED) < 1) picture = 'blend';
    const size = moving ? this.preview! : targets;
    this.callbacks.status({
      samples,
      ms: this.lastMs,
      triangles: this.scene!.indices.length / 3,
      width: size.width,
      height: size.height,
      picture,
    });
  }
}
