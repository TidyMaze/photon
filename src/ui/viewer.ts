import { createEnvironment, type Environment } from '../light/environment';
import { Denoiser } from '../post/denoiser';
import { Display } from '../post/display';
import { Oidn, type OidnRun } from '../post/oidn';
import { Accumulator } from '../render/accumulator';
import { cameraUniform } from '../render/camera';
import { createPathQueues, PathTracer, type PathQueues } from '../render/path-tracer';
import { createSceneGpu, type SceneGpu } from '../render/scene-gpu';
import type { CameraDesc, EnvironmentDesc, SceneData } from '../types';
import { blendWeight, nextSamples, nextScale, previewLevel, SCALES, traceSize } from './controller';
import { ease, planarDepth, poseFrom, positionOf, type Pose } from './orbit';

// GPU milliseconds per frame, leaving the compositor its share of 16.7 ms.
const BUDGET_MS = 14;
const MAX_SAMPLES = 4096;
// Denoised frames after the last change, so its history settles before accumulation starts.
const SETTLE_FRAMES = 8;
const FIRST_OIDN_SAMPLES = 64;
const FADE_FRAMES = 20;
const BLOOM = 0.03;
// Indirect light clamp while moving only: the accumulated image stays unbiased.
const MOVING_CLAMP = 10;
const FULL = SCALES.length - 1;

export interface Settings {
  exposure: number;
  lensRadius: number;
  focusDistance: number;
  denoise: boolean;
}

export interface Status {
  samples: number;
  ms: number;
  triangles: number;
  width: number;
  height: number;
  picture: 'preview' | 'blend' | 'mean' | 'oidn' | 'done';
}

/** Where the eye is and how it looks: what a new viewer needs to show the same picture. */
export interface View {
  pose: Pose;
  settings: Settings;
}

export interface Callbacks {
  status(status: Status): void;
  error(message: string): void;
  lost(): void;
}

/** Everything whose size or bind groups depend on the scene or on the traced size. */
interface Targets {
  gpu: SceneGpu;
  width: number;
  height: number;
  /** By index in `SCALES`, built when first needed. */
  tracers: (PathTracer | undefined)[];
  /** Shared by the tracers: only one runs per frame. */
  queues: PathQueues;
  building: boolean;
  accumulator: Accumulator;
  picture: GPUTexture;
  from: GPUTexture;
  cleaned: GPUTexture;
  destroyed: boolean;
}

const BLEND = /* wgsl */ `
@group(0) @binding(0) var<uniform> weight: f32;
@group(0) @binding(1) var from_image: texture_2d<f32>;
@group(0) @binding(2) var to_image: texture_2d<f32>;
@group(0) @binding(3) var output: texture_storage_2d<rgba16float, write>;

fn load(p: vec2i) -> vec3f {
  return textureLoad(from_image, clamp(p, vec2i(0), vec2i(textureDimensions(from_image)) - 1), 0).rgb;
}

fn cubic(t: f32) -> vec4f {
  return 0.5 * vec4f(t * (-1.0 + t * (2.0 - t)), 2.0 + t * t * (-5.0 + 3.0 * t), t * (1.0 + t * (4.0 - 3.0 * t)), t * t * (t - 1.0));
}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(output);
  if (any(id.xy >= size)) { return; }
  // Catmull-Rom, as Display upscales the preview: no change of sharpness when the blend starts.
  let at = (vec2f(id.xy) + 0.5) / vec2f(size) * vec2f(textureDimensions(from_image)) - 0.5;
  let base = vec2i(floor(at));
  let wx = cubic(fract(at.x));
  let wy = cubic(fract(at.y));
  var from_colour = vec3f(0.0);
  for (var y = 0; y < 4; y++) {
    for (var x = 0; x < 4; x++) {
      from_colour += wx[x] * wy[y] * load(base + vec2i(x, y) - 1);
    }
  }
  let to_colour = textureLoad(to_image, id.xy, 0).rgb;
  textureStore(output, id.xy, vec4f(mix(max(from_colour, vec3f(0.0)), to_colour, weight), 1.0));
}`;

export class Viewer {
  readonly settings: Settings = { exposure: 0, lensRadius: 0, focusDistance: 1, denoise: true };
  private scene?: SceneData;
  private targets?: Targets;
  private environment?: Environment;
  private goal: Pose = poseFrom([0, 0, 1], [0, 0, 0]);
  private pose = this.goal;

  private readonly context: GPUCanvasContext;
  private readonly display: Display;
  private readonly denoiser: Denoiser;
  private readonly oidn: Oidn;
  private readonly blendPipeline: GPUComputePipeline;
  private readonly blendWeightBuffer: GPUBuffer;
  private readonly timing?: { querySet: GPUQuerySet; mark: GPUComputePipeline; slots: { resolve: GPUBuffer; read: GPUBuffer }[] };
  private readonly freeSlots = [0, 1];
  /** Scene loads, resizes and environment changes run one after the other. */
  private tasks: Promise<unknown> = Promise.resolve();
  private waiting: (() => void)[] = [];

  // Change tracking.
  private settledFrames = 0;
  private resetHistory = true;
  private redisplay = false;
  private saveName?: string;

  // Adaptive load.
  private level = 2;
  private denoiserLevel = -1;
  private samplesPerFrame = 1;
  private time = { key: '', ms: 0, count: 0 };
  private lastMs = 0;
  private lastDone = 0;

  private movingSamples = 0;
  private previousCamera?: Float32Array;
  private preview?: GPUTexture;
  private oidnRun?: OidnRun;
  private oidnResult?: GPUTexture;
  private nextOidn = FIRST_OIDN_SAMPLES;
  private oidnBroken = false;
  private fade = 0;
  private cleanedShown = false;
  private lastTick = 0;
  private stopped = false;
  private readonly observer: ResizeObserver;

  static async create(canvas: HTMLCanvasElement, callbacks: Callbacks): Promise<Viewer> {
    const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('no WebGPU adapter');
    const wanted: GPUFeatureName[] = ['timestamp-query', 'subgroups', 'shader-f16', 'float32-filterable'];
    const device = await adapter.requestDevice({
      requiredFeatures: wanted.filter((feature) => adapter.features.has(feature)),
      requiredLimits: {
        maxStorageBuffersPerShaderStage: 10,
        maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
        maxBufferSize: adapter.limits.maxBufferSize,
      },
    });
    // Compiled while the first scene loads. A failure is reported by the first tracer that waits for it.
    const kernels = PathTracer.compile(device);
    kernels.catch(() => undefined);
    return new Viewer(device, canvas, callbacks, kernels);
  }

  private constructor(
    private readonly device: GPUDevice,
    private readonly canvas: HTMLCanvasElement,
    private readonly callbacks: Callbacks,
    private readonly kernels: Promise<GPUComputePipeline[]>,
  ) {
    this.context = canvas.getContext('webgpu')!;
    const format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device, format, alphaMode: 'opaque' });
    this.display = new Display(device, format);
    this.denoiser = new Denoiser(device);
    this.oidn = new Oidn(device);
    const module = device.createShaderModule({ code: BLEND });
    this.blendPipeline = device.createComputePipeline({ layout: 'auto', compute: { module } });
    this.blendWeightBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    if (device.features.has('timestamp-query')) {
      const usage = [GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST];
      const idle = device.createShaderModule({ code: '@compute @workgroup_size(1) fn main() {}' });
      this.timing = {
        mark: device.createComputePipeline({ layout: 'auto', compute: { module: idle } }),
        querySet: device.createQuerySet({ type: 'timestamp', count: 4 }),
        slots: [0, 1].map(() => ({
          resolve: device.createBuffer({ size: 16, usage: usage[0]! }),
          read: device.createBuffer({ size: 16, usage: usage[1]! }),
        })),
      };
    }
    device.addEventListener('uncapturederror', (event) => {
      console.error(event.error.message);
      callbacks.error('Erreur de la carte graphique : la scène est peut-être trop grosse.');
    });
    void device.lost.then(() => {
      if (this.stopped) return;
      this.stopped = true;
      callbacks.lost();
    });
    this.resize();
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas);
    requestAnimationFrame((now) => this.tick(now));
  }

  get currentScene(): SceneData | undefined {
    return this.scene;
  }

  get fovY(): number {
    return this.scene!.camera.fovY;
  }

  get view(): View {
    // The focus follows the eye: give it for where the eye is going.
    const focusDistance = this.settings.focusDistance * (this.goal.distance / this.pose.distance);
    return { pose: this.goal, settings: { ...this.settings, focusDistance } };
  }

  /** Leaves the canvas to another viewer. */
  dispose(): void {
    this.stopped = true;
    this.observer.disconnect();
    this.oidnRun?.abort();
    this.device.destroy();
  }

  /** Replaces the scene, seen as `view` says or from its own camera. The previous picture stays until it is ready. */
  load(scene: SceneData, view?: View): Promise<void> {
    return this.queue(async () => {
      const gpu = await createSceneGpu(this.device, scene);
      const targets = await this.createTargets(gpu, this.canvas.width, this.canvas.height).catch((error: unknown) => {
        gpu.destroy();
        throw error;
      });
      const old = this.targets;
      this.environment?.destroy();
      this.environment = undefined;
      this.scene = scene;
      const { position, target, exposure, lensRadius, focusDistance } = scene.camera;
      this.goal = this.pose = view?.pose ?? poseFrom(position, target);
      Object.assign(this.settings, view?.settings ?? { exposure, lensRadius, focusDistance });
      this.swap(targets);
      old?.gpu.destroy();
    });
  }

  /** Resolves once a frame of the accumulated image is done on the GPU, so on screen. */
  drawn(): Promise<void> {
    return new Promise((resolve) => this.waiting.push(resolve));
  }

  setEnvironment(description: EnvironmentDesc): Promise<void> {
    return this.queue(async () => {
      const { targets, scene } = this;
      if (!targets || !scene) return;
      const environment = await createEnvironment(this.device, description);
      Object.assign(targets.gpu.resources, environment.resources);
      // A scene with a black background never sampled it: the new one must be.
      targets.gpu.envProbability ||= 0.5;
      // Bind groups are made with the tracer.
      this.swap(await this.createTargets(targets.gpu, this.canvas.width, this.canvas.height));
      this.environment?.destroy();
      this.environment = environment;
      scene.environment = description;
    });
  }

  update(changes: Partial<Settings>): void {
    Object.assign(this.settings, changes);
    const onlyExposure = Object.keys(changes).every((key) => key === 'exposure');
    if (onlyExposure) this.redisplay = true;
    else this.invalidate(true);
  }

  move(change: (pose: Pose) => Pose): void {
    this.goal = change(this.goal);
  }

  /** Focuses on what is seen at (u, v), (0, 0) being the top left. Null on the sky. */
  async focusAt(u: number, v: number): Promise<number | null> {
    const tracer = this.targets?.tracers[this.settledFrames < SETTLE_FRAMES ? this.level : FULL];
    if (!tracer) return null;
    const { width, height } = tracer.depth;
    const buffer = this.device.createBuffer({ size: 256, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder();
    const origin = [Math.min(width - 1, Math.floor(u * width)), Math.min(height - 1, Math.floor(v * height))];
    encoder.copyTextureToBuffer({ texture: tracer.depth, origin }, { buffer, bytesPerRow: 256 }, [1, 1]);
    this.device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const distance = new Float32Array(buffer.getMappedRange())[0]!;
    buffer.destroy();
    if (distance <= 0) return null;
    const focusDistance = planarDepth(distance, u, v, this.fovY, width / height);
    this.update({ focusDistance });
    return focusDistance;
  }

  savePng(name: string): void {
    this.saveName = name;
    this.redisplay = true;
  }

  private queue(task: () => Promise<void>): Promise<void> {
    const run = this.tasks.then(task);
    this.tasks = run.catch(() => undefined);
    return run;
  }

  private resize(): void {
    const { canvas } = traceSize(this.canvas.clientWidth, this.canvas.clientHeight, devicePixelRatio);
    if (canvas[0] === this.canvas.width && canvas[1] === this.canvas.height) return;
    [this.canvas.width, this.canvas.height] = canvas;
    void this.queue(async () => {
      if (!this.targets) return;
      this.swap(await this.createTargets(this.targets.gpu, this.canvas.width, this.canvas.height));
    }).catch((error: unknown) => this.callbacks.error(String(error)));
  }

  private async createTargets(gpu: SceneGpu, canvasWidth: number, canvasHeight: number): Promise<Targets> {
    const [width, height] = traceSize(canvasWidth, canvasHeight, 1).trace;
    const tracers: (PathTracer | undefined)[] = SCALES.map(() => undefined);
    const queues = createPathQueues(this.device, width * height);
    tracers[FULL] = await PathTracer.create(this.device, gpu, width, height, { kernels: this.kernels, queues });
    const texture = () =>
      this.device.createTexture({
        size: [width, height],
        format: 'rgba16float',
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.STORAGE_BINDING |
          GPUTextureUsage.COPY_SRC |
          GPUTextureUsage.COPY_DST,
      });
    return {
      gpu,
      width,
      height,
      tracers,
      queues,
      building: false,
      accumulator: new Accumulator(this.device, width, height),
      picture: texture(),
      from: texture(),
      cleaned: texture(),
      destroyed: false,
    };
  }

  private swap(targets: Targets): void {
    const old = this.targets;
    this.targets = targets;
    this.denoiserLevel = -1;
    this.previousCamera = undefined;
    this.invalidate(true);
    if (!old) return;
    old.destroyed = true;
    old.tracers.forEach((tracer) => tracer?.destroy());
    old.queues.forEach((queue) => queue.destroy());
    old.accumulator.destroy();
    [old.picture, old.from, old.cleaned].forEach((texture) => texture.destroy());
  }

  /** Something in the picture changed: back to the preview, and restart accumulating. */
  private invalidate(resetHistory: boolean): void {
    this.settledFrames = 0;
    this.resetHistory ||= resetHistory;
    this.targets?.accumulator.reset();
    this.oidnRun?.abort();
    this.oidnRun = undefined;
    this.oidnResult = undefined;
    this.cleanedShown = false;
    this.nextOidn = FIRST_OIDN_SAMPLES;
  }

  private camera(width: number, height: number): Float32Array {
    const desc: CameraDesc = {
      ...this.scene!.camera,
      position: positionOf(this.pose),
      target: this.pose.target,
      lensRadius: this.settings.lensRadius,
      focusDistance: this.settings.focusDistance,
    };
    return cameraUniform(desc, width, height);
  }

  private tick(now: number): void {
    if (this.stopped) return;
    requestAnimationFrame((next) => this.tick(next));
    const seconds = Math.min((now - this.lastTick) / 1000, 0.1);
    this.lastTick = now;
    const targets = this.targets;
    if (!targets || document.hidden) return;
    if (this.pose !== this.goal) {
      // Focus stays on what it was on: it follows the eye.
      const before = this.pose.distance;
      this.pose = ease(this.pose, this.goal, seconds);
      this.settings.focusDistance *= this.pose.distance / before;
      this.invalidate(false);
    }
    const slot = this.freeSlots.pop();
    if (slot === undefined) return;

    const moving = this.settledFrames < (this.settings.denoise ? SETTLE_FRAMES : 1);
    const tracing = moving || targets.accumulator.samples < MAX_SAMPLES;
    const fading = this.oidnResult !== undefined || (this.cleanedShown && this.fade < 1);
    if (!tracing && !fading && !this.redisplay) {
      this.freeSlots.push(slot);
      return;
    }

    const encoder = this.device.createCommandEncoder();
    // Only a preview frame is timed on the GPU, see `measure`.
    const stamped = moving && this.timing !== undefined;
    if (stamped) this.stampStart(encoder, slot);
    let key = '';
    let source: GPUTexture;
    if (moving) {
      this.settledFrames++;
      [source, key] = this.encodeMoving(encoder, targets);
    } else {
      if (tracing) key = this.encodeStill(encoder, targets);
      source = this.compose(encoder, targets);
    }
    this.present(encoder, source, stamped ? slot : undefined);
    const submitted = performance.now();
    this.device.queue.submit([encoder.finish()]);
    this.redisplay = false;
    this.download();
    this.measure(slot, key, submitted, stamped);
    if (!moving) this.startOidn(targets);
    this.report(targets, moving);
    if (!moving && this.waiting.length > 0) {
      const waiting = this.waiting.splice(0);
      void this.device.queue.onSubmittedWorkDone().then(() => waiting.forEach((resolve) => resolve()));
    }
  }

  private encodeMoving(encoder: GPUCommandEncoder, targets: Targets): [GPUTexture, string] {
    let level = previewLevel(this.settledFrames, this.level);
    let tracer = targets.tracers[level];
    if (!tracer) {
      this.buildTracer(targets, level);
      level = FULL;
      tracer = targets.tracers[FULL]!;
    }
    const { width, height } = tracer.radiance;
    const camera = this.camera(width, height);
    const previousCamera = this.previousCamera ?? camera;
    tracer.encode(encoder, { camera, previousCamera, firstSample: this.movingSamples++, samples: 1, clamp: MOVING_CLAMP });
    this.previousCamera = camera;
    if (!this.settings.denoise) {
      this.preview = tracer.radiance;
    } else {
      if (this.denoiserLevel !== level) {
        this.denoiser.resize(width, height);
        this.denoiserLevel = level;
      }
      const { radiance, albedo, normal, depth } = tracer;
      const inputs = { radiance, albedo, normal, depth, camera, previousCamera, reset: this.resetHistory };
      this.preview = this.denoiser.encode(encoder, inputs);
      this.resetHistory = false;
    }
    return [this.preview, level === this.level ? `moving ${level}` : ''];
  }

  private buildTracer(targets: Targets, level: number): void {
    if (targets.building) return;
    targets.building = true;
    const size = (full: number) => Math.max(1, Math.round(full * SCALES[level]!));
    const shared = { kernels: this.kernels, queues: targets.queues };
    PathTracer.create(this.device, targets.gpu, size(targets.width), size(targets.height), shared)
      .then((tracer) => {
        if (targets.destroyed) tracer.destroy();
        else targets.tracers[level] = tracer;
        targets.building = false;
      })
      .catch((error: unknown) => this.callbacks.error(String(error)));
  }

  private encodeStill(encoder: GPUCommandEncoder, targets: Targets): string {
    const { accumulator, width, height } = targets;
    const tracer = targets.tracers[FULL]!;
    const samples = Math.min(this.samplesPerFrame, MAX_SAMPLES - accumulator.samples);
    tracer.encode(encoder, { camera: this.camera(width, height), firstSample: accumulator.samples, samples });
    accumulator.encode(encoder, tracer, samples);
    return samples === this.samplesPerFrame ? `still ${samples}` : '';
  }

  /** The picture of a still camera: preview, then the mean, then the OIDN result. */
  private compose(encoder: GPUCommandEncoder, targets: Targets): GPUTexture {
    const { accumulator, picture, from, cleaned } = targets;
    if (this.oidnResult) {
      const size = [targets.width, targets.height];
      // The fade to the new result starts from what is on screen. One blend per submit: they share a uniform.
      const shown = this.cleanedShown && this.fade === 1 ? cleaned : picture;
      encoder.copyTextureToTexture({ texture: shown }, { texture: from }, size);
      encoder.copyTextureToTexture({ texture: this.oidnResult }, { texture: cleaned }, size);
      this.oidnResult = undefined;
      this.cleanedShown = true;
      this.fade = 0;
    }
    if (this.cleanedShown) {
      this.fade = Math.min(1, this.fade + 1 / FADE_FRAMES);
      if (this.fade === 1) return cleaned;
      return this.blend(encoder, from, cleaned, this.fade, picture);
    }
    const weight = this.settings.denoise && this.preview ? blendWeight(accumulator.samples) : 1;
    // `picture` is kept up to date even at weight 1: the OIDN fade starts from it.
    return this.blend(encoder, weight < 1 ? this.preview! : accumulator.radiance, accumulator.radiance, weight, picture);
  }

  private blend(encoder: GPUCommandEncoder, a: GPUTexture, b: GPUTexture, weight: number, output: GPUTexture): GPUTexture {
    this.device.queue.writeBuffer(this.blendWeightBuffer, 0, new Float32Array([weight]));
    const group = this.device.createBindGroup({
      layout: this.blendPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.blendWeightBuffer } },
        { binding: 1, resource: a.createView() },
        { binding: 2, resource: b.createView() },
        { binding: 3, resource: output.createView() },
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.blendPipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(output.width / 8), Math.ceil(output.height / 8));
    pass.end();
    return output;
  }

  private startOidn(targets: Targets): void {
    const { accumulator, width, height } = targets;
    if (!this.settings.denoise || this.oidnBroken || this.oidnRun || accumulator.samples < this.nextOidn) return;
    while (this.nextOidn <= accumulator.samples) this.nextOidn *= 2;
    const { radiance: color, albedo, normal } = accumulator;
    const run = this.oidn.denoise({ color, albedo, normal, width, height });
    this.oidnRun = run;
    run.result.then(
      (result) => {
        if (this.oidnRun !== run) return;
        this.oidnRun = undefined;
        this.oidnResult = result ?? undefined;
      },
      (error: unknown) => {
        this.oidnBroken = true;
        this.oidnRun = undefined;
        console.error(error);
        this.callbacks.error('Le débruitage final (OIDN) a échoué. L’image continue de s’affiner sans lui.');
      },
    );
  }

  /** Metal does not time an empty pass: the start mark dispatches a shader that does nothing. */
  private stampStart(encoder: GPUCommandEncoder, slot: number): void {
    const { querySet, mark } = this.timing!;
    const pass = encoder.beginComputePass({ timestampWrites: { querySet, beginningOfPassWriteIndex: 2 * slot } });
    pass.setPipeline(mark);
    pass.dispatchWorkgroups(1);
    pass.end();
  }

  /** Draws to the canvas, the end of that pass being the end of the frame. */
  private present(encoder: GPUCommandEncoder, source: GPUTexture, slot?: number): void {
    const timing = slot === undefined ? undefined : this.timing;
    const stamps = timing && { display: { querySet: timing.querySet, endOfPassWriteIndex: 2 * slot! + 1 } };
    const settings = { exposure: this.settings.exposure, bloom: BLOOM };
    this.display.encode(encoder, source, this.context.getCurrentTexture().createView(), settings, stamps);
    if (!timing) return;
    const { resolve, read } = timing.slots[slot!]!;
    encoder.resolveQuerySet(timing.querySet, 2 * slot!, 2, resolve, 0);
    encoder.copyBufferToBuffer(resolve, 0, read, 0, 16);
  }

  /**
   * Times the frame in `slot` and adapts the load. `key` names what it traced.
   * A still frame is timed by the clock: the picture on screen no longer waits for its tracing, so the end of the
   * display pass can come long before it.
   */
  private measure(slot: number, key: string, submitted: number, stamped: boolean): void {
    const clock = this.device.queue.onSubmittedWorkDone().then(() => {
      // Two frames can be in flight: this one started when the previous one ended.
      const now = performance.now();
      const ms = now - Math.max(submitted, this.lastDone);
      this.lastDone = now;
      return ms;
    });
    const read = stamped ? this.timing!.slots[slot]!.read : undefined;
    const done = read
      ? read.mapAsync(GPUMapMode.READ).then(() => {
          const [begin, end] = new BigUint64Array(read.getMappedRange());
          read.unmap();
          return Number(end! - begin!) / 1e6;
        })
      : clock;
    done.then(
      (ms) => {
        this.freeSlots.push(slot);
        this.adapt(key, ms);
      },
      // A lost device rejects the mapping; `lost` already says it.
      () => undefined,
    );
    if (read) clock.catch(() => undefined);
  }

  private adapt(key: string, ms: number): void {
    if (key === '' || !(ms > 0)) return;
    this.lastMs = ms;
    if (this.time.key !== key) this.time = { key, ms, count: 0 };
    this.time.ms += (ms - this.time.ms) * 0.3;
    if (++this.time.count < 4) return;
    this.time.count = 0;
    if (key === `moving ${this.level}`) this.level = nextScale(this.level, this.time.ms, BUDGET_MS);
    if (key === `still ${this.samplesPerFrame}`) this.samplesPerFrame = nextSamples(this.samplesPerFrame, this.time.ms, BUDGET_MS);
  }

  private report(targets: Targets, moving: boolean): void {
    const { samples } = targets.accumulator;
    let picture: Status['picture'] = 'mean';
    if (moving) picture = 'preview';
    else if (this.cleanedShown) picture = samples >= MAX_SAMPLES && this.fade === 1 && !this.oidnRun ? 'done' : 'oidn';
    else if (this.settings.denoise && blendWeight(samples) < 1) picture = 'blend';
    else if (samples >= MAX_SAMPLES && !this.oidnRun) picture = 'done';
    const rendered = moving ? this.preview! : targets.picture;
    this.callbacks.status({
      samples,
      ms: this.lastMs,
      triangles: this.scene!.indices.length / 3,
      width: rendered.width,
      height: rendered.height,
      picture,
    });
  }

  private download(): void {
    const name = this.saveName;
    if (!name) return;
    this.saveName = undefined;
    // In the same task as the submit, or the canvas is already presented and empty.
    this.canvas.toBlob((blob) => {
      if (!blob) return this.callbacks.error('L’image n’a pas pu être enregistrée.');
      const link = document.createElement('a');
      link.href = URL.createObjectURL(blob);
      link.download = name;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href));
    }, 'image/png');
  }
}
