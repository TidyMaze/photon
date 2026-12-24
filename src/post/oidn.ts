// Intel Open Image Denoise through oidn-web, on the GPUDevice of the renderer.
import type { UNet } from 'oidn-web';
import { computePipeline, storageTexture, uniformBuffer } from './pipeline';

export interface OidnInputs {
  /** Linear HDR radiance. */
  color: GPUTexture;
  /** In [0, 1]. */
  albedo: GPUTexture;
  /** Unit normals in [-1, 1], zero for the sky. */
  normal: GPUTexture;
  width: number;
  height: number;
}

export interface OidnRun {
  /** rgba16float, overwritten by the next run. Null when aborted. */
  result: Promise<GPUTexture | null>;
  abort(): void;
}

const WEIGHTS = `${import.meta.env.BASE_URL}assets/oidn/rt_hdr_calb_cnrm_large.tza`;
// Side of the blocks whose mean luminance sets the exposure, as in the autoexposure of OIDN.
const BLOCK = 16;
// The network works on multiples of this.
const ALIGNMENT = 16;
// Context each tile takes from its neighbours. The default, half the receptive field, has the network run on far more
// pixels of the same image for a picture that does not differ to the eye, seams included.
const TILE_OVERLAP = 32;
const align = (size: number) => Math.ceil(size / ALIGNMENT) * ALIGNMENT;

const BLOCKS_CODE = /* wgsl */ `
@group(0) @binding(0) var color: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> blocks: array<f32>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(color);
  let count = (size + ${BLOCK - 1}u) / ${BLOCK}u;
  if (any(id.xy >= count)) {
    return;
  }
  let first = id.xy * ${BLOCK}u;
  let last = min(first + ${BLOCK}u, size);
  var sum = 0.0;
  for (var y = first.y; y < last.y; y++) {
    for (var x = first.x; x < last.x; x++) {
      sum += dot(textureLoad(color, vec2u(x, y), 0).rgb, vec3f(0.212671, 0.715160, 0.072169));
    }
  }
  let pixels = f32((last.x - first.x) * (last.y - first.y));
  blocks[id.y * count.x + id.x] = sum / pixels;
}`;

// The network expects exposed colour and normals in [0, 1]; its GPU path does neither.
const PREPARE_CODE = /* wgsl */ `
@group(0) @binding(0) var<uniform> scale: f32;
@group(0) @binding(1) var color: texture_2d<f32>;
@group(0) @binding(2) var albedo: texture_2d<f32>;
@group(0) @binding(3) var normal: texture_2d<f32>;
@group(0) @binding(4) var outColor: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var outAlbedo: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var outNormal: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(outColor))) {
    return;
  }
  // Mirrored past the edges: repeating the last row of pixels looks like structure to the network.
  let size = textureDimensions(color);
  let p = select(id.xy, 2u * size - 1u - min(id.xy, 2u * size - 1u), id.xy >= size);
  let value = textureLoad(color, p, 0).rgb;
  textureStore(outColor, id.xy, vec4f(clamp(value * scale, vec3f(0.0), vec3f(65504.0)), 1.0));
  textureStore(outAlbedo, id.xy, clamp(textureLoad(albedo, p, 0), vec4f(0.0), vec4f(1.0)));
  textureStore(outNormal, id.xy, vec4f(textureLoad(normal, p, 0).xyz * 0.5 + 0.5, 1.0));
}`;

const FINISH_CODE = /* wgsl */ `
@group(0) @binding(0) var<uniform> scale: f32;
@group(0) @binding(1) var<storage, read> denoised: array<vec4f>;
@group(0) @binding(2) var output: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(output);
  if (any(id.xy >= size)) {
    return;
  }
  // The network ran on the padded width.
  let stride = (size.x + ${ALIGNMENT - 1}u) & ~${ALIGNMENT - 1}u;
  let value = denoised[id.y * stride + id.x].rgb / scale;
  textureStore(output, id.xy, vec4f(clamp(value, vec3f(0.0), vec3f(65504.0)), 1.0));
}`;

// The caller may overwrite its textures as soon as denoise returns.
const COPY_CODE = /* wgsl */ `
@group(0) @binding(0) var color: texture_2d<f32>;
@group(0) @binding(1) var albedo: texture_2d<f32>;
@group(0) @binding(2) var normal: texture_2d<f32>;
@group(0) @binding(3) var outColor: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var outAlbedo: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var outNormal: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(color))) {
    return;
  }
  var value = textureLoad(color, id.xy, 0).rgb;
  value = select(vec3f(0.0), value, (bitcast<vec3u>(value) & vec3u(0x7f800000u)) != vec3u(0x7f800000u));
  textureStore(outColor, id.xy, vec4f(clamp(value, vec3f(0.0), vec3f(65504.0)), 1.0));
  textureStore(outAlbedo, id.xy, textureLoad(albedo, id.xy, 0));
  textureStore(outNormal, id.xy, textureLoad(normal, id.xy, 0));
}`;

interface Targets {
  color: GPUTexture;
  albedo: GPUTexture;
  normal: GPUTexture;
  output: GPUTexture;
}

interface Job {
  aborted: boolean;
  /** Stops the network and ends the wait for it. */
  stop?: () => void;
}

export class Oidn {
  private network?: Promise<UNet>;
  private targets?: Targets;
  /** Settles when the GPU work of the previous run is over: they share buffers. */
  private tail: Promise<unknown> = Promise.resolve();
  private readonly copy;
  private readonly blocks;
  private readonly prepare;
  private readonly finish;
  private readonly scale: GPUBuffer;

  constructor(private readonly device: GPUDevice, private readonly weightsUrl = WEIGHTS) {
    this.copy = computePipeline(device, COPY_CODE, ['float', 'float', 'float', 'rgba16float', 'rgba16float', 'rgba16float']);
    this.blocks = computePipeline(device, BLOCKS_CODE, ['float', 'storage']);
    this.prepare = computePipeline(device, PREPARE_CODE, [
      'uniform', 'float', 'float', 'float', 'rgba16float', 'rgba16float', 'rgba16float',
    ]);
    this.finish = computePipeline(device, FINISH_CODE, ['uniform', 'read-only-storage', 'rgba16float']);
    this.scale = uniformBuffer(device, new Float32Array(4));
  }

  denoise(inputs: OidnInputs): OidnRun {
    const job: Job = { aborted: false };
    let cancel!: (value: null) => void;
    const cancelled = new Promise<null>((resolve) => (cancel = resolve));
    const snapshot = this.snapshot(inputs);
    const run = this.tail
      .then(() => this.run(snapshot, job))
      .finally(() => [snapshot.color, snapshot.albedo, snapshot.normal].forEach((texture) => texture.destroy()));
    this.tail = run.catch(() => null);
    return {
      result: Promise.race([run, cancelled]),
      abort() {
        job.aborted = true;
        job.stop?.();
        cancel(null);
      },
    };
  }

  async destroy(): Promise<void> {
    await this.tail;
    (await this.network)?.dispose();
    Object.values(this.targets ?? {}).forEach((texture: GPUTexture) => texture.destroy());
    this.scale.destroy();
  }

  private snapshot({ color, albedo, normal, width, height }: OidnInputs): OidnInputs {
    const make = () => storageTexture(this.device, width, height, 'rgba16float');
    const copy = { color: make(), albedo: make(), normal: make(), width, height };
    this.dispatch(this.copy, [color, albedo, normal, copy.color, copy.albedo, copy.normal], width, height);
    return copy;
  }

  private load(): Promise<UNet> {
    this.network ??= this.download().catch((error: unknown) => {
      this.network = undefined;
      throw error;
    });
    return this.network;
  }

  private async download(): Promise<UNet> {
    // The bundle: the modules under lib/ import each other without extensions, which Node rejects.
    const library = import('oidn-web/dist/oidn.js' as string) as Promise<typeof import('oidn-web')>;
    const [{ initUNetFromBuffer }, response] = await Promise.all([library, fetch(this.weightsUrl)]);
    if (!response.ok) throw new Error(`OIDN weights ${this.weightsUrl}: HTTP ${response.status}`);
    return initUNetFromBuffer(await response.arrayBuffer(), { device: this.device }, { aux: true, hdr: true });
  }

  private async run(inputs: OidnInputs, job: Job): Promise<GPUTexture | null> {
    if (job.aborted) return null;
    const { width, height } = inputs;
    const padded = { width: align(width), height: align(height) };
    const network = await this.load();
    await network.prepareForImage(padded.width, padded.height, { tileOverlap: TILE_OVERLAP });
    const scale = await this.exposure(inputs.color);
    if (job.aborted) return null;

    const targets = this.allocate(width, height);
    this.device.queue.writeBuffer(this.scale, 0, new Float32Array([scale]));
    this.dispatch(this.prepare, [this.scale, inputs.color, inputs.albedo, inputs.normal, targets.color, targets.albedo, targets.normal], padded.width, padded.height);

    const finished = await new Promise<boolean>((resolve, reject) => {
      const stop = network.tileExecute({
        color: { data: targets.color, ...padded },
        albedo: { data: targets.albedo, ...padded },
        normal: { data: targets.normal, ...padded },
        scheduling: 'animation-frame',
        tileOverlap: TILE_OVERLAP,
        done: ({ data }) => {
          this.dispatch(this.finish, [this.scale, data as GPUBuffer, targets.output], width, height);
          resolve(true);
        },
        error: reject,
      });
      job.stop = () => {
        stop();
        resolve(false);
      };
    });
    if (finished) return targets.output;
    // The tile in flight still submits its last pass.
    await new Promise((resolve) => setTimeout(resolve));
    await this.device.queue.onSubmittedWorkDone();
    return null;
  }

  /** The factor that brings the log-average luminance to middle grey. */
  private async exposure(color: GPUTexture): Promise<number> {
    const count = Math.ceil(color.width / BLOCK) * Math.ceil(color.height / BLOCK);
    const blocks = this.device.createBuffer({ size: count * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readback = this.device.createBuffer({ size: count * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const across = Math.ceil(color.width / BLOCK);
    this.dispatch(this.blocks, [color, blocks], across, Math.ceil(color.height / BLOCK), (encoder) =>
      encoder.copyBufferToBuffer(blocks, 0, readback, 0, count * 4),
    );
    await readback.mapAsync(GPUMapMode.READ);
    let sum = 0;
    let lit = 0;
    for (const luminance of new Float32Array(readback.getMappedRange())) {
      if (luminance <= 1e-8) continue;
      sum += Math.log2(luminance);
      lit++;
    }
    blocks.destroy();
    readback.destroy();
    return lit > 0 ? 0.18 / 2 ** (sum / lit) : 1;
  }

  private dispatch(
    { pipeline, bind }: ReturnType<typeof computePipeline>,
    resources: (GPUTexture | GPUBuffer)[],
    width: number,
    height: number,
    after?: (encoder: GPUCommandEncoder) => void,
  ): void {
    const encoder = this.device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind(resources));
    pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
    pass.end();
    after?.(encoder);
    this.device.queue.submit([encoder.finish()]);
  }

  private allocate(width: number, height: number): Targets {
    if (this.targets?.output.width === width && this.targets.output.height === height) return this.targets;
    Object.values(this.targets ?? {}).forEach((texture: GPUTexture) => texture.destroy());
    const make = (w: number, h: number) => storageTexture(this.device, w, h, 'rgba16float');
    const input = () => make(align(width), align(height));
    this.targets = { color: input(), albedo: input(), normal: input(), output: make(width, height) };
    return this.targets;
  }
}
