import { shader } from '../shaders/compose';
import type { SceneGpu } from './scene-gpu';

export interface Frame {
  /** `cameraUniform` words. */
  camera: Float32Array;
  previousCamera?: Float32Array;
  /** Samples per pixel already traced: the frame goes on in the sequence from there. */
  firstSample: number;
  /** Samples per pixel traced by this frame. */
  samples: number;
  maxBounces?: number;
  /** Highest luminance an indirect contribution may have, 0 to keep them all. */
  clamp?: number;
}

// `Frame` in pathtrace.wgsl.
const FRAME_BYTES = 160;
// `Queue` in pathtrace.wgsl: its header, then one `State` per pixel.
const QUEUE_HEADER = 16;
const STATE_BYTES = 128;
// Dispatches of one segment each before the one that finishes every path.
const ROUNDS = 3;

export type PathQueues = readonly [GPUBuffer, GPUBuffer];

/**
 * Where paths wait between dispatches. Tracers that never run in the same dispatch can share one pair,
 * sized for the largest: the caller then owns it.
 */
export function createPathQueues(device: GPUDevice, pixels: number): PathQueues {
  const queue = () =>
    device.createBuffer({ size: QUEUE_HEADER + pixels * STATE_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  return [queue(), queue()];
}

/** Pixels of the largest queue that fits in `bytes`. */
export function maxQueuePixels(bytes: number): number {
  return Math.floor((bytes - QUEUE_HEADER) / STATE_BYTES);
}

export interface Shared {
  /** `PathTracer.compile` of the same device. */
  kernels?: Promise<GPUComputePipeline[]>;
  queues?: PathQueues;
}

interface Kernel {
  pipeline: GPUComputePipeline;
  // By group index.
  groups: Record<number, GPUBindGroup>;
}

/** Writes radiance, albedo, normal and depth for one frame. One `encode` per submit. */
export class PathTracer {
  readonly radiance: GPUTexture;
  readonly albedo: GPUTexture;
  readonly normal: GPUTexture;
  readonly depth: GPUTexture;
  private readonly uniform: GPUBuffer;
  private readonly queues: PathQueues;
  private readonly ownQueues: boolean;
  private readonly dispatchSize: GPUBuffer;
  private readonly first: Kernel;
  // By round: rounds read one queue and fill the other in turn.
  private readonly next: Kernel[];
  private readonly prepare: Kernel[];
  private readonly last: Kernel;

  /** The scene plays no part: it can start as soon as there is a device, and serve every tracer of it. */
  static compile(device: GPUDevice): Promise<GPUComputePipeline[]> {
    const module = device.createShaderModule({ code: shader('pathtrace') });
    return Promise.all(
      ['pathtrace_first', 'pathtrace_next', 'pathtrace_last', 'pathtrace_prepare'].map((entryPoint) =>
        device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint } }),
      ),
    );
  }

  static async create(
    device: GPUDevice,
    scene: SceneGpu,
    width: number,
    height: number,
    { kernels = PathTracer.compile(device), queues }: Shared = {},
  ): Promise<PathTracer> {
    if (queues && queues[0].size < QUEUE_HEADER + width * height * STATE_BYTES) {
      throw new Error(`Path queues too small for ${width} by ${height} pixels`);
    }
    return new PathTracer(device, await kernels, scene, width, height, queues);
  }

  private constructor(
    private readonly device: GPUDevice,
    [first, next, last, prepare]: GPUComputePipeline[],
    private readonly scene: SceneGpu,
    private readonly width: number,
    private readonly height: number,
    queues: PathQueues | undefined,
  ) {
    const texture = (format: GPUTextureFormat) =>
      device.createTexture({
        size: [width, height],
        format,
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
      });
    this.radiance = texture('rgba16float');
    this.albedo = texture('rgba16float');
    this.normal = texture('rgba16float');
    this.depth = texture('rg32float');
    this.uniform = device.createBuffer({ size: FRAME_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.ownQueues = !queues;
    this.queues = queues ?? createPathQueues(device, width * height);
    this.dispatchSize = device.createBuffer({ size: 12, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT });

    const outputs = [this.radiance, this.albedo, this.normal, this.depth].map((output) => output.createView());
    const group = (pipeline: GPUComputePipeline, index: number, resources: Record<number, GPUBindingResource>) =>
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(index),
        entries: Object.entries(resources).map(([binding, resource]) => ({ binding: Number(binding), resource })),
      });
    const tracing = (pipeline: GPUComputePipeline, queues: Record<number, GPUBindingResource>): Kernel => ({
      pipeline,
      groups: {
        0: group(pipeline, 0, scene.resources),
        1: group(pipeline, 1, { 0: { buffer: this.uniform }, 1: outputs[0]!, 2: outputs[1]!, 3: outputs[2]!, 4: outputs[3]! }),
        2: group(pipeline, 2, queues),
      },
    });
    const [a, b] = this.queues.map((buffer) => ({ buffer }));
    const sides = [
      [a!, b!],
      [b!, a!],
    ] as const;
    this.first = tracing(first!, { 1: a! });
    this.next = sides.map(([waiting, survivors]) => tracing(next!, { 0: waiting, 1: survivors }));
    this.last = tracing(last!, { 0: sides[ROUNDS % 2]![0] });
    // Runs after the dispatch of a side: reads its survivors and empties the queue it read.
    this.prepare = sides.map(([waiting, survivors]) => ({
      pipeline: prepare!,
      groups: { 2: group(prepare!, 2, { 0: waiting, 1: survivors, 2: { buffer: this.dispatchSize } }) },
    }));
  }

  encode(encoder: GPUCommandEncoder, frame: Frame): void {
    const data = new ArrayBuffer(FRAME_BYTES);
    const floats = new Float32Array(data);
    const uints = new Uint32Array(data);
    floats.set(frame.camera, 0);
    floats.set(frame.previousCamera ?? frame.camera, 16);
    uints.set([this.width, this.height, frame.firstSample, frame.samples, frame.maxBounces ?? 12], 32);
    floats.set([frame.clamp ?? 0, this.scene.envProbability], 37);
    this.device.queue.writeBuffer(this.uniform, 0, data);

    this.queues.forEach((queue) => encoder.clearBuffer(queue, 0, QUEUE_HEADER));

    const pass = encoder.beginComputePass();
    const use = ({ pipeline, groups }: Kernel) => {
      pass.setPipeline(pipeline);
      Object.entries(groups).forEach(([index, group]) => pass.setBindGroup(Number(index), group));
    };
    const sizeNext = (side: number) => {
      use(this.prepare[side]!);
      pass.dispatchWorkgroups(1);
    };
    use(this.first);
    pass.dispatchWorkgroups(Math.ceil(this.width / 8), Math.ceil(this.height / 8));
    // The first dispatch fills the queue that side 0 reads, as side 1 does.
    sizeNext(1);
    for (let round = 0; round < (ROUNDS); round++) {
      use(this.next[round % 2]!);
      pass.dispatchWorkgroupsIndirect(this.dispatchSize, 0);
      sizeNext(round % 2);
    }
    use(this.last);
    pass.dispatchWorkgroupsIndirect(this.dispatchSize, 0);
    pass.end();
  }

  destroy(): void {
    [this.radiance, this.albedo, this.normal, this.depth].forEach((texture) => texture.destroy());
    this.uniform.destroy();
    if (this.ownQueues) this.queues.forEach((queue) => queue.destroy());
    this.dispatchSize.destroy();
  }
}
