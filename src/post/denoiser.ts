import { shader } from '../shaders/compose';
import { computePipeline, storageTexture, uniformBuffer } from './pipeline';

export interface DenoiserInputs {
  radiance: GPUTexture;
  albedo: GPUTexture;
  normal: GPUTexture;
  depth: GPUTexture;
  /** `Camera` of common.wgsl, 16 floats. */
  camera: Float32Array;
  previousCamera: Float32Array;
  reset: boolean;
}

const ITERATIONS = 5;

/** One set of everything that alternates between frames. */
interface History {
  color: GPUTexture;
  moments: GPUTexture;
  geometry: GPUTexture;
}

/** SVGF: temporal accumulation then an edge-avoiding a-trous filter, on albedo-demodulated radiance. */
export class Denoiser {
  private readonly reproject;
  private readonly atrous;
  private readonly frame: GPUBuffer;
  private readonly passes: GPUBuffer[];
  private textures: GPUTexture[] = [];
  private histories: History[] = [];
  private work?: { a: GPUTexture; b: GPUTexture; output: GPUTexture };
  private size = [0, 0];
  private current = 0;
  private hasHistory = false;

  constructor(private readonly device: GPUDevice) {
    this.reproject = computePipeline(device, shader('reproject'), [
      'uniform', 'float', 'float', 'float', 'float', 'float', 'float', 'uint', 'rgba16float', 'rgba32float', 'rg32uint',
    ]);
    this.atrous = computePipeline(device, shader('atrous'), ['uniform', 'uniform', 'float', 'uint', 'float', 'float', 'rgba16float', 'float']);
    this.frame = device.createBuffer({ size: 144, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.passes = Array.from({ length: ITERATIONS }, (_, i) =>
      uniformBuffer(device, new Uint32Array([1 << i, i === ITERATIONS - 1 ? 1 : 0, i % 2, 0])),
    );
  }

  resize(width: number, height: number): void {
    this.destroyTextures();
    const make = (format: GPUTextureFormat) => {
      const texture = storageTexture(this.device, width, height, format);
      this.textures.push(texture);
      return texture;
    };
    this.histories = [0, 1].map(() => ({ color: make('rgba16float'), moments: make('rgba32float'), geometry: make('rg32uint') }));
    this.work = { a: make('rgba16float'), b: make('rgba16float'), output: make('rgba16float') };
    this.size = [width, height];
    this.hasHistory = false;
  }

  /** Records one frame. The returned texture is overwritten by the next call. */
  encode(encoder: GPUCommandEncoder, inputs: DenoiserInputs, timestampWrites?: GPUComputePassTimestampWrites): GPUTexture {
    const { a, b, output } = this.work!;
    const previous = this.histories[this.current]!;
    this.current ^= 1;
    const next = this.histories[this.current]!;

    this.device.queue.writeBuffer(this.frame, 0, inputs.camera as Float32Array<ArrayBuffer>);
    this.device.queue.writeBuffer(this.frame, 64, inputs.previousCamera as Float32Array<ArrayBuffer>);
    this.device.queue.writeBuffer(this.frame, 128, new Uint32Array([this.hasHistory && !inputs.reset ? 1 : 0]));
    this.hasHistory = true;

    const [width, height] = this.size as [number, number];
    const pass = encoder.beginComputePass({ timestampWrites });
    const run = ({ pipeline }: { pipeline: GPUComputePipeline }, group: GPUBindGroup) => {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
    };
    run(this.reproject, this.reproject.bind([
      this.frame, inputs.radiance, inputs.albedo, inputs.normal, inputs.depth,
      previous.color, previous.moments, previous.geometry, a, next.moments, next.geometry,
    ]));
    // The first iteration is what the next frame will accumulate on.
    const chain = [a, next.color, a, b, a, output];
    for (let i = 0; i < ITERATIONS; i++) {
      run(this.atrous, this.atrous.bind([
        this.frame, this.passes[i]!, chain[i]!, next.geometry, inputs.albedo, inputs.radiance, chain[i + 1]!, next.moments,
      ]));
    }
    pass.end();
    return output;
  }

  destroy(): void {
    this.destroyTextures();
    this.frame.destroy();
    this.passes.forEach((buffer) => buffer.destroy());
  }

  private destroyTextures(): void {
    this.textures.forEach((texture) => texture.destroy());
    this.textures = [];
  }
}
