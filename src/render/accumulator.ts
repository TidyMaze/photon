const NAMES = ['radiance', 'albedo', 'normal'] as const;

export type AccumulatorInputs = Record<(typeof NAMES)[number], GPUTexture>;

// Core WebGPU has no read-write rgba32float, so each mean is read from one texture and written to another.
const SHADER = /* wgsl */ `
@group(0) @binding(0) var<uniform> weight: f32;
${NAMES.map(
  (_, i) => `
@group(0) @binding(${1 + 3 * i}) var fresh${i}: texture_2d<f32>;
@group(0) @binding(${2 + 3 * i}) var mean${i}: texture_2d<f32>;
@group(0) @binding(${3 + 3 * i}) var next${i}: texture_storage_2d<rgba32float, write>;`,
).join('')}

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= textureDimensions(next0))) { return; }
${NAMES.map((_, i) => `  textureStore(next${i}, id.xy, mix(textureLoad(mean${i}, id.xy, 0), textureLoad(fresh${i}, id.xy, 0), weight));`).join('\n')}
}`;

/** Running mean of the path tracer's frames. One `encode` per submit. */
export class Accumulator {
  samples = 0;
  private current = 0;
  private readonly pairs: [GPUTexture, GPUTexture][];
  private readonly weight: GPUBuffer;
  private readonly pipeline: GPUComputePipeline;

  constructor(
    private readonly device: GPUDevice,
    width: number,
    height: number,
  ) {
    const texture = () =>
      device.createTexture({
        size: [width, height],
        format: 'rgba32float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC,
      });
    this.pairs = NAMES.map(() => [texture(), texture()]);
    this.weight = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const module = device.createShaderModule({ code: SHADER });
    this.pipeline = device.createComputePipeline({ layout: 'auto', compute: { module } });
  }

  get radiance(): GPUTexture {
    return this.pairs[0]![this.current]!;
  }

  get albedo(): GPUTexture {
    return this.pairs[1]![this.current]!;
  }

  get normal(): GPUTexture {
    return this.pairs[2]![this.current]!;
  }

  /** Adds a frame that holds the mean of `samples` samples. */
  encode(encoder: GPUCommandEncoder, inputs: AccumulatorInputs, samples: number): void {
    this.samples += samples;
    this.device.queue.writeBuffer(this.weight, 0, new Float32Array([samples / this.samples]));
    const next = 1 - this.current;
    const entries = NAMES.flatMap((name, i) => [
      { binding: 1 + 3 * i, resource: inputs[name].createView() },
      { binding: 2 + 3 * i, resource: this.pairs[i]![this.current]!.createView() },
      { binding: 3 + 3 * i, resource: this.pairs[i]![next]!.createView() },
    ]);
    const group = this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.weight } }, ...entries],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(this.radiance.width / 8), Math.ceil(this.radiance.height / 8));
    pass.end();
    this.current = next;
  }

  /** The next frame replaces the mean. */
  reset(): void {
    this.samples = 0;
  }

  destroy(): void {
    this.pairs.flat().forEach((texture) => texture.destroy());
    this.weight.destroy();
  }
}
