import { shader } from '../shaders/compose';
import { storageTexture } from './pipeline';

const LEVELS = 6;
const SMALLEST = 8;

/** Half-resolution blur of an image with the same mean, for a small energy-conserving mix. */
export class Bloom {
  private readonly down: GPUComputePipeline;
  private readonly up: GPUComputePipeline;
  private downs: GPUTexture[] = [];
  private ups: GPUTexture[] = [];
  private size = '';

  constructor(private readonly device: GPUDevice) {
    const module = device.createShaderModule({ code: shader('bloom') });
    const pipeline = (entryPoint: string) => device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint } });
    this.down = pipeline('down');
    this.up = pipeline('up');
  }

  encode(pass: GPUComputePassEncoder, source: GPUTexture): GPUTexture {
    this.allocate(source.width, source.height);
    const run = (pipeline: GPUComputePipeline, textures: Record<number, GPUTexture>, output: GPUTexture) => {
      const entries = Object.entries({ ...textures, 2: output }).map(([binding, texture]) => ({
        binding: Number(binding),
        resource: texture.createView(),
      }));
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
      pass.dispatchWorkgroups(Math.ceil(output.width / 8), Math.ceil(output.height / 8));
    };
    this.downs.forEach((output, i) => run(this.down, { 0: i === 0 ? source : this.downs[i - 1]! }, output));
    let wide = this.downs[this.downs.length - 1]!;
    for (let i = this.ups.length - 1; i >= 0; i--) {
      run(this.up, { 0: this.downs[i]!, 1: wide }, this.ups[i]!);
      wide = this.ups[i]!;
    }
    return wide;
  }

  destroy(): void {
    [...this.downs, ...this.ups].forEach((texture) => texture.destroy());
    this.downs = [];
    this.ups = [];
    this.size = '';
  }

  private allocate(width: number, height: number): void {
    if (this.size === `${width}x${height}`) return;
    this.destroy();
    this.size = `${width}x${height}`;
    let w = width;
    let h = height;
    do {
      w = Math.ceil(w / 2);
      h = Math.ceil(h / 2);
      this.downs.push(storageTexture(this.device, w, h, 'rgba16float'));
    } while (this.downs.length < LEVELS && Math.min(w, h) > SMALLEST);
    this.ups = this.downs.slice(0, -1).map((level) => storageTexture(this.device, level.width, level.height, 'rgba16float'));
  }
}
