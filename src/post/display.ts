import { shader } from '../shaders/compose';
import { Bloom } from './bloom';
import { uniformBuffer } from './pipeline';

export interface DisplaySettings {
  /** In stops. */
  exposure: number;
  /** Share of the blurred image in the result, 0 to skip it. */
  bloom: number;
}

/** Last step of the frame: bloom, exposure, AgX tone mapping, sRGB and dithering. */
export class Display {
  private readonly bloom: Bloom;
  private readonly pipeline: GPURenderPipeline;
  private readonly sampler: GPUSampler;
  private readonly settings: GPUBuffer;
  private readonly black: GPUTexture;

  constructor(private readonly device: GPUDevice, targetFormat: GPUTextureFormat) {
    this.bloom = new Bloom(device);
    const module = device.createShaderModule({ code: shader('display') });
    const visibility = GPUShaderStage.FRAGMENT;
    const layout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility, buffer: {} },
        // Unfilterable, so the float32 accumulation can be shown directly.
        { binding: 1, visibility, texture: { sampleType: 'unfilterable-float' } },
        { binding: 2, visibility, texture: {} },
        { binding: 3, visibility, sampler: {} },
      ],
    });
    this.pipeline = device.createRenderPipeline({
      layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
      vertex: { module },
      fragment: { module, targets: [{ format: targetFormat }] },
    });
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.settings = uniformBuffer(device, new Float32Array(4));
    this.black = device.createTexture({ size: [1, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING });
  }

  /** `target` may be larger than `source`: it is then upscaled. */
  encode(
    encoder: GPUCommandEncoder,
    source: GPUTexture,
    target: GPUTextureView,
    { exposure, bloom }: DisplaySettings,
    timestamps?: { bloom?: GPUComputePassTimestampWrites; display?: GPURenderPassTimestampWrites },
  ): void {
    this.device.queue.writeBuffer(this.settings, 0, new Float32Array([2 ** exposure, bloom]));
    let glow = this.black;
    if (bloom > 0) {
      const pass = encoder.beginComputePass({ timestampWrites: timestamps?.bloom });
      glow = this.bloom.encode(pass, source);
      pass.end();
    }
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store' }],
      timestampWrites: timestamps?.display,
    });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, this.device.createBindGroup({
      layout: this.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.settings } },
        { binding: 1, resource: source.createView() },
        { binding: 2, resource: glow.createView() },
        { binding: 3, resource: this.sampler },
      ],
    }));
    pass.draw(3);
    pass.end();
  }

  destroy(): void {
    this.bloom.destroy();
    this.settings.destroy();
    this.black.destroy();
  }
}
