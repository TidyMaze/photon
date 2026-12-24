import { shader } from '../shaders/compose';
import { storageTexture, uniformBuffer } from './pipeline';

/**
 * A denoiser is biased with little noise, the mean is unbiased with a noise that its samples tell: the denoised picture
 * goes back towards the mean where their gap is more than that noise.
 */
export class Unbias {
  private readonly rows: GPUComputePipeline;
  private readonly columns: GPUComputePipeline;
  private readonly samples: GPUBuffer;
  private sums?: GPUTexture;

  constructor(private readonly device: GPUDevice) {
    const module = device.createShaderModule({ code: shader('unbias') });
    const pipeline = (entryPoint: string) => device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint } });
    this.rows = pipeline('rows');
    this.columns = pipeline('columns');
    this.samples = uniformBuffer(device, new Float32Array(4));
  }

  /** `picture`: the mean, the mean squared luminance of its `samples` in alpha. */
  encode(encoder: GPUCommandEncoder, denoised: GPUTexture, picture: GPUTexture, samples: number, output: GPUTexture): GPUTexture {
    const { width, height } = output;
    if (this.sums?.width !== width || this.sums.height !== height) {
      this.sums?.destroy();
      this.sums = storageTexture(this.device, width, height, 'rgba16float');
    }
    this.device.queue.writeBuffer(this.samples, 0, new Float32Array([samples]));
    const pass = encoder.beginComputePass();
    const run = (pipeline: GPUComputePipeline, resources: Record<number, GPUTexture | GPUBuffer>) => {
      const entries = Object.entries(resources).map(([binding, resource]) => ({
        binding: Number(binding),
        resource: resource instanceof GPUBuffer ? { buffer: resource } : resource.createView(),
      }));
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, this.device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }));
      pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
    };
    run(this.rows, { 0: this.samples, 1: denoised, 2: picture, 3: this.sums });
    run(this.columns, { 1: denoised, 2: picture, 4: this.sums, 5: output });
    pass.end();
    return output;
  }

  destroy(): void {
    this.sums?.destroy();
    this.samples.destroy();
  }
}
