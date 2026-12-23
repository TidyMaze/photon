import { expect, test } from '@playwright/test';
import type { EnvironmentDesc } from '../src/types';

// 4 x 2 flat scanlines, one bright texel.
const hdr = Buffer.concat([
  Buffer.from('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 4\n'),
  Buffer.from([200, 180, 160, 145, ...Array.from({ length: 7 }, () => [128, 128, 128, 128]).flat()]),
]);

const environments: Record<string, EnvironmentDesc> = {
  constant: { kind: 'constant', radiance: [1, 1, 1] },
  sky: { kind: 'sky', sunElevation: 0.5, sunAzimuth: 1, turbidity: 3, intensity: 1 },
  hdr: { kind: 'hdr', url: '/test.hdr', rotation: 1, intensity: 1 },
};

for (const [name, desc] of Object.entries(environments)) {
  test(`Chrome creates and samples the ${name} environment`, async ({ page }) => {
    await page.route('**/test.hdr', (route) => route.fulfill({ body: hdr, contentType: 'application/octet-stream' }));
    await page.goto('/');
    const result = await page.evaluate(async (environment) => {
      const { shader } = (await import('/src/shaders/compose.ts' as string)) as typeof import('../src/shaders/compose');
      const { createEnvironment } = (await import('/src/light/environment.ts' as string)) as typeof import('../src/light/environment');
      const adapter = await navigator.gpu.requestAdapter();
      const device = await adapter!.requestDevice();
      device.pushErrorScope('validation');
      const env = await createEnvironment(device, environment);
      const code = `${shader('env')}
        @group(3) @binding(0) var<storage, read_write> out: vec4f;
        @compute @workgroup_size(1) fn main() {
          let s = env_sample(vec3f(0.3, 0.6, 0.99));
          out = vec4f(s.radiance, s.pdf);
        }`;
      const module = device.createShaderModule({ code });
      const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module } });
      const output = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const readback = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const group = (index: number, entries: GPUBindGroupEntry[]) =>
        device.createBindGroup({ layout: pipeline.getBindGroupLayout(index), entries });
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group(0, Object.entries(env.resources).map(([binding, resource]) => ({ binding: Number(binding), resource }))));
      pass.setBindGroup(3, group(3, [{ binding: 0, resource: { buffer: output } }]));
      pass.dispatchWorkgroups(1);
      pass.end();
      encoder.copyBufferToBuffer(output, 0, readback, 0, 16);
      device.queue.submit([encoder.finish()]);
      const error = await device.popErrorScope();
      await readback.mapAsync(GPUMapMode.READ);
      const values = Array.from(new Float32Array(readback.getMappedRange()));
      env.destroy();
      return { error: error?.message ?? null, values };
    }, desc);
    expect(result.error).toBeNull();
    expect(result.values.every(Number.isFinite)).toBe(true);
    expect(result.values[3]).toBeGreaterThan(0);
  });
}
