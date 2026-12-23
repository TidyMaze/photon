import { create, globals } from 'webgpu';

Object.assign(globalThis, globals);

// Dawn stops the process when its instance is collected while a device is alive.
const instance = create([]);
let devicePromise: Promise<GPUDevice> | undefined;

/** The one GPU device shared by the tests of a file. */
export function gpuDevice(): Promise<GPUDevice> {
  devicePromise ??= openDevice();
  return devicePromise;
}

async function openDevice(): Promise<GPUDevice> {
  const adapter = await instance.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No WebGPU adapter: these tests need a real GPU');
  const wanted: GPUFeatureName[] = ['timestamp-query', 'subgroups', 'shader-f16', 'float32-filterable'];
  const device = await adapter.requestDevice({
    requiredFeatures: wanted.filter((feature) => adapter.features.has(feature)),
    requiredLimits: {
      maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
  return device;
}

export interface ComputeRun {
  /** WGSL with an entry point `main` that writes `@group(3) @binding(0) var<storage, read_write> out`. */
  code: string;
  /** Size of `out` in bytes. */
  outputBytes: number;
  workgroups: [number, number?, number?];
  /** Resources of groups 0 to 2, by group then binding. */
  resources?: Record<number, Record<number, GPUBindingResource>>;
}

/** Runs one compute shader and returns the bytes it wrote. Throws on any validation error. */
export async function compute({ code, outputBytes, workgroups, resources = {} }: ComputeRun): Promise<ArrayBuffer> {
  const device = await gpuDevice();
  device.pushErrorScope('validation');
  const module = device.createShaderModule({ code });
  const errors = (await module.getCompilationInfo()).messages.filter((message) => message.type === 'error');
  if (errors.length > 0) {
    await device.popErrorScope();
    throw new Error(errors.map((error) => describeError(code, error)).join('\n'));
  }
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module } });
  const output = device.createBuffer({ size: outputBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const readback = device.createBuffer({ size: outputBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  for (const [group, bindings] of Object.entries({ ...resources, 3: { 0: { buffer: output } } })) {
    const entries = Object.entries(bindings).map(([binding, resource]) => ({ binding: Number(binding), resource }));
    pass.setBindGroup(Number(group), device.createBindGroup({ layout: pipeline.getBindGroupLayout(Number(group)), entries }));
  }
  pass.dispatchWorkgroups(...workgroups);
  pass.end();
  encoder.copyBufferToBuffer(output, 0, readback, 0, outputBytes);
  device.queue.submit([encoder.finish()]);

  const error = await device.popErrorScope();
  if (error) throw new Error(error.message);
  await readback.mapAsync(GPUMapMode.READ);
  const bytes = readback.getMappedRange().slice(0);
  output.destroy();
  readback.destroy();
  return bytes;
}

function describeError(code: string, error: GPUCompilationMessage): string {
  return `${error.lineNum}:${error.linePos} ${error.message}\n    ${code.split('\n')[error.lineNum - 1] ?? ''}`;
}

/** Uploads data as a read-only storage buffer (or another usage). */
export async function gpuBuffer(data: ArrayBufferView, usage: GPUBufferUsageFlags = GPUBufferUsage.STORAGE): Promise<GPUBuffer> {
  const device = await gpuDevice();
  const buffer = device.createBuffer({ size: Math.ceil(data.byteLength / 16) * 16, usage: usage | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
  return buffer;
}
