/** How a shader sees a binding. Textures are only read with textureLoad, so float32 inputs are accepted too. */
export type Binding = 'uniform' | 'storage' | 'read-only-storage' | 'float' | 'uint' | GPUTextureFormat;

export function computePipeline(device: GPUDevice, code: string, bindings: Binding[]) {
  const layout = device.createBindGroupLayout({
    entries: bindings.map((binding, index) => {
      const entry = { binding: index, visibility: GPUShaderStage.COMPUTE };
      if (binding === 'uniform' || binding === 'storage' || binding === 'read-only-storage') {
        return { ...entry, buffer: { type: binding } };
      }
      if (binding === 'float') return { ...entry, texture: { sampleType: 'unfilterable-float' as const } };
      if (binding === 'uint') return { ...entry, texture: { sampleType: 'uint' as const } };
      return { ...entry, storageTexture: { format: binding } };
    }),
  });
  const pipeline = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    compute: { module: device.createShaderModule({ code }) },
  });
  const bind = (resources: (GPUTexture | GPUBuffer)[]) =>
    device.createBindGroup({
      layout,
      entries: resources.map((resource, binding) => ({
        binding,
        resource: resource instanceof GPUBuffer ? { buffer: resource } : resource.createView(),
      })),
    });
  return { pipeline, bind };
}

export function storageTexture(device: GPUDevice, width: number, height: number, format: GPUTextureFormat): GPUTexture {
  const usage = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC;
  return device.createTexture({ size: [width, height], format, usage });
}

export function uniformBuffer(device: GPUDevice, data: Float32Array | Uint32Array): GPUBuffer {
  const buffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buffer, 0, data.buffer, data.byteOffset, data.byteLength);
  return buffer;
}
