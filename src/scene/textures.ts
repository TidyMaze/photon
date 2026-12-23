import type { ImageSource } from '../types';

const MAX_SIZE = 2048;

const BLIT = /* wgsl */ `
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var bilinear: sampler;

struct Varyings {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
}

@vertex fn vertex(@builtin(vertex_index) i: u32) -> Varyings {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return Varyings(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}

@fragment fn fragment(input: Varyings) -> @location(0) vec4f {
  return textureSampleLevel(source, bilinear, input.uv, 0.0);
}`;

/** One 2d-array layer per image, common power-of-two size, full mip chain. Bind it with a '2d-array' view. */
export function uploadTextures(
  device: GPUDevice,
  images: ImageSource[],
  format: 'rgba8unorm-srgb' | 'rgba8unorm',
): GPUTexture {
  const limit = device.limits.maxTextureArrayLayers;
  if (images.length > limit) {
    throw new Error(`it has too many textures (${images.length}, this graphics card takes ${limit})`);
  }
  const size = commonSize(images);
  const texture = device.createTexture({
    size: [size, size, Math.max(1, images.length)],
    format,
    mipLevelCount: Math.log2(size) + 1,
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.RENDER_ATTACHMENT |
      GPUTextureUsage.COPY_SRC |
      GPUTextureUsage.COPY_DST,
  });
  const blit = createBlit(device, format);
  images.forEach((image, layer) => {
    const source = uploadSource(device, image, format);
    blit(source.createView(), layerView(texture, 0, layer));
    for (let level = 1; level < texture.mipLevelCount; level++) {
      blit(layerView(texture, level - 1, layer), layerView(texture, level, layer));
    }
    source.destroy();
  });
  return texture;
}

function commonSize(images: ImageSource[]): number {
  const largest = images.reduce((max, image) => Math.max(max, image.width, image.height), 1);
  return Math.min(MAX_SIZE, 2 ** Math.ceil(Math.log2(largest)));
}

function layerView(texture: GPUTexture, level: number, layer: number): GPUTextureView {
  return texture.createView({
    dimension: '2d',
    baseMipLevel: level,
    mipLevelCount: 1,
    baseArrayLayer: layer,
    arrayLayerCount: 1,
  });
}

function uploadSource(device: GPUDevice, image: ImageSource, format: GPUTextureFormat): GPUTexture {
  const size = [image.width, image.height];
  const texture = device.createTexture({
    size,
    format,
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  if ('data' in image) {
    device.queue.writeTexture({ texture }, image.data as Uint8Array<ArrayBuffer>, { bytesPerRow: image.width * 4 }, size);
  } else {
    device.queue.copyExternalImageToTexture({ source: image }, { texture }, size);
  }
  return texture;
}

// shortcut: one bilinear tap, so an image more than twice the layer size aliases; only above 4096.
function createBlit(device: GPUDevice, format: GPUTextureFormat) {
  const module = device.createShaderModule({ code: BLIT });
  const pipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module },
    fragment: { module, targets: [{ format }] },
  });
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
  return (source: GPUTextureView, target: GPUTextureView): void => {
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: source },
        { binding: 1, resource: sampler },
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: target, loadOp: 'clear', storeOp: 'store' }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);
  };
}
