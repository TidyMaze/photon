import { buildBvh } from '../bvh/build';
import { buildLights } from '../light/emitters';
import { prepareEnvironment } from '../light/environment';
import { packScene } from '../scene/pack';
import type { EnvironmentDesc, ImageSource, SceneData } from '../types';
import { createProgram, createTexture, draw, type GlContext, type Program, type Texture } from './context';

export interface GlScene {
  /** Sampler uniforms of the path tracer. */
  inputs: Record<string, Texture>;
  values: Record<string, number | ArrayLike<number>>;
  setEnvironment(desc: EnvironmentDesc): Promise<void>;
  destroy(): void;
}

// `DATA_WIDTH` in bvh.glsl.
const DATA_WIDTH = 2048;
// Above this, phones run out of memory before the extra detail shows.
const MAX_IMAGE = 1024;

export async function createGlScene(context: GlContext, scene: SceneData): Promise<GlScene> {
  const { gl } = context;
  // The BVH builds in its worker while the rest is packed and uploaded here.
  const building = Promise.allSettled([buildBvh(scene.positions, scene.indices), prepareEnvironment(scene.environment)]);
  const inputs: Record<string, Texture> = {};
  const values: GlScene['values'] = {};
  let lampCount = 0;
  let destroyed = false;
  let latest = 0;

  const free = (name: string) => {
    const old = inputs[name];
    if (old) gl.deleteTexture(old.texture);
  };
  const destroy = () => {
    destroyed = true;
    Object.keys(inputs).forEach(free);
  };

  const applyEnvironment = (desc: EnvironmentDesc, env: Awaited<ReturnType<typeof prepareEnvironment>>) => {
    const map = createTexture(context, gl.RGBA16F, env.width, env.height, env.texels);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    let cdf: Texture;
    try {
      // As wide as the map, or its extra row would not fit a card that the map fills.
      cdf = dataTexture(context, gl.RG32UI, env.table, Math.max(DATA_WIDTH, env.width));
    } catch (error) {
      gl.deleteTexture(map.texture);
      throw error;
    }
    free('env_map');
    free('env_cdf');
    inputs.env_map = map;
    inputs.env_cdf = cdf;
    values.env_params = env.params;
    const darkSky = desc.kind === 'constant' && desc.radiance.every((value) => value === 0);
    values.frame_envProbability = lampCount === 0 ? 1 : darkSky ? 0 : 0.5;
  };

  try {
    const packed = packScene(scene);
    const lights = new Uint32Array(buildLights(scene));
    lampCount = lights[0]!;
    const blit = scene.colorImages.concat(scene.dataImages).length > 0 ? await createProgram(context, BLIT) : undefined;
    inputs.pathtrace_colour = imageArray(context, scene.colorImages, gl.SRGB8_ALPHA8, blit);
    inputs.pathtrace_data = imageArray(context, scene.dataImages, gl.RGBA8, blit);
    if (blit) gl.deleteProgram(blit.program);
    const [bvh, environment] = await building;
    if (bvh.status === 'rejected') throw bvh.reason;
    if (environment.status === 'rejected') throw environment.reason;
    const { nodes, triangles } = bvh.value;
    const floats = new Uint32Array(triangles.buffer, triangles.byteOffset, triangles.length);
    const words = {
      bvh_nodes: nodes,
      bvh_triangles: floats,
      pathtrace_triangles: packed.triangles,
      pathtrace_vertices: packed.vertices,
      pathtrace_materials: packed.materials,
      light_list: lights,
    };
    for (const [name, data] of Object.entries(words)) inputs[name] = dataTexture(context, gl.RGBA32UI, data);
    applyEnvironment(scene.environment, environment.value);
  } catch (error) {
    destroy();
    throw error;
  }

  return {
    inputs,
    values,
    async setEnvironment(desc) {
      const call = ++latest;
      const prepared = await prepareEnvironment(desc);
      // A later call, or the end of the scene, overtook this one.
      if (call === latest && !destroyed) applyEnvironment(desc, prepared);
    },
    destroy,
  };
}

/** Words of a storage buffer as a texture, one texel per vec4u or vec2u. */
function dataTexture(context: GlContext, format: GLenum, words: Uint32Array, width = DATA_WIDTH): Texture {
  const channels = format === context.gl.RG32UI ? 2 : 4;
  const height = Math.max(1, Math.ceil(words.length / channels / width));
  let data = words;
  if (words.length !== width * height * channels) {
    data = new Uint32Array(width * height * channels);
    data.set(words);
  }
  return createTexture(context, format, width, height, data);
}

const BLIT = `uniform sampler2D source;
uniform float size;
out vec4 color;
void main() {
  color = textureLod(source, gl_FragCoord.xy / size, 0.0);
}`;

/** One array layer per image, common power-of-two size, full mip chain. Row 0 of an image is v = 0. */
function imageArray(context: GlContext, images: ImageSource[], format: GLenum, blit: Program | undefined): Texture {
  const { gl } = context;
  const limit = gl.getParameter(gl.MAX_ARRAY_TEXTURE_LAYERS) as number;
  if (images.length > limit) {
    throw new Error(`it has too many textures (${images.length}, this graphics card takes ${limit})`);
  }
  const largest = images.reduce((max, image) => Math.max(max, image.width, image.height), 1);
  const size = Math.min(MAX_IMAGE, 2 ** Math.ceil(Math.log2(largest)));

  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
  const texture = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, texture);
  gl.texStorage3D(gl.TEXTURE_2D_ARRAY, Math.log2(size) + 1, format, size, size, Math.max(1, images.length));
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_S, gl.REPEAT);
  gl.texParameteri(gl.TEXTURE_2D_ARRAY, gl.TEXTURE_WRAP_T, gl.REPEAT);

  images.forEach((image, layer) => {
    gl.bindTexture(gl.TEXTURE_2D_ARRAY, texture);
    // Both take the same trailing arguments: the types of the DOM want them apart.
    const pixels = ('data' in image ? image.data : image) as ArrayBufferView;
    if (image.width === size && image.height === size) {
      gl.texSubImage3D(gl.TEXTURE_2D_ARRAY, 0, 0, 0, layer, size, size, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    } else {
      resize(context, blit!, texture, layer, size, image, format);
    }
  });
  gl.bindTexture(gl.TEXTURE_2D_ARRAY, texture);
  gl.generateMipmap(gl.TEXTURE_2D_ARRAY);
  return { texture, target: gl.TEXTURE_2D_ARRAY, width: size, height: size };
}

/** Draws an image of another size into its layer. */
function resize(
  context: GlContext,
  blit: Program,
  array: WebGLTexture,
  layer: number,
  size: number,
  image: ImageSource,
  format: GLenum,
): void {
  const { gl } = context;
  const source = createTexture(context, format, image.width, image.height);
  gl.texSubImage2D(
    gl.TEXTURE_2D, 0, 0, 0, image.width, image.height, gl.RGBA, gl.UNSIGNED_BYTE,
    ('data' in image ? image.data : image) as ArrayBufferView,
  );
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  const framebuffer = gl.createFramebuffer()!;
  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  gl.framebufferTextureLayer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, array, 0, layer);
  draw(context, blit, { framebuffer, width: size, height: size, textures: [], destroy() {} }, { source }, { size });
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.deleteFramebuffer(framebuffer);
  gl.deleteTexture(source.texture);
}
