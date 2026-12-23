/** What every pass of the WebGL2 renderer shares: context, programs, textures and render targets. */
export interface GlContext {
  gl: WebGL2RenderingContext;
  /** For a mean over many samples: RGBA32F, or RGBA16F on a GPU that cannot draw to it. */
  meanFormat: GLenum;
  /** For a distance: RG32F or RG16F. */
  distanceFormat: GLenum;
}

export interface Texture {
  texture: WebGLTexture;
  /** TEXTURE_2D or TEXTURE_2D_ARRAY. */
  target: GLenum;
  width: number;
  height: number;
}

/** Off screen, row 0 is the top of the image. Only the pass that draws to the canvas turns it over. */
export interface Target {
  framebuffer: WebGLFramebuffer;
  width: number;
  height: number;
  /** By `layout(location = i)`. */
  textures: Texture[];
  destroy(): void;
}

export interface Program {
  program: WebGLProgram;
  uniforms: Map<string, { location: WebGLUniformLocation; type: GLenum; unit: number }>;
}

const VERTEX = `#version 300 es
void main() {
  gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0);
}`;

const HEADER = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
precision highp sampler2DArray;
precision highp usampler2D;
`;

export function createGl(canvas: HTMLCanvasElement): GlContext {
  const gl = canvas.getContext('webgl2', {
    alpha: false,
    antialias: false,
    depth: false,
    powerPreference: 'high-performance',
  });
  if (!gl) throw new Error('no WebGL2');
  const full = gl.getExtension('EXT_color_buffer_float') !== null;
  if (!full && !gl.getExtension('EXT_color_buffer_half_float')) throw new Error('WebGL2 cannot draw to float textures here');
  return { gl, meanFormat: full ? gl.RGBA32F : gl.RGBA16F, distanceFormat: full ? gl.RG32F : gl.RG16F };
}

/** Compiles a fragment shader drawn over the whole target. The page stays responsive where the browser allows it. */
export async function createProgram({ gl }: GlContext, fragment: string): Promise<Program> {
  const program = gl.createProgram()!;
  const shaders = [VERTEX, HEADER + fragment].map((source, i) => {
    const shader = gl.createShader(i === 0 ? gl.VERTEX_SHADER : gl.FRAGMENT_SHADER)!;
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    gl.attachShader(program, shader);
    return shader;
  });
  gl.linkProgram(program);
  const parallel = gl.getExtension('KHR_parallel_shader_compile');
  while (parallel && !gl.isContextLost() && !gl.getProgramParameter(program, parallel.COMPLETION_STATUS_KHR)) {
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const reasons = [...shaders.map((shader) => gl.getShaderInfoLog(shader)), gl.getProgramInfoLog(program)];
    throw new Error(`Shader: ${reasons.filter(Boolean).join('\n') || 'context lost'}`);
  }
  shaders.forEach((shader) => gl.deleteShader(shader));

  const uniforms: Program['uniforms'] = new Map();
  let unit = 0;
  for (let i = 0; i < gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS); i++) {
    const { name, type } = gl.getActiveUniform(program, i)!;
    const sampler = type === gl.SAMPLER_2D || type === gl.SAMPLER_2D_ARRAY || type === gl.UNSIGNED_INT_SAMPLER_2D;
    const location = gl.getUniformLocation(program, name)!;
    uniforms.set(name.replace('[0]', ''), { location, type, unit: sampler ? unit++ : -1 });
  }
  return { program, uniforms };
}

/** Client format and type of the internal formats this renderer uses. */
function clientFormat(gl: WebGL2RenderingContext, format: GLenum): [GLenum, GLenum] {
  switch (format) {
    case gl.RGBA32UI:
      return [gl.RGBA_INTEGER, gl.UNSIGNED_INT];
    case gl.RG32UI:
      return [gl.RG_INTEGER, gl.UNSIGNED_INT];
    case gl.RGBA32F:
      return [gl.RGBA, gl.FLOAT];
    case gl.RG32F:
      return [gl.RG, gl.FLOAT];
    case gl.RGBA16F:
      return [gl.RGBA, gl.HALF_FLOAT];
    case gl.RG16F:
      return [gl.RG, gl.HALF_FLOAT];
    default:
      return [gl.RGBA, gl.UNSIGNED_BYTE];
  }
}

/** One level, read with texelFetch unless the caller sets a linear filter. */
export function createTexture(
  { gl }: GlContext,
  format: GLenum,
  width: number,
  height: number,
  data: ArrayBufferView | null = null,
): Texture {
  const limit = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
  if (Math.max(width, height) > limit) throw new Error(`a ${width} x ${height} texture, this graphics card takes ${limit}`);
  const texture = gl.createTexture()!;
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texStorage2D(gl.TEXTURE_2D, 1, format, width, height);
  if (data) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, ...clientFormat(gl, format), data);
  for (const [name, value] of [
    [gl.TEXTURE_MIN_FILTER, gl.NEAREST],
    [gl.TEXTURE_MAG_FILTER, gl.NEAREST],
    [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE],
    [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
  ] as const) {
    gl.texParameteri(gl.TEXTURE_2D, name, value);
  }
  return { texture, target: gl.TEXTURE_2D, width, height };
}

export function createTarget(context: GlContext, width: number, height: number, formats: GLenum[]): Target {
  const { gl } = context;
  const framebuffer = gl.createFramebuffer()!;
  const textures = formats.map((format) => createTexture(context, format, width, height));
  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  const attachments = textures.map(({ texture }, i) => {
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, texture, 0);
    return gl.COLOR_ATTACHMENT0 + i;
  });
  gl.drawBuffers(attachments);
  const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
  const destroy = () => {
    gl.deleteFramebuffer(framebuffer);
    textures.forEach(({ texture }) => gl.deleteTexture(texture));
  };
  if (status !== gl.FRAMEBUFFER_COMPLETE && !gl.isContextLost()) {
    destroy();
    throw new Error(`incomplete render target (${status})`);
  }
  return { framebuffer, width, height, textures, destroy };
}

/**
 * Runs `program` over a target, or over the canvas when it is null. `rows` limits it to a band of the image, so that
 * one draw stays short. Every active uniform must be given.
 */
export function draw(
  { gl }: GlContext,
  { program, uniforms }: Program,
  target: Target | null,
  textures: Record<string, Texture>,
  values: Record<string, number | ArrayLike<number>>,
  rows?: { first: number; count: number },
): void {
  gl.useProgram(program);
  for (const [name, { location, type, unit }] of uniforms) {
    if (unit >= 0) {
      const input = textures[name];
      if (!input) throw new Error(`no texture for the uniform "${name}"`);
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(input.target, input.texture);
      gl.uniform1i(location, unit);
      continue;
    }
    const value = values[name];
    if (value === undefined) throw new Error(`no value for the uniform "${name}"`);
    setUniform(gl, location, type, typeof value === 'number' ? [value] : Array.from(value));
  }
  const width = target?.width ?? gl.drawingBufferWidth;
  const height = target?.height ?? gl.drawingBufferHeight;
  gl.bindFramebuffer(gl.FRAMEBUFFER, target?.framebuffer ?? null);
  gl.viewport(0, 0, width, height);
  if (rows) {
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(0, rows.first, width, rows.count);
  }
  gl.drawArrays(gl.TRIANGLES, 0, 3);
  gl.disable(gl.SCISSOR_TEST);
}

function setUniform(gl: WebGL2RenderingContext, location: WebGLUniformLocation, type: GLenum, value: number[]): void {
  switch (type) {
    case gl.FLOAT:
      return gl.uniform1fv(location, value);
    case gl.FLOAT_VEC2:
      return gl.uniform2fv(location, value);
    case gl.FLOAT_VEC3:
      return gl.uniform3fv(location, value);
    case gl.FLOAT_VEC4:
      return gl.uniform4fv(location, value);
    case gl.INT:
      return gl.uniform1iv(location, value);
    case gl.INT_VEC2:
      return gl.uniform2iv(location, value);
    case gl.UNSIGNED_INT:
      return gl.uniform1uiv(location, value);
    default:
      throw new Error(`uniform type ${type} is not handled`);
  }
}
