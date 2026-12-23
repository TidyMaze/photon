// Upscale, bloom, exposure, AgX, sRGB and dithering.
struct DisplaySettings {
  // Linear factor, 2 ^ stops.
  exposure: f32,
  bloom: f32,
}

@group(0) @binding(0) var<uniform> display_settings: DisplaySettings;
@group(0) @binding(1) var display_source: texture_2d<f32>;
@group(0) @binding(2) var display_glow: texture_2d<f32>;
@group(0) @binding(3) var display_sampler: sampler;

struct DisplayVertex {
  @builtin(position) position: vec4f,
  @location(0) uv: vec2f,
}

// One triangle covering the target, uv (0, 0) at the top left.
@vertex
fn vertex(@builtin(vertex_index) i: u32) -> DisplayVertex {
  let corner = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return DisplayVertex(vec4f(corner * 2.0 - 1.0, 0.0, 1.0), vec2f(corner.x, 1.0 - corner.y));
}

fn display_load(p: vec2i) -> vec3f {
  let value = textureLoad(display_source, clamp(p, vec2i(0), vec2i(textureDimensions(display_source)) - 1), 0).rgb;
  let finite = (bitcast<vec3u>(value) & vec3u(0x7f800000u)) != vec3u(0x7f800000u);
  return select(vec3f(0.0), max(value, vec3f(0.0)), finite);
}

fn display_cubic(t: f32) -> vec4f {
  return 0.5 * vec4f(
    t * (-1.0 + t * (2.0 - t)),
    2.0 + t * t * (-5.0 + 3.0 * t),
    t * (1.0 + t * (4.0 - 3.0 * t)),
    t * t * (t - 1.0),
  );
}

// Catmull-Rom. At equal sizes it returns the texel itself.
fn display_upscale(uv: vec2f) -> vec3f {
  let at = uv * vec2f(textureDimensions(display_source)) - 0.5;
  let base = vec2i(floor(at));
  if (all(abs(at - round(at)) < vec2f(0.001))) {
    return display_load(vec2i(round(at)));
  }
  let wx = display_cubic(fract(at.x));
  let wy = display_cubic(fract(at.y));
  var sum = vec3f(0.0);
  for (var y = 0; y < 4; y++) {
    for (var x = 0; x < 4; x++) {
      sum += wx[x] * wy[y] * display_load(base + vec2i(x, y) - 1);
    }
  }
  return max(sum, vec3f(0.0));
}

// AgX by Troy Sobotka, minimal form by Benjamin Wrensch. Returns linear Rec.709.
fn display_agx(color: vec3f) -> vec3f {
  let inset = mat3x3f(
    0.842479062253094, 0.0423282422610123, 0.0423756549057051,
    0.0784335999999992, 0.878468636469772, 0.0784336,
    0.0792237451477643, 0.0791661274605434, 0.879142973793104,
  );
  let outset = mat3x3f(
    1.19687900512017, -0.0528968517574562, -0.0529716355144438,
    -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
    -0.0990297440797205, -0.0989611768448433, 1.15107367264116,
  );
  let stops = log2(max(inset * color, vec3f(1e-10)));
  let x = clamp((stops + 12.47393) / 16.5, vec3f(0.0), vec3f(1.0));
  let x2 = x * x;
  let x4 = x2 * x2;
  let curved = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
  return pow(max(outset * curved, vec3f(0.0)), vec3f(2.2));
}

fn display_srgb(linear: vec3f) -> vec3f {
  let curve = 1.055 * pow(linear, vec3f(1.0 / 2.4)) - 0.055;
  return select(curve, 12.92 * linear, linear <= vec3f(0.0031308));
}

// Triangular noise of one 8-bit step, the same on the three channels.
fn display_dither(p: vec2u) -> f32 {
  var h = p.x * 1664525u + p.y * 1013904223u;
  h = (h ^ (h >> 16u)) * 0x7feb352du;
  h = (h ^ (h >> 15u)) * 0x846ca68bu;
  h = h ^ (h >> 16u);
  return (f32(h & 0xffffu) - f32(h >> 16u)) / (65536.0 * 255.0);
}

@fragment
fn fragment(in: DisplayVertex) -> @location(0) vec4f {
  let uv = in.uv;
  let glow = textureSampleLevel(display_glow, display_sampler, uv, 0.0).rgb;
  let hdr = mix(display_upscale(uv), glow, display_settings.bloom) * display_settings.exposure;
  let encoded = display_srgb(clamp(display_agx(hdr), vec3f(0.0), vec3f(1.0)));
  return vec4f(encoded + display_dither(vec2u(in.position.xy)), 1.0);
}
