// Upscale, bloom, exposure, AgX, sRGB and dithering. The only pass that turns the image over.
// x: linear exposure, y: bloom.
uniform vec2 display_settings;
uniform vec2 display_target;
uniform sampler2D display_source;
uniform sampler2D display_glow;
layout(location = 0) out vec4 out_color;

vec3 display_load(ivec2 p) {
  vec3 value = texelFetch(display_source, clamp(p, ivec2(0), textureSize(display_source, 0) - 1), 0).rgb;
  bool finite = all(notEqual(floatBitsToUint(value) & 0x7f800000u, uvec3(0x7f800000u)));
  return finite ? max(value, vec3(0.0)) : vec3(0.0);
}

vec4 display_cubic(float t) {
  return 0.5 * vec4(
    t * (-1.0 + t * (2.0 - t)),
    2.0 + t * t * (-5.0 + 3.0 * t),
    t * (1.0 + t * (4.0 - 3.0 * t)),
    t * t * (t - 1.0));
}

// Catmull-Rom. At equal sizes it returns the texel itself.
vec3 display_upscale(vec2 uv) {
  vec2 at = uv * vec2(textureSize(display_source, 0)) - 0.5;
  ivec2 base = ivec2(floor(at));
  if (all(lessThan(abs(at - round(at)), vec2(0.001)))) {
    return display_load(ivec2(round(at)));
  }
  vec4 wx = display_cubic(fract(at.x));
  vec4 wy = display_cubic(fract(at.y));
  vec3 sum = vec3(0.0);
  for (int y = 0; y < 4; y++) {
    for (int x = 0; x < 4; x++) {
      sum += wx[x] * wy[y] * display_load(base + ivec2(x, y) - 1);
    }
  }
  return max(sum, vec3(0.0));
}

// AgX by Troy Sobotka, minimal form by Benjamin Wrensch. Returns linear Rec.709.
vec3 display_agx(vec3 color) {
  mat3 inset = mat3(
    0.842479062253094, 0.0423282422610123, 0.0423756549057051,
    0.0784335999999992, 0.878468636469772, 0.0784336,
    0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  mat3 outset = mat3(
    1.19687900512017, -0.0528968517574562, -0.0529716355144438,
    -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
    -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  vec3 stops = log2(max(inset * color, vec3(1e-10)));
  vec3 x = clamp((stops + 12.47393) / 16.5, vec3(0.0), vec3(1.0));
  vec3 x2 = x * x;
  vec3 x4 = x2 * x2;
  vec3 curved = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
  return pow(max(outset * curved, vec3(0.0)), vec3(2.2));
}

vec3 display_srgb(vec3 linear) {
  vec3 curve = 1.055 * pow(linear, vec3(1.0 / 2.4)) - 0.055;
  return mix(curve, 12.92 * linear, lessThanEqual(linear, vec3(0.0031308)));
}

// Triangular noise of one 8-bit step, the same on the three channels.
float display_dither(uvec2 p) {
  uint h = p.x * 1664525u + p.y * 1013904223u;
  h = (h ^ (h >> 16)) * 0x7feb352du;
  h = (h ^ (h >> 15)) * 0x846ca68bu;
  h = h ^ (h >> 16);
  return (float(h & 0xffffu) - float(h >> 16)) / (65536.0 * 255.0);
}

void main() {
  // Pixel from the top left, as WebGPU counts them.
  vec2 pixel = vec2(gl_FragCoord.x, display_target.y - gl_FragCoord.y);
  vec2 uv = pixel / display_target;
  vec3 glow = textureLod(display_glow, uv, 0.0).rgb;
  vec3 hdr = mix(display_upscale(uv), glow, display_settings.y) * display_settings.x;
  vec3 encoded = display_srgb(clamp(display_agx(hdr), vec3(0.0), vec3(1.0)));
  out_color = vec4(encoded + display_dither(uvec2(pixel)), 1.0);
}
