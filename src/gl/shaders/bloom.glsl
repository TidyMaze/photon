// Down and up sampling chain. Both kernels keep the mean of the image.
uniform int bloom_up;
uniform sampler2D bloom_source;
uniform sampler2D bloom_wide;
layout(location = 0) out vec4 out_color;

// How much of each coarser level reaches the finer one.
const float BLOOM_SPREAD = 0.6;

vec3 bloom_load(sampler2D t, ivec2 p) {
  vec3 value = texelFetch(t, clamp(p, ivec2(0), textureSize(t, 0) - 1), 0).rgb;
  bool finite = all(notEqual(floatBitsToUint(value) & 0x7f800000u, uvec3(0x7f800000u)));
  return finite ? max(value, vec3(0.0)) : vec3(0.0);
}

// Separable [1 3 3 1] / 8 around the 2 x 2 block under the output texel.
vec3 down(ivec2 id) {
  ivec2 p = id * 2 - 1;
  vec4 weights = vec4(0.125, 0.375, 0.375, 0.125);
  vec3 sum = vec3(0.0);
  for (int y = 0; y < 4; y++) {
    for (int x = 0; x < 4; x++) {
      sum += weights[x] * weights[y] * bloom_load(bloom_source, p + ivec2(x, y));
    }
  }
  return sum;
}

// Blends this level with a bilinear reading of the next, half as large.
vec3 up(ivec2 id) {
  vec2 at = (vec2(id) + 0.5) * 0.5 - 0.5;
  ivec2 base = ivec2(floor(at));
  vec2 f = at - floor(at);
  vec3 top = mix(bloom_load(bloom_wide, base), bloom_load(bloom_wide, base + ivec2(1, 0)), f.x);
  vec3 bottom = mix(bloom_load(bloom_wide, base + ivec2(0, 1)), bloom_load(bloom_wide, base + ivec2(1, 1)), f.x);
  return mix(bloom_load(bloom_source, id), mix(top, bottom, f.y), BLOOM_SPREAD);
}

void main() {
  ivec2 id = ivec2(gl_FragCoord.xy);
  out_color = vec4(bloom_up == 1 ? up(id) : down(id), 1.0);
}
