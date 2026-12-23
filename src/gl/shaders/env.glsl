//!use common
//!use bvh

// `EnvParams` of env.wgsl: sun direction and squared chord of its radius, sun radiance and probability,
// then the turns of the map about +Y, its intensity and what turns the alpha of a texel into a pdf.
uniform vec4 env_params[3];
uniform sampler2D env_map;
uniform highp usampler2D env_alias;

vec2 env_uv(vec3 d) {
  vec2 uv = dir_to_equirect(d);
  return vec2(fract(uv.x - env_params[2].x), uv.y);
}

// The chord keeps its precision where the cosine of such a small angle does not.
bool env_in_sun(vec3 d) {
  vec3 offset = d - env_params[0].xyz;
  return dot(offset, offset) < env_params[0].w;
}

vec3 env_radiance(vec3 d) {
  vec3 sky = textureLod(env_map, env_uv(d), 0.0).rgb * env_params[2].y;
  return sky + (env_in_sun(d) ? env_params[1].xyz : vec3(0.0));
}

float env_pdf(vec3 d) {
  uvec2 size = uvec2(textureSize(env_map, 0));
  uvec2 texel = min(uvec2(env_uv(d) * vec2(size)), size - 1u);
  float sky = texelFetch(env_map, ivec2(texel), 0).a * env_params[2].z;
  float sun = env_in_sun(d) ? 1.0 / (PI * env_params[0].w) : 0.0;
  return mix(sky, sun, env_params[1].w);
}

vec3 env_sample_sun(vec2 u) {
  // 1 - cos(angle), kept just inside the rim so rounding cannot leave the disk.
  float drop = u.x * 0.4999 * env_params[0].w;
  float radial = sqrt(drop * (2.0 - drop));
  float phi = 2.0 * PI * u.y;
  return frame_from_normal(env_params[0].xyz) * vec3(radial * cos(phi), radial * sin(phi), 1.0 - drop);
}

// u.xy pick a texel and a place inside it, coin accepts the texel or takes its alias.
vec3 env_sample_map(vec2 u, float coin) {
  uvec2 size = uvec2(textureSize(env_map, 0));
  vec2 scaled = u * vec2(size);
  uvec2 cell = min(uvec2(scaled), size - 1u);
  vec2 jitter = fract(scaled);
  uint index = cell.y * size.x + cell.x;
  uvec2 entry = data_texel(env_alias, index).xy;
  if (coin >= uintBitsToFloat(entry.x)) {
    index = entry.y;
  }
  vec2 texel = vec2(float(index % size.x), float(index / size.x));
  // Uniform in solid angle: uniform in cos(theta) between the edges of the row.
  vec2 edges = cos(PI * vec2(texel.y, texel.y + 1.0) / float(size.y));
  float theta = acos(clamp(mix(edges.x, edges.y, jitter.y), -1.0, 1.0));
  return equirect_to_dir(vec2((texel.x + jitter.x) / float(size.x) + env_params[2].x, theta * INV_PI));
}

EnvSample env_sample(vec3 u) {
  float split = env_params[1].w;
  vec3 dir = u.z < split ? env_sample_sun(u.xy) : env_sample_map(u.xy, (u.z - split) / (1.0 - split));
  return EnvSample(dir, env_pdf(dir), env_radiance(dir));
}
