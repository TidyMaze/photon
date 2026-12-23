//!use common

struct EnvParams {
  sunDirection: vec3f,
  // Squared chord of the sun angular radius.
  sunChord2: f32,
  sunRadiance: vec3f,
  sunProbability: f32,
  // Rotation of the map about +Y, in full turns.
  turns: f32,
  intensity: f32,
  // Turns the alpha of a texel into its solid angle pdf.
  mapPdfScale: f32,
}

@group(0) @binding(6) var<uniform> env_params: EnvParams;
@group(0) @binding(7) var env_map: texture_2d<f32>;
@group(0) @binding(8) var env_sampler: sampler;
@group(0) @binding(9) var<storage> env_alias: array<vec2u>;

fn env_uv(d: vec3f) -> vec2f {
  let uv = dir_to_equirect(d);
  return vec2f(fract(uv.x - env_params.turns), uv.y);
}

// The chord keeps its precision where the cosine of such a small angle does not.
fn env_in_sun(d: vec3f) -> bool {
  let offset = d - env_params.sunDirection;
  return dot(offset, offset) < env_params.sunChord2;
}

fn env_radiance(d: vec3f) -> vec3f {
  let sky = textureSampleLevel(env_map, env_sampler, env_uv(d), 0.0).rgb * env_params.intensity;
  return sky + select(vec3f(0.0), env_params.sunRadiance, env_in_sun(d));
}

fn env_pdf(d: vec3f) -> f32 {
  let size = textureDimensions(env_map);
  let texel = min(vec2u(env_uv(d) * vec2f(size)), size - 1u);
  let sky = textureLoad(env_map, texel, 0).a * env_params.mapPdfScale;
  let sun = select(0.0, 1.0 / (PI * env_params.sunChord2), env_in_sun(d));
  return mix(sky, sun, env_params.sunProbability);
}

fn env_sample_sun(u: vec2f) -> vec3f {
  // 1 - cos(angle), kept just inside the rim so rounding cannot leave the disk.
  let drop = u.x * 0.4999 * env_params.sunChord2;
  let radial = sqrt(drop * (2.0 - drop));
  let phi = 2.0 * PI * u.y;
  return frame_from_normal(env_params.sunDirection) * vec3f(radial * cos(phi), radial * sin(phi), 1.0 - drop);
}

// u.xy pick a texel and a place inside it, coin accepts the texel or takes its alias.
fn env_sample_map(u: vec2f, coin: f32) -> vec3f {
  let size = textureDimensions(env_map);
  let scaled = u * vec2f(size);
  let cell = min(vec2u(scaled), size - 1u);
  let jitter = fract(scaled);
  var index = cell.y * size.x + cell.x;
  let entry = env_alias[index];
  if (coin >= bitcast<f32>(entry.x)) {
    index = entry.y;
  }
  let texel = vec2f(f32(index % size.x), f32(index / size.x));
  // Uniform in solid angle: uniform in cos(theta) between the edges of the row.
  let edges = cos(PI * vec2f(texel.y, texel.y + 1.0) / f32(size.y));
  let theta = acos(clamp(mix(edges.x, edges.y, jitter.y), -1.0, 1.0));
  return equirect_to_dir(vec2f((texel.x + jitter.x) / f32(size.x) + env_params.turns, theta * INV_PI));
}

fn env_sample(u: vec3f) -> EnvSample {
  let split = env_params.sunProbability;
  var dir: vec3f;
  if (u.z < split) {
    dir = env_sample_sun(u.xy);
  } else {
    dir = env_sample_map(u.xy, (u.z - split) / (1.0 - split));
  }
  return EnvSample(dir, env_pdf(dir), env_radiance(dir));
}
