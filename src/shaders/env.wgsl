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
// Cumulated weight of the rows, then of the texels of each row, both normalised. y: where to start looking.
@group(0) @binding(9) var<storage> env_cdf: array<vec2u>;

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

fn env_cumulated(i: u32) -> f32 {
  return bitcast<f32>(env_cdf[i].x);
}

// First of `count` entries above u. Entry k also holds the answer for u = (k - 1) / count, one cell of margin
// for rounding, so the search spans the few entries the cell of u covers.
fn env_search(from_: u32, count: u32, u: f32) -> u32 {
  let cell = min(u32(u * f32(count)), count - 1u);
  var low = env_cdf[from_ + cell].y;
  var high = count - 1u;
  if (cell + 2u < count) {
    high = env_cdf[from_ + cell + 2u].y;
  }
  while (low < high) {
    let middle = (low + high) / 2u;
    if (u < env_cumulated(from_ + middle)) {
      high = middle;
    } else {
      low = middle + 1u;
    }
  }
  return low;
}

// Where u falls inside entry i, so that its strata reach into the texel.
fn env_within(from_: u32, i: u32, u: f32) -> f32 {
  var below = 0.0;
  if (i > 0u) {
    below = env_cumulated(from_ + i - 1u);
  }
  return clamp((u - below) / (env_cumulated(from_ + i) - below), 0.0, 0.999999);
}

// Inversion of the cumulated weights: unlike an alias table it is monotonic, and keeps the sampler's stratification.
fn env_sample_map(u: vec2f) -> vec3f {
  let size = textureDimensions(env_map);
  let row = env_search(0u, size.y, u.y);
  let start = size.y + row * size.x;
  let column = env_search(start, size.x, u.x);
  let jitter = vec2f(env_within(start, column, u.x), env_within(0u, row, u.y));
  let texel = vec2f(f32(column), f32(row));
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
    dir = env_sample_map(u.xy);
  }
  return EnvSample(dir, env_pdf(dir), env_radiance(dir));
}
