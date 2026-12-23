//!use common

// Temporal half of SVGF (Schied 2017): demodulate, reject fireflies, blend with the reprojected history.
struct DenoiseFrame {
  camera: Camera,
  previous: Camera,
  historyValid: u32,
}

@group(0) @binding(0) var<uniform> reproject_frame: DenoiseFrame;
@group(0) @binding(1) var reproject_radiance: texture_2d<f32>;
@group(0) @binding(2) var reproject_albedo: texture_2d<f32>;
@group(0) @binding(3) var reproject_normal: texture_2d<f32>;
@group(0) @binding(4) var reproject_depth: texture_2d<f32>;
@group(0) @binding(5) var reproject_history: texture_2d<f32>;
// First and second luminance moments, history length.
@group(0) @binding(6) var reproject_previous_moments: texture_2d<f32>;
// Octahedral normal (2x8 snorm) under the material index, then the distance.
@group(0) @binding(7) var reproject_previous_geometry: texture_2d<u32>;
// Irradiance and its variance.
@group(0) @binding(8) var reproject_color: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var reproject_moments: texture_storage_2d<rgba32float, write>;
@group(0) @binding(10) var reproject_geometry: texture_storage_2d<rg32uint, write>;

const REPROJECT_MIN_ALPHA = 0.05;

// Tested on the bits: the compiler may assume floats are finite.
fn reproject_finite(v: vec3f) -> bool {
  return all((bitcast<vec3u>(v) & vec3u(0x7f800000u)) != vec3u(0x7f800000u));
}

fn reproject_demodulator(p: vec2i) -> vec3f {
  return max(textureLoad(reproject_albedo, p, 0).rgb, vec3f(0.01));
}

fn reproject_oct_encode(n: vec3f) -> vec2f {
  let p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
  let folded = (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
  return select(folded, p, n.z >= 0.0);
}

fn reproject_pack(n: vec3f, material: u32) -> u32 {
  return (pack4x8snorm(vec4f(reproject_oct_encode(n), 0.0, 0.0)) & 0xffffu) | (material << 16u);
}

fn reproject_point(c: Camera, pixel: vec2i, size: vec2i, distance: f32) -> vec3f {
  return c.position + distance * normalize(camera_direction(c, (vec2f(pixel) + 0.5) / vec2f(size)));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(textureDimensions(reproject_radiance));
  let p = vec2i(id.xy);
  if (any(p >= size)) {
    return;
  }
  var radiance = textureLoad(reproject_radiance, p, 0).rgb;
  let depth = textureLoad(reproject_depth, p, 0).xy;
  if (depth.x < 0.0) {
    textureStore(reproject_color, p, vec4f(0.0));
    textureStore(reproject_moments, p, vec4f(0.0));
    textureStore(reproject_geometry, p, vec4u(0u, bitcast<u32>(-1.0), 0u, 0u));
    return;
  }
  let material = u32(depth.y);
  let normalRoughness = textureLoad(reproject_normal, p, 0);
  let normal = normalRoughness.xyz;
  textureStore(reproject_geometry, p, vec4u(reproject_pack(normal, material), bitcast<u32>(depth.x), 0u, 0u));

  // Statistics of the neighbours on the same material.
  var sum = vec3f(0.0);
  var squares = vec3f(0.0);
  var lumSum = 0.0;
  var lumSquares = 0.0;
  var count = 0.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let q = p + vec2i(x, y);
      if ((x == 0 && y == 0) || any(q < vec2i(0)) || any(q >= size)) {
        continue;
      }
      let other = textureLoad(reproject_depth, q, 0).xy;
      let sample = textureLoad(reproject_radiance, q, 0).rgb;
      if (other.x < 0.0 || u32(other.y) != material || !reproject_finite(sample)) {
        continue;
      }
      let value = max(sample, vec3f(0.0)) / reproject_demodulator(q);
      let lum = luminance(value);
      sum += value;
      squares += value * value;
      lumSum += lum;
      lumSquares += lum * lum;
      count += 1.0;
    }
  }
  let inverse = 1.0 / max(count, 1.0);
  let neighbourMean = sum * inverse;
  let lumMean = lumSum * inverse;
  let lumDeviation = sqrt(max(lumSquares * inverse - lumMean * lumMean, 0.0));

  let demodulator = reproject_demodulator(p);
  var irradiance = neighbourMean;
  if (reproject_finite(radiance)) {
    irradiance = max(radiance, vec3f(0.0)) / demodulator;
  }
  // A firefly stands far outside its neighbourhood.
  let limit = lumMean + 4.0 * lumDeviation + 0.05 * lumMean + 0.01;
  let lum = luminance(irradiance);
  // Neighbours that all found no light say nothing about this one.
  if (count > 2.0 && lumSum > 0.0 && lum > limit) {
    irradiance *= limit / lum;
  }

  // Bilinear fetch of the history, each tap checked against this surface.
  var history = vec3f(0.0);
  var moments = vec2f(0.0);
  var length_ = 0.0;
  var weight = 0.0;
  var motion = 0.0;
  if (reproject_frame.historyValid == 1u) {
    let position = reproject_point(reproject_frame.camera, p, size, depth.x);
    let projected = camera_project(reproject_frame.previous, position);
    if (projected.z > 0.0) {
      let at = projected.xy * vec2f(size) - 0.5;
      motion = distance(at, vec2f(p));
      let base = vec2i(floor(at));
      let f = at - floor(at);
      for (var i = 0; i < 4; i++) {
        let offset = vec2i(i & 1, i >> 1);
        let q = base + offset;
        let share = select(1.0 - f.x, f.x, offset.x == 1) * select(1.0 - f.y, f.y, offset.y == 1);
        if (any(q < vec2i(0)) || any(q >= size) || share <= 0.0) {
          continue;
        }
        let geometry = textureLoad(reproject_previous_geometry, q, 0);
        let distance_ = bitcast<f32>(geometry.y);
        if (distance_ < 0.0 || (geometry.x >> 16u) != material) {
          continue;
        }
        let offPlane = abs(dot(reproject_point(reproject_frame.previous, q, size, distance_) - position, normal));
        if (offPlane > 0.01 * depth.x || dot(oct_decode(unpack4x8snorm(geometry.x).xy), normal) < 0.9) {
          continue;
        }
        let previous = textureLoad(reproject_previous_moments, q, 0);
        history += share * textureLoad(reproject_history, q, 0).rgb;
        moments += share * previous.xy;
        length_ += share * previous.z;
        weight += share;
      }
    }
  }

  let current = vec2f(luminance(irradiance), luminance(irradiance) * luminance(irradiance));
  var frames = 1.0;
  var alpha = 1.0;
  if (weight > 0.01) {
    history /= weight;
    moments /= weight;
    frames = min(length_ / weight + 1.0, 255.0);
    alpha = max(1.0 / frames, REPROJECT_MIN_ALPHA);
    // Reflections move differently from their surface: keep a glossy history close to what is there now.
    if (normalRoughness.w < 0.3 && motion > 0.1 && count > 0.0) {
      let total = count + 1.0;
      let middle = (sum + irradiance) / total;
      let spread = sqrt(max((squares + irradiance * irradiance) / total - middle * middle, vec3f(0.0)));
      history = clamp(history, middle - spread, middle + spread);
    }
  }
  let color = mix(history, irradiance, alpha);
  moments = mix(moments, current, alpha);

  var variance = moments.y - moments.x * moments.x;
  if (frames < 4.0) {
    // Too short to tell from time: use the neighbourhood.
    let total = count + 1.0;
    let middle = (lumSum + current.x) / total;
    variance = (lumSquares + current.y) / total - middle * middle;
  }
  // Bounded to what a half float holds: past it, some GPUs store infinity.
  textureStore(reproject_color, p, vec4f(min(color, vec3f(65000.0)), min(max(variance, 0.0) / frames, 65000.0)));
  textureStore(reproject_moments, p, vec4f(moments, frames, 0.0));
}
