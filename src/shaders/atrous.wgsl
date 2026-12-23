//!use common

// One iteration of the edge-avoiding a-trous filter of SVGF (Schied 2017).
struct AtrousPass {
  stride: i32,
  // The last iteration puts the albedo back.
  last: u32,
  diagonal: u32,
}

@group(0) @binding(0) var<uniform> atrous_camera: Camera;
@group(0) @binding(1) var<uniform> atrous_pass: AtrousPass;
@group(0) @binding(2) var atrous_color: texture_2d<f32>;
@group(0) @binding(3) var atrous_geometry: texture_2d<u32>;
@group(0) @binding(4) var atrous_albedo: texture_2d<f32>;
@group(0) @binding(5) var atrous_radiance: texture_2d<f32>;
@group(0) @binding(6) var atrous_output: texture_storage_2d<rgba16float, write>;
// z: history length.
@group(0) @binding(7) var atrous_moments: texture_2d<f32>;

fn atrous_point(pixel: vec2i, size: vec2i, distance: f32) -> vec3f {
  return atrous_camera.position + distance * normalize(camera_direction(atrous_camera, (vec2f(pixel) + 0.5) / vec2f(size)));
}

// Variance is noisy itself: a small cross blur before it drives the luminance stop.
fn atrous_deviation(p: vec2i, size: vec2i, center: f32) -> f32 {
  let edge = size - 1;
  let around = textureLoad(atrous_color, max(p - vec2i(1, 0), vec2i(0)), 0).a
    + textureLoad(atrous_color, min(p + vec2i(1, 0), edge), 0).a
    + textureLoad(atrous_color, max(p - vec2i(0, 1), vec2i(0)), 0).a
    + textureLoad(atrous_color, min(p + vec2i(0, 1), edge), 0).a;
  return sqrt(max(0.5 * center + 0.125 * around, 0.0));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(textureDimensions(atrous_color));
  let p = vec2i(id.xy);
  if (any(p >= size)) {
    return;
  }
  let center = textureLoad(atrous_color, p, 0);
  let geometry = textureLoad(atrous_geometry, p, 0);
  let distance_ = bitcast<f32>(geometry.y);
  if (distance_ < 0.0) {
    var out = center;
    if (atrous_pass.last == 1u) {
      let sky = textureLoad(atrous_radiance, p, 0).rgb;
      let finite = (bitcast<vec3u>(sky) & vec3u(0x7f800000u)) != vec3u(0x7f800000u);
      out = vec4f(select(vec3f(0.0), sky, finite), 1.0);
    }
    textureStore(atrous_output, p, out);
    return;
  }
  let normal = oct_decode(unpack4x8snorm(geometry.x).xy);
  let position = atrous_point(p, size, distance_);
  let lum = luminance(center.rgb);
  // One to three paths cannot tell noise from detail: all three of a neighbourhood are often black.
  let young = textureLoad(atrous_moments, p, 0).z < 6.0;
  var lumScale = 1.0 / (4.0 * atrous_deviation(p, size, center.a) + 0.001 * lum + 1e-5);
  var sharpness = 128.0;
  if (young) {
    lumScale = 0.0;
    sharpness = 8.0;
  }
  // A normal map tilts the plane: young pixels allow for it.
  let planeScale = 1.0 / (select(0.01, 0.03, young) * distance_);

  var color = center.rgb;
  var variance = center.a;
  var total = 1.0;
  var around = center.rgb;
  var neighbours = 1.0;
  // The darkest neighbour of the same material, and how many of them lie on the same surface.
  var darkest = 65000.0;
  var alike = 1.0;
  // Four neighbours, along the axes and along the diagonals in turn: together they cover what nine taps would.
  let diagonal = atrous_pass.diagonal == 1u;
  for (var i = 0; i < 4; i++) {
    let axis = select(vec2i(0, (i & 2) - 1), vec2i((i & 2) - 1, 0), (i & 1) == 0);
    let corner = vec2i((i & 1) * 2 - 1, (i & 2) - 1);
    let q = p + select(axis, corner, diagonal) * atrous_pass.stride;
    if (any(q < vec2i(0)) || any(q >= size)) {
      continue;
    }
    let other = textureLoad(atrous_geometry, q, 0);
    let otherDistance = bitcast<f32>(other.y);
    if (otherDistance < 0.0) {
      continue;
    }
    let value = textureLoad(atrous_color, q, 0);
    around += value.rgb;
    neighbours += 1.0;
    if ((other.x >> 16u) != (geometry.x >> 16u)) {
      continue;
    }
    darkest = min(darkest, luminance(value.rgb));
    let cosine = max(dot(normal, oct_decode(unpack4x8snorm(other.x).xy)), 0.0);
    let offPlane = abs(dot(atrous_point(q, size, otherDistance) - position, normal));
    let surface = 0.5 * pow(cosine, sharpness) * exp(-offPlane * planeScale);
    alike += surface;
    let weight = surface * exp(-abs(lum - luminance(value.rgb)) * lumScale);
    color += weight * value.rgb;
    variance += weight * weight * value.a;
    total += weight;
  }
  color /= total;
  variance /= total * total;
  // No history and hardly anyone alike, as on a jittered silhouette or a rough normal map:
  // a blur across the edge is better than a single path, which is often black.
  if (young && atrous_pass.stride == 1 && total < 1.9) {
    color = around / neighbours;
  }
  // The lip of a glass agrees with no neighbour, however long its history: a pixel there that is much
  // darker than all of them is a hole. Dark detail has dark neighbours and stays.
  if (!young && alike < 1.9 && darkest < 65000.0) {
    let own = luminance(color);
    if (own < 0.7 * darkest) {
      color *= darkest / max(own, 1e-4);
      if (own < 1e-4) {
        color = vec3f(darkest);
      }
    }
  }
  if (atrous_pass.last == 1u) {
    textureStore(atrous_output, p, vec4f(color * max(textureLoad(atrous_albedo, p, 0).rgb, vec3f(0.01)), 1.0));
  } else {
    textureStore(atrous_output, p, vec4f(color, variance));
  }
}
