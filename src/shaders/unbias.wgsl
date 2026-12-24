//!use common

@group(0) @binding(0) var<uniform> samples: f32;
@group(0) @binding(1) var denoised: texture_2d<f32>;
@group(0) @binding(2) var picture: texture_2d<f32>;
@group(0) @binding(3) var rows_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var sums: texture_2d<f32>;
@group(0) @binding(5) var output: texture_storage_2d<rgba16float, write>;

// The window is 2 RADIUS + 1 pixels wide: smaller leaves the variance too noisy, larger mixes edges with flat areas.
const RADIUS = 7;
// A gap is above its noise by chance as often as below: what is taken must be well above, or it brings grain.
const MARGIN = 1.75;

// As seen: a gap in the highlights counts for little.
fn seen(x: f32) -> f32 {
  return pow(x / (1.0 + x), 1.0 / 2.2);
}

// Pixels of another brightness are another surface or light: their gap says nothing of this one.
fn alike(p: vec2i, q: vec2i) -> f32 {
  let a = seen(max(luminance(textureLoad(denoised, p, 0).rgb), 0.0));
  let b = seen(max(luminance(textureLoad(denoised, q, 0).rgb), 0.0));
  let d = (a - b) / 0.03;
  return exp(-d * d);
}

// The squared gap and the squared noise of the mean at one pixel.
fn terms(p: vec2i) -> vec2f {
  let a = max(luminance(textureLoad(denoised, p, 0).rgb), 0.0);
  let mean = textureLoad(picture, p, 0);
  let b = max(luminance(mean.rgb), 0.0);
  let variance = max(mean.a - b * b, 0.0) / max(samples - 1.0, 1.0);
  // The slope from one to the other, not at one of them: a lone bright sample then counts as noise, all of it.
  let far = select(a + 1e-3, b, abs(b - a) > 1e-3);
  let slope = (seen(far) - seen(a)) / (far - a);
  let gap = seen(a) - seen(b);
  return vec2f(gap * gap, min(variance * slope * slope, 1.0));
}

@compute @workgroup_size(8, 8) fn rows(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  let size = vec2i(textureDimensions(rows_out));
  if (any(p >= size)) { return; }
  var sum = vec2f(0.0);
  for (var x = max(p.x - RADIUS, 0); x <= min(p.x + RADIUS, size.x - 1); x++) {
    sum += alike(p, vec2i(x, p.y)) * terms(vec2i(x, p.y));
  }
  textureStore(rows_out, p, vec4f(sum, 0.0, 0.0));
}

@compute @workgroup_size(8, 8) fn columns(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy);
  let size = vec2i(textureDimensions(output));
  if (any(p >= size)) { return; }
  var sum = vec2f(0.0);
  for (var y = max(p.y - RADIUS, 0); y <= min(p.y + RADIUS, size.y - 1); y++) {
    sum += alike(p, vec2i(p.x, y)) * textureLoad(sums, vec2i(p.x, y), 0).xy;
  }
  let weight = select(0.0, max(sum.x - MARGIN * sum.y, 0.0) / sum.x, sum.x > 0.0);
  let colour = mix(textureLoad(denoised, p, 0).rgb, textureLoad(picture, p, 0).rgb, weight);
  textureStore(output, p, vec4f(colour, 1.0));
}
