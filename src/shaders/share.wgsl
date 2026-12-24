//!use common
//!use rng

// Every sample serves all the pixels its filter reaches. A frame of one sample per pixel is a regular grid of samples,
// all `rng_offset` from their pixel centre: pixel q takes those of the pixels q + k, weighed by the pixel filter at k + d.
// Divided by their sum, the weights leave the expected value of every pixel unchanged.

struct Share {
  // Of this sample in the running mean, and its index in the sequence.
  weight: f32,
  sample: u32,
}

@group(0) @binding(0) var<uniform> share_frame: Share;
@group(0) @binding(1) var share_fresh: texture_2d<f32>;
@group(0) @binding(2) var share_mean: texture_2d<f32>;
@group(0) @binding(3) var share_next: texture_storage_2d<rgba32float, write>;

@compute @workgroup_size(8, 8)
fn share_main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2i(textureDimensions(share_fresh));
  let q = vec2i(id.xy);
  if (any(q >= size)) {
    return;
  }
  var value = textureLoad(share_fresh, q, 0).rgb;
  // The two outer rings keep their own sample: an offset can reach outside, and what is left would be a biased mean.
  if (all(q >= vec2i(2)) && all(q < size - 2)) {
    let d = rng_offset(share_frame.sample);
    // The samples within the radius of the filter, 1.5 pixels, are around this one.
    let centre = -vec2i(round(d));
    var sum = vec4f(0.0);
    for (var y = centre.y - 1; y <= centre.y + 1; y++) {
      for (var x = centre.x - 1; x <= centre.x + 1; x++) {
        let far = vec2f(vec2i(x, y)) + d;
        let r2 = dot(far, far);
        if (r2 <= 2.25) {
          sum += vec4f(textureLoad(share_fresh, q + vec2i(x, y), 0).rgb, 1.0) * exp(-2.0 * r2);
        }
      }
    }
    value = sum.rgb / sum.a;
  }
  // Alpha: the mean squared luminance, for the variance of this mean.
  let lum = luminance(value);
  textureStore(share_next, q, mix(textureLoad(share_mean, q, 0), vec4f(value, lum * lum), share_frame.weight));
}
