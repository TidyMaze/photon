// Down and up sampling chain. Both kernels keep the mean of the image.
@group(0) @binding(0) var bloom_source: texture_2d<f32>;
@group(0) @binding(1) var bloom_wide: texture_2d<f32>;
@group(0) @binding(2) var bloom_output: texture_storage_2d<rgba16float, write>;

// How much of each coarser level reaches the finer one.
const BLOOM_SPREAD = 0.6;

fn bloom_load(t: texture_2d<f32>, p: vec2i) -> vec3f {
  let value = textureLoad(t, clamp(p, vec2i(0), vec2i(textureDimensions(t)) - 1), 0).rgb;
  let finite = (bitcast<vec3u>(value) & vec3u(0x7f800000u)) != vec3u(0x7f800000u);
  return select(vec3f(0.0), max(value, vec3f(0.0)), finite);
}

// Separable [1 3 3 1] / 8 around the 2 x 2 block under the output texel.
@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) id: vec3u) {
  let p = vec2i(id.xy) * 2 - 1;
  var weights = vec4f(0.125, 0.375, 0.375, 0.125);
  var sum = vec3f(0.0);
  for (var y = 0; y < 4; y++) {
    for (var x = 0; x < 4; x++) {
      sum += weights[x] * weights[y] * bloom_load(bloom_source, p + vec2i(x, y));
    }
  }
  textureStore(bloom_output, id.xy, vec4f(sum, 1.0));
}

// Blends this level with a bilinear reading of the next, half as large.
@compute @workgroup_size(8, 8)
fn up(@builtin(global_invocation_id) id: vec3u) {
  let at = (vec2f(id.xy) + 0.5) * 0.5 - 0.5;
  let base = vec2i(floor(at));
  let f = at - floor(at);
  let top = mix(bloom_load(bloom_wide, base), bloom_load(bloom_wide, base + vec2i(1, 0)), f.x);
  let bottom = mix(bloom_load(bloom_wide, base + vec2i(0, 1)), bloom_load(bloom_wide, base + vec2i(1, 1)), f.x);
  let fine = bloom_load(bloom_source, vec2i(id.xy));
  textureStore(bloom_output, id.xy, vec4f(mix(fine, mix(top, bottom, f.y), BLOOM_SPREAD), 1.0));
}
