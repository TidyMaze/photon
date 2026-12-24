//!use common
//!use rng
//!use round

// The shared mean: a frame is a regular grid of samples shifted by one offset, so a pixel can take all those its
// filter reaches, weighted as the filter says. Unbiased: the weights of a pixel add up to 1.
uniform sampler2D share_radiance;
uniform sampler2D share_mean;
uniform uint share_sample;
uniform float share_weight;
#ifdef ACCUMULATE_HALF
uniform int share_seed;
#endif
layout(location = 0) out vec4 share_out;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec3 value = texelFetch(share_radiance, p, 0).rgb;
  ivec2 size = textureSize(share_radiance, 0);
  // The two outer rings keep their own sample: an offset can reach outside, and what is left would be a biased mean.
  if (all(greaterThanEqual(p, ivec2(2))) && all(lessThan(p, size - 2))) {
    vec2 d = rng_offset(share_sample);
    // The samples within the radius of the filter, 1.5 pixels, are around this one.
    ivec2 centre = -ivec2(round(d));
    vec4 sum = vec4(0.0);
    for (int y = centre.y - 1; y <= centre.y + 1; y++) {
      for (int x = centre.x - 1; x <= centre.x + 1; x++) {
        vec2 away = vec2(x, y) + d;
        float r2 = dot(away, away);
        if (r2 <= 2.25) {
          sum += vec4(texelFetch(share_radiance, p + ivec2(x, y), 0).rgb, 1.0) * exp(-2.0 * r2);
        }
      }
    }
    value = sum.rgb / sum.a;
  }
  share_out = mix(texelFetch(share_mean, p, 0), vec4(value, 1.0), share_weight);
#ifdef ACCUMULATE_HALF
  share_out = round_half(share_out, round_draw(p, share_seed));
#endif
}
