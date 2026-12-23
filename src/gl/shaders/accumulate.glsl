//!use common

// Running mean of the tracer's frames, read from one target and written to the other.
uniform float accumulate_weight;
uniform sampler2D accumulate_radiance;
uniform sampler2D accumulate_albedo;
uniform sampler2D accumulate_normal;
uniform sampler2D accumulate_distance;
uniform sampler2D accumulate_mean_radiance;
uniform sampler2D accumulate_mean_albedo;
uniform sampler2D accumulate_mean_normal;
uniform sampler2D accumulate_mean_distance;
layout(location = 0) out vec4 out_radiance;
layout(location = 1) out vec4 out_albedo;
layout(location = 2) out vec4 out_normal;
layout(location = 3) out vec4 out_distance;

#ifdef ACCUMULATE_HALF
uniform int accumulate_seed;

// Phones may truncate to half floats: a mean rounded that way sinks, sample after sample. Rounding here, up as
// often as the value lies between two half floats, keeps it right whatever the GPU does.
vec4 accumulate_round(vec4 v, float u) {
  vec4 ulp = exp2(max(floor(log2(max(abs(v), 1e-20))), -14.0) - 10.0);
  return sign(v) * floor(abs(v) / ulp + u) * ulp;
}
#endif

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec3 radiance = texelFetch(accumulate_radiance, p, 0).rgb;
  float lum = luminance(radiance);
  // The alpha holds the mean squared luminance, for the variance of the mean. Bounded for half floats.
  vec4 fresh = vec4(radiance, min(lum * lum, 65000.0));
  out_radiance = mix(texelFetch(accumulate_mean_radiance, p, 0), fresh, accumulate_weight);
  out_albedo = mix(texelFetch(accumulate_mean_albedo, p, 0), texelFetch(accumulate_albedo, p, 0), accumulate_weight);
  out_normal = mix(texelFetch(accumulate_mean_normal, p, 0), texelFetch(accumulate_normal, p, 0), accumulate_weight);
  vec2 distance_ = texelFetch(accumulate_distance, p, 0).xy;
  float mean = texelFetch(accumulate_mean_distance, p, 0).x;
  // The sky (negative) is not averaged with a surface.
  if (accumulate_weight < 1.0 && mean >= 0.0) {
    distance_.x = distance_.x < 0.0 ? mean : mix(mean, distance_.x, accumulate_weight);
  }
  out_distance = vec4(distance_, 0.0, 0.0);
#ifdef ACCUMULATE_HALF
  uint h = uint(p.x) * 1664525u + uint(p.y) * 1013904223u + uint(accumulate_seed) * 2654435761u;
  h = (h ^ (h >> 16)) * 0x7feb352du;
  h = (h ^ (h >> 15)) * 0x846ca68bu;
  float u = float(h >> 8) / 16777216.0;
  out_radiance = accumulate_round(out_radiance, u);
  out_albedo = accumulate_round(out_albedo, u);
  out_normal = accumulate_round(out_normal, u);
  out_distance = accumulate_round(out_distance, u);
#endif
}
