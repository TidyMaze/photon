
//!use round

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
#endif

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  // The alpha holds the mean squared luminance of a sample, for the variance of the mean.
  vec4 fresh = texelFetch(accumulate_radiance, p, 0);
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
  float u = round_draw(p, accumulate_seed);
  out_radiance = round_half(out_radiance, u);
  out_albedo = round_half(out_albedo, u);
  out_normal = round_half(out_normal, u);
  out_distance = round_half(out_distance, u);
#endif
}
