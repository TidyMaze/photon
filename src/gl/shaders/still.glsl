//!use common
//!use geometry

// The still picture: the a-trous filter on the mean, trusted only as far as the mean is noisy. No WGSL twin.
uniform int still_samples;
uniform sampler2D still_radiance;
uniform sampler2D still_albedo;
uniform sampler2D still_depth;
#ifdef STILL_RESOLVE
uniform sampler2D still_filtered;
// a: variance of the mean irradiance.
uniform sampler2D still_prepared;
// The shared mean: what the picture fades to, and far less noisy than `still_radiance`, the independent pixels.
uniform sampler2D still_picture;
// Its share of their variance, on the high side: the less noise, the less of the filter's change is trusted, and a
// young mean that is trusted too much shows as grain.
const float STILL_SHARED = 0.6;
layout(location = 0) out vec4 out_color;

void main() {
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec3 mean = texelFetch(still_picture, p, 0).rgb;
  vec4 prepared = texelFetch(still_prepared, p, 0);
  vec3 filtered = texelFetch(still_filtered, p, 0).rgb;
  if (texelFetch(still_depth, p, 0).x < 0.0) {
    out_color = vec4(mean, 1.0);
    return;
  }
  vec3 demodulator = max(texelFetch(still_albedo, p, 0).rgb, vec3(0.01));
  // Against what the filter started from: the independent pixels without their specks.
  float change = luminance(filtered / demodulator - prepared.rgb);
  float noise = STILL_SHARED * prepared.a;
  // A change larger than the noise of the mean is blur, not denoising.
  float trust = clamp(STILL_TRUST * noise / (change * change + 1e-12), 0.0, 1.0);
  // A handful of samples does not know its own noise: they may all have missed the light.
  trust = max(trust, min(8.0 / float(still_samples * still_samples), 1.0));
  vec3 color = mix(mean, filtered, trust);
  // A pixel must not stand out on its own: a lucky path spread over too few pixels, or the neighbours of a pixel the
  // filter cannot touch, lowered. They show a mix of the two pictures, so both bound it.
  ivec2 edge = textureSize(still_filtered, 0) - 1;
  float brightest = 0.0;
  float shared = 0.0;
  for (int i = 0; i < 9; i++) {
    if (i != 4) {
      ivec2 q = clamp(p + ivec2(i % 3, i / 3) - 1, ivec2(0), edge);
      brightest = max(brightest, luminance(texelFetch(still_filtered, q, 0).rgb));
      shared = max(shared, luminance(texelFetch(still_picture, q, 0).rgb));
    }
  }
  float limit = min(brightest, shared) * (1.0 + float(still_samples) / 128.0);
  color *= min(1.0, limit / max(luminance(color), 1e-6));
  out_color = vec4(color, 1.0);
}
#else
uniform sampler2D still_normal;
// Irradiance and the variance of its mean.
layout(location = 0) out vec4 out_color;
layout(location = 1) out vec4 out_moments;
layout(location = 2) out uvec2 out_geometry;

void main() {
  ivec2 size = textureSize(still_radiance, 0);
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec2 depth = texelFetch(still_depth, p, 0).xy;
  out_moments = vec4(0.0, 0.0, float(min(still_samples, 255)), 0.0);
  if (depth.x < 0.0) {
    out_color = vec4(0.0);
    out_geometry = uvec2(0u, floatBitsToUint(-1.0));
    return;
  }
  uint material = uint(depth.y);
  vec3 normal = texelFetch(still_normal, p, 0).xyz;
  out_geometry = uvec2(reproject_pack(normal / max(length(normal), 1e-6), material), floatBitsToUint(depth.x));

  // The variance of the mean is noisy itself: smoothed over the neighbours of the same material.
  float variance = 0.0;
  float weights = 0.0;
  float lumSum = 0.0;
  float lumSquares = 0.0;
  float count = 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      ivec2 q = clamp(p + ivec2(x, y), ivec2(0), size - 1);
      vec2 other = texelFetch(still_depth, q, 0).xy;
      if (other.x < 0.0 || uint(other.y) != material) {
        continue;
      }
      vec4 sample_ = texelFetch(still_radiance, q, 0);
      float demodulator = max(luminance(texelFetch(still_albedo, q, 0).rgb), 0.01);
      float lum = luminance(sample_.rgb);
      float weight = float((2 - abs(x)) * (2 - abs(y)));
      variance += weight * max(sample_.a - lum * lum, 0.0) / (demodulator * demodulator);
      weights += weight;
      lum /= demodulator;
      lumSum += lum;
      lumSquares += lum * lum;
      count += 1.0;
    }
  }
  variance /= max(weights, 1.0) * float(max(still_samples - 1, 1));
  if (still_samples < 4) {
    float middle = lumSum / max(count, 1.0);
    variance = max(lumSquares / max(count, 1.0) - middle * middle, 0.0) / float(still_samples);
  }
  // A lone pixel far above all 8 around it is a path that got lucky, until enough samples say otherwise.
  vec3 radiance = texelFetch(still_radiance, p, 0).rgb;
  float brightest = 0.0;
  for (int i = 0; i < 9; i++) {
    if (i != 4) {
      ivec2 q = clamp(p + ivec2(i % 3, i / 3) - 1, ivec2(0), size - 1);
      brightest = max(brightest, luminance(texelFetch(still_radiance, q, 0).rgb));
    }
  }
  float limit = brightest * (1.0 + float(still_samples) / 128.0);
  radiance *= min(1.0, limit / max(luminance(radiance), 1e-6));
  vec3 irradiance = radiance / max(texelFetch(still_albedo, p, 0).rgb, vec3(0.01));
  out_color = vec4(min(irradiance, vec3(65000.0)), min(variance, 65000.0));
}
#endif
