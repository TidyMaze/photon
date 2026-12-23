//!use common
//!use geometry

// Temporal half of SVGF: demodulate, reject fireflies, blend with the reprojected history.
uniform Camera camera;
uniform Camera previous;
uniform int historyValid;
uniform sampler2D reproject_radiance;
uniform sampler2D reproject_albedo;
uniform sampler2D reproject_normal;
uniform sampler2D reproject_depth;
uniform sampler2D reproject_history;
// First and second luminance moments, history length.
uniform sampler2D reproject_previous_moments;
// Packed normal and material, then the distance.
uniform usampler2D reproject_previous_geometry;
// Irradiance and its variance.
layout(location = 0) out vec4 out_color;
layout(location = 1) out vec4 out_moments;
layout(location = 2) out uvec2 out_geometry;

const float REPROJECT_MIN_ALPHA = 0.05;

// Tested on the bits: the compiler may assume floats are finite.
bool reproject_finite(vec3 v) {
  return all(notEqual(floatBitsToUint(v) & 0x7f800000u, uvec3(0x7f800000u)));
}

vec3 reproject_demodulator(ivec2 p) {
  return max(texelFetch(reproject_albedo, p, 0).rgb, vec3(0.01));
}

vec3 reproject_point(Camera c, ivec2 pixel, ivec2 size, float distance_) {
  return c.position + distance_ * normalize(camera_direction(c, (vec2(pixel) + 0.5) / vec2(size)));
}

void main() {
  ivec2 size = textureSize(reproject_radiance, 0);
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec3 radiance = texelFetch(reproject_radiance, p, 0).rgb;
  vec2 depth = texelFetch(reproject_depth, p, 0).xy;
  if (depth.x < 0.0) {
    out_color = vec4(0.0);
    out_moments = vec4(0.0);
    out_geometry = uvec2(0u, floatBitsToUint(-1.0));
    return;
  }
  uint material = uint(depth.y);
  vec4 normalRoughness = texelFetch(reproject_normal, p, 0);
  vec3 normal = normalRoughness.xyz;
  out_geometry = uvec2(reproject_pack(normal, material), floatBitsToUint(depth.x));

  // Statistics of the neighbours on the same material.
  vec3 sum = vec3(0.0);
  vec3 squares = vec3(0.0);
  float lumSum = 0.0;
  float lumSquares = 0.0;
  float count = 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      ivec2 q = p + ivec2(x, y);
      if ((x == 0 && y == 0) || any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) {
        continue;
      }
      vec2 other = texelFetch(reproject_depth, q, 0).xy;
      vec3 sample_ = texelFetch(reproject_radiance, q, 0).rgb;
      if (other.x < 0.0 || uint(other.y) != material || !reproject_finite(sample_)) {
        continue;
      }
      vec3 value = max(sample_, vec3(0.0)) / reproject_demodulator(q);
      float lum = luminance(value);
      sum += value;
      squares += value * value;
      lumSum += lum;
      lumSquares += lum * lum;
      count += 1.0;
    }
  }
  float inverse_ = 1.0 / max(count, 1.0);
  vec3 neighbourMean = sum * inverse_;
  float lumMean = lumSum * inverse_;
  float lumDeviation = sqrt(max(lumSquares * inverse_ - lumMean * lumMean, 0.0));

  vec3 irradiance = neighbourMean;
  if (reproject_finite(radiance)) {
    irradiance = max(radiance, vec3(0.0)) / reproject_demodulator(p);
  }
  // A firefly stands far outside its neighbourhood.
  float limit = lumMean + 4.0 * lumDeviation + 0.05 * lumMean + 0.01;
  float lum = luminance(irradiance);
  // Neighbours that all found no light say nothing about this one.
  if (count > 2.0 && lumSum > 0.0 && lum > limit) {
    irradiance *= limit / lum;
  }

  // Bilinear fetch of the history, each tap checked against this surface.
  vec3 history = vec3(0.0);
  vec2 moments = vec2(0.0);
  float length_ = 0.0;
  float weight = 0.0;
  float motion = 0.0;
  if (historyValid == 1) {
    vec3 position = reproject_point(camera, p, size, depth.x);
    vec3 projected = camera_project(previous, position);
    if (projected.z > 0.0) {
      vec2 at = projected.xy * vec2(size) - 0.5;
      motion = distance(at, vec2(p));
      ivec2 base = ivec2(floor(at));
      vec2 f = at - floor(at);
      for (int i = 0; i < 4; i++) {
        ivec2 offset = ivec2(i & 1, i >> 1);
        ivec2 q = base + offset;
        float share = (offset.x == 1 ? f.x : 1.0 - f.x) * (offset.y == 1 ? f.y : 1.0 - f.y);
        if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size)) || share <= 0.0) {
          continue;
        }
        uvec2 geometry = texelFetch(reproject_previous_geometry, q, 0).xy;
        float distance_ = uintBitsToFloat(geometry.y);
        if (distance_ < 0.0 || (geometry.x >> 16) != material) {
          continue;
        }
        float offPlane = abs(dot(reproject_point(previous, q, size, distance_) - position, normal));
        if (offPlane > 0.01 * depth.x || dot(geometry_normal(geometry.x), normal) < 0.9) {
          continue;
        }
        vec4 before = texelFetch(reproject_previous_moments, q, 0);
        history += share * texelFetch(reproject_history, q, 0).rgb;
        moments += share * before.xy;
        length_ += share * before.z;
        weight += share;
      }
    }
  }

  vec2 current = vec2(luminance(irradiance), luminance(irradiance) * luminance(irradiance));
  float frames = 1.0;
  float alpha = 1.0;
  if (weight > 0.01) {
    history /= weight;
    moments /= weight;
    frames = min(length_ / weight + 1.0, 255.0);
    alpha = max(1.0 / frames, REPROJECT_MIN_ALPHA);
    // Reflections move differently from their surface: keep a glossy history close to what is there now.
    if (normalRoughness.w < 0.3 && motion > 0.1 && count > 0.0) {
      float total = count + 1.0;
      vec3 middle = (sum + irradiance) / total;
      vec3 spread = sqrt(max((squares + irradiance * irradiance) / total - middle * middle, vec3(0.0)));
      history = clamp(history, middle - spread, middle + spread);
    }
  }
  vec3 color = mix(history, irradiance, alpha);
  moments = mix(moments, current, alpha);

  float variance = moments.y - moments.x * moments.x;
  if (frames < 4.0) {
    // Too short to tell from time: use the neighbourhood.
    float total = count + 1.0;
    float middle = (lumSum + current.x) / total;
    variance = (lumSquares + current.y) / total - middle * middle;
  }
  // Bounded: a half float overflows to infinity on some GPUs.
  out_color = vec4(min(color, vec3(65000.0)), min(max(variance, 0.0) / frames, 65000.0));
  out_moments = vec4(min(moments, vec2(65000.0)), frames, 0.0);
}
