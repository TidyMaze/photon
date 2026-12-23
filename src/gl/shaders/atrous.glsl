//!use common
//!use geometry

// One iteration of the edge-avoiding a-trous filter of SVGF.
uniform Camera camera;
// 0 when no camera is known: the plane stop is then off.
uniform float atrous_plane;
uniform int atrous_stride;
// The last iteration puts the albedo back.
uniform int atrous_last;
uniform int atrous_diagonal;
uniform sampler2D atrous_color;
uniform usampler2D atrous_geometry;
uniform sampler2D atrous_albedo;
uniform sampler2D atrous_radiance;
// z: history length.
uniform sampler2D atrous_moments;
layout(location = 0) out vec4 out_color;

vec3 atrous_point(ivec2 pixel, ivec2 size, float distance_) {
  return camera.position + distance_ * normalize(camera_direction(camera, (vec2(pixel) + 0.5) / vec2(size)));
}

// Variance is noisy itself: a small cross blur before it drives the luminance stop.
float atrous_deviation(ivec2 p, ivec2 size, float center) {
  ivec2 edge = size - 1;
  float around = texelFetch(atrous_color, max(p - ivec2(1, 0), ivec2(0)), 0).a
    + texelFetch(atrous_color, min(p + ivec2(1, 0), edge), 0).a
    + texelFetch(atrous_color, max(p - ivec2(0, 1), ivec2(0)), 0).a
    + texelFetch(atrous_color, min(p + ivec2(0, 1), edge), 0).a;
  return sqrt(max(0.5 * center + 0.125 * around, 0.0));
}

void main() {
  ivec2 size = textureSize(atrous_color, 0);
  ivec2 p = ivec2(gl_FragCoord.xy);
  vec4 center = texelFetch(atrous_color, p, 0);
  uvec2 geometry = texelFetch(atrous_geometry, p, 0).xy;
  float distance_ = uintBitsToFloat(geometry.y);
  if (distance_ < 0.0) {
    out_color = center;
    if (atrous_last == 1) {
      vec3 sky = texelFetch(atrous_radiance, p, 0).rgb;
      bool finite = all(notEqual(floatBitsToUint(sky) & 0x7f800000u, uvec3(0x7f800000u)));
      out_color = vec4(finite ? sky : vec3(0.0), 1.0);
    }
    return;
  }
  vec3 normal = geometry_normal(geometry.x);
  vec3 position = atrous_point(p, size, distance_);
  float lum = luminance(center.rgb);
  // One to three paths cannot tell noise from detail: all three of a neighbourhood are often black.
  bool young = texelFetch(atrous_moments, p, 0).z < 6.0;
  float lumScale = 1.0 / (4.0 * atrous_deviation(p, size, center.a) + 0.001 * lum + 1e-5);
  float sharpness = 128.0;
  if (young) {
    lumScale = 0.0;
    sharpness = 8.0;
  }
  // A normal map tilts the plane: young pixels allow for it.
  float planeScale = atrous_plane / ((young ? 0.03 : 0.01) * distance_);

  vec3 color = center.rgb;
  float variance = center.a;
  float total = 1.0;
  vec3 around = center.rgb;
  float neighbours = 1.0;
  // The darkest neighbour of the same material, and how many of them lie on the same surface.
  float darkest = 65000.0;
  float alike = 1.0;
  // Four neighbours, along the axes and along the diagonals in turn: together they cover what nine taps would.
  for (int i = 0; i < 4; i++) {
    ivec2 axis = (i & 1) == 0 ? ivec2((i & 2) - 1, 0) : ivec2(0, (i & 2) - 1);
    ivec2 corner = ivec2((i & 1) * 2 - 1, (i & 2) - 1);
    ivec2 q = p + (atrous_diagonal == 1 ? corner : axis) * atrous_stride;
    if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) {
      continue;
    }
    uvec2 other = texelFetch(atrous_geometry, q, 0).xy;
    float otherDistance = uintBitsToFloat(other.y);
    if (otherDistance < 0.0) {
      continue;
    }
    vec4 value = texelFetch(atrous_color, q, 0);
    around += value.rgb;
    neighbours += 1.0;
    if ((other.x >> 16) != (geometry.x >> 16)) {
      continue;
    }
    darkest = min(darkest, luminance(value.rgb));
    float cosine = max(dot(normal, geometry_normal(other.x)), 0.0);
    float offPlane = abs(dot(atrous_point(q, size, otherDistance) - position, normal));
    float surface = 0.5 * pow(cosine, sharpness) * exp(-offPlane * planeScale);
    alike += surface;
    float weight = surface * exp(-abs(lum - luminance(value.rgb)) * lumScale);
    color += weight * value.rgb;
    variance += weight * weight * value.a;
    total += weight;
  }
  color /= total;
  variance /= total * total;
  // No history and hardly anyone alike, as on a jittered silhouette or a rough normal map:
  // a blur across the edge is better than a single path, which is often black.
  if (young && atrous_stride == 1 && total < 1.9) {
    color = around / neighbours;
  }
  // The lip of a glass agrees with no neighbour, however long its history: a pixel there that is much
  // darker than all of them is a hole. Dark detail has dark neighbours and stays.
  if (!young && alike < 1.9 && darkest < 65000.0) {
    float own = luminance(color);
    if (own < 0.7 * darkest) {
      color *= darkest / max(own, 1e-4);
      if (own < 1e-4) {
        color = vec3(darkest);
      }
    }
  }
  if (atrous_last == 1) {
    out_color = vec4(color * max(texelFetch(atrous_albedo, p, 0).rgb, vec3(0.01)), 1.0);
  } else {
    out_color = vec4(color, variance);
  }
}
