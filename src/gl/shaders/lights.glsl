//!use common
//!use bvh

struct LightTriangle {
  vec3 v0;
  // Original triangle index.
  uint tri;
  vec3 e1;
  // Alias table entry.
  float probability;
  vec3 e2;
  uint alias_index;
  vec3 emissive;
};

// One header texel (count, bits of the total power), then four texels per triangle.
uniform highp usampler2D light_list;

// Choosing by power and then a point uniformly makes the area pdf luminance(emissive) / totalPower.
float light_pdf(vec3 p, vec3 hitPos, vec3 n, vec3 emissive) {
  float totalPower = uintBitsToFloat(data_texel(light_list, 0u).y);
  vec3 toLight = hitPos - p;
  float distance2 = dot(toLight, toLight);
  float projected = abs(dot(n, toLight)) * inversesqrt(distance2);
  if (totalPower <= 0.0 || distance2 <= 0.0 || projected < 1e-6) {
    return 0.0;
  }
  return luminance(emissive) / totalPower * distance2 / projected;
}

LightTriangle light_triangle(uint index) {
  uint at = 1u + 4u * index;
  uvec4 a = data_texel(light_list, at);
  uvec4 b = data_texel(light_list, at + 1u);
  uvec4 c = data_texel(light_list, at + 2u);
  uvec4 d = data_texel(light_list, at + 3u);
  return LightTriangle(
    uintBitsToFloat(a.xyz), a.w, uintBitsToFloat(b.xyz), uintBitsToFloat(b.w), uintBitsToFloat(c.xyz), c.w,
    uintBitsToFloat(d.xyz));
}

LightSample light_sample(vec3 p, vec3 u) {
  uint count = data_texel(light_list, 0u).x;
  if (count == 0u) {
    return LightSample(vec3(0.0), 0.0, vec3(0.0), 0u);
  }
  float scaled = u.x * float(count);
  uint index = min(uint(scaled), count - 1u);
  uint probability = data_texel(light_list, 2u + 4u * index).w;
  if (fract(scaled) >= uintBitsToFloat(probability)) {
    index = data_texel(light_list, 3u + 4u * index).w;
  }
  LightTriangle light = light_triangle(index);
  float su = sqrt(u.y);
  vec3 position = light.v0 + light.e1 * (su * (1.0 - u.z)) + light.e2 * (su * u.z);
  float pdf = light_pdf(p, position, normalize(cross(light.e1, light.e2)), light.emissive);
  return LightSample(position, pdf, light.emissive, light.tri);
}
