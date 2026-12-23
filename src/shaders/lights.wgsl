//!use common

struct LightTriangle {
  v0: vec3f,
  // Original triangle index.
  tri: u32,
  e1: vec3f,
  // Alias table entry.
  probability: f32,
  e2: vec3f,
  alias_index: u32,
  emissive: vec3f,
}

struct Lights {
  count: u32,
  // Sum of luminance(emissive) * area.
  totalPower: f32,
  pad0: u32,
  pad1: u32,
  triangles: array<LightTriangle>,
}

@group(0) @binding(5) var<storage> light_list: Lights;

// Choosing by power and then a point uniformly makes the area pdf luminance(emissive) / totalPower.
fn light_pdf(p: vec3f, hitPos: vec3f, n: vec3f, emissive: vec3f) -> f32 {
  let toLight = hitPos - p;
  let distance2 = dot(toLight, toLight);
  let projected = abs(dot(n, toLight)) * inverseSqrt(distance2);
  if (light_list.totalPower <= 0.0 || distance2 <= 0.0 || projected < 1e-6) {
    return 0.0;
  }
  return luminance(emissive) / light_list.totalPower * distance2 / projected;
}

fn light_sample(p: vec3f, u: vec3f) -> LightSample {
  let count = light_list.count;
  if (count == 0u) {
    return LightSample();
  }
  let scaled = u.x * f32(count);
  var index = min(u32(scaled), count - 1u);
  if (fract(scaled) >= light_list.triangles[index].probability) {
    index = light_list.triangles[index].alias_index;
  }
  let light = light_list.triangles[index];
  let su = sqrt(u.y);
  let position = light.v0 + light.e1 * (su * (1.0 - u.z)) + light.e2 * (su * u.z);
  let pdf = light_pdf(p, position, normalize(cross(light.e1, light.e2)), light.emissive);
  return LightSample(position, pdf, light.emissive, light.tri);
}
