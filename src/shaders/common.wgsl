const PI = 3.14159265358979;
const INV_PI = 0.318309886183791;
const NO_HIT = 0xffffffffu;
const T_MAX = 1e30;

struct Hit {
  t: f32,
  // Barycentric weights of vertices 1 and 2.
  b1: f32,
  b2: f32,
  // Original triangle index, NO_HIT on a miss.
  tri: u32,
}

// Mirrored by `packMaterials` on the CPU: 32 words, 128 bytes.
struct Material {
  baseColor: vec3f,
  roughness: f32,
  emissive: vec3f,
  metallic: f32,
  attenuationColor: vec3f,
  attenuationDistance: f32,
  sheenColor: vec3f,
  sheenRoughness: f32,
  ior: f32,
  transmission: f32,
  clearcoat: f32,
  clearcoatRoughness: f32,
  baseColorTexture: i32,
  metallicRoughnessTexture: i32,
  normalTexture: i32,
  emissiveTexture: i32,
  uvScale: vec2f,
  normalScale: f32,
  thinWalled: u32,
  pad: vec4f,
}

// A material once its textures are read. The input of the BSDF.
struct Bsdf {
  baseColor: vec3f,
  roughness: f32,
  sheenColor: vec3f,
  sheenRoughness: f32,
  metallic: f32,
  transmission: f32,
  clearcoat: f32,
  clearcoatRoughness: f32,
  // Index of the medium wo is in, over index of the medium behind the surface.
  eta: f32,
  thinWalled: u32,
}

const LOBE_REFLECT = 1u;
const LOBE_TRANSMIT = 2u;
// Set when the lobe is a delta or too narrow for light sampling to help.
const LOBE_DELTA = 4u;

struct BsdfSample {
  wi: vec3f,
  // Solid angle pdf, 0 when the sample is invalid. Delta lobes return their selection probability.
  pdf: f32,
  // f * abs(cos) / pdf
  weight: vec3f,
  lobe: u32,
}

struct EnvSample {
  dir: vec3f,
  pdf: f32,
  radiance: vec3f,
}

struct LightSample {
  position: vec3f,
  // Solid angle pdf seen from the shaded point, 0 when the light cannot be seen.
  pdf: f32,
  radiance: vec3f,
  tri: u32,
}

// Mirrored by `cameraUniform` on the CPU: 16 words. `right` and `up` are scaled by the tangent of the half field of view.
struct Camera {
  position: vec3f,
  lensRadius: f32,
  right: vec3f,
  focusDistance: f32,
  up: vec3f,
  // Angle covered by one pixel, for the texture level of detail.
  pixelAngle: f32,
  forward: vec3f,
  pad: f32,
}

// Unnormalised direction through a point of the image, uv (0, 0) at the top left.
fn camera_direction(c: Camera, uv: vec2f) -> vec3f {
  return c.forward + (2.0 * uv.x - 1.0) * c.right + (1.0 - 2.0 * uv.y) * c.up;
}

// Image position of a world point, and its distance to the camera (negative behind it).
fn camera_project(c: Camera, p: vec3f) -> vec3f {
  let v = p - c.position;
  let depth = dot(v, c.forward);
  let x = dot(v, c.right) / (dot(c.right, c.right) * depth);
  let y = dot(v, c.up) / (dot(c.up, c.up) * depth);
  return vec3f(0.5 + 0.5 * x, 0.5 - 0.5 * y, select(-1.0, length(v), depth > 0.0));
}

fn luminance(c: vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// Branchless orthonormal basis (Duff et al.). Columns: tangent, bitangent, n.
fn frame_from_normal(n: vec3f) -> mat3x3f {
  let s = select(-1.0, 1.0, n.z >= 0.0);
  let a = -1.0 / (s + n.z);
  let b = n.x * n.y * a;
  return mat3x3f(
    vec3f(1.0 + s * n.x * n.x * a, s * b, -s * n.x),
    vec3f(b, s + n.y * n.y * a, -n.y),
    n,
  );
}

fn dir_to_equirect(d: vec3f) -> vec2f {
  return vec2f(0.5 + atan2(d.x, -d.z) / (2.0 * PI), acos(clamp(d.y, -1.0, 1.0)) * INV_PI);
}

fn equirect_to_dir(uv: vec2f) -> vec3f {
  let phi = (uv.x - 0.5) * 2.0 * PI;
  let theta = uv.y * PI;
  return vec3f(sin(theta) * sin(phi), cos(theta), -sin(theta) * cos(phi));
}

// Moves a ray origin off the surface by a few ulps, whatever the scene scale (Wachter and Binder).
fn offset_ray(p: vec3f, n: vec3f) -> vec3f {
  let steps = vec3i(256.0 * n);
  let shifted = bitcast<vec3f>(bitcast<vec3i>(p) + select(steps, -steps, p < vec3f(0.0)));
  return select(shifted, p + n / 65536.0, abs(p) < vec3f(1.0 / 32.0));
}

fn oct_decode(e: vec2f) -> vec3f {
  let z = 1.0 - abs(e.x) - abs(e.y);
  let t = max(-z, 0.0);
  return normalize(vec3f(e.x + select(t, -t, e.x >= 0.0), e.y + select(t, -t, e.y >= 0.0), z));
}
