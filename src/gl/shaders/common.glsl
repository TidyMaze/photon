const float PI = 3.14159265358979;
const float INV_PI = 0.318309886183791;
const uint NO_HIT = 0xffffffffu;
const float T_MAX = 1e30;

struct Hit {
  float t;
  // Barycentric weights of vertices 1 and 2.
  float b1;
  float b2;
  // Original triangle index, NO_HIT on a miss.
  uint tri;
};

// Filled from the texels of the material texture.
struct Material {
  vec3 baseColor;
  float roughness;
  vec3 emissive;
  float metallic;
  vec3 attenuationColor;
  float attenuationDistance;
  vec3 sheenColor;
  float sheenRoughness;
  float ior;
  float transmission;
  float clearcoat;
  float clearcoatRoughness;
  int baseColorTexture;
  int metallicRoughnessTexture;
  int normalTexture;
  int emissiveTexture;
  vec2 uvScale;
  float normalScale;
  uint thinWalled;
  vec4 pad;
};

// A material once its textures are read. The input of the BSDF.
struct Bsdf {
  vec3 baseColor;
  float roughness;
  vec3 sheenColor;
  float sheenRoughness;
  float metallic;
  float transmission;
  float clearcoat;
  float clearcoatRoughness;
  // Index of the medium wo is in, over index of the medium behind the surface.
  float eta;
  uint thinWalled;
};

const uint LOBE_REFLECT = 1u;
const uint LOBE_TRANSMIT = 2u;
// Set when the lobe is a delta or too narrow for light sampling to help.
const uint LOBE_DELTA = 4u;

struct BsdfSample {
  vec3 wi;
  // Solid angle pdf, 0 when the sample is invalid. Delta lobes return their selection probability.
  float pdf;
  // f * abs(cos) / pdf
  vec3 weight;
  uint lobe;
};

struct EnvSample {
  vec3 dir;
  float pdf;
  vec3 radiance;
};

struct LightSample {
  vec3 position;
  // Solid angle pdf seen from the shaded point, 0 when the light cannot be seen.
  float pdf;
  vec3 radiance;
  uint tri;
};

// `right` and `up` are scaled by the tangent of the half field of view.
struct Camera {
  vec3 position;
  float lensRadius;
  vec3 right;
  float focusDistance;
  vec3 up;
  // Angle covered by one pixel, for the texture level of detail.
  float pixelAngle;
  vec3 forward;
  float pad;
};

// Unnormalised direction through a point of the image, uv (0, 0) at the top left.
vec3 camera_direction(Camera c, vec2 uv) {
  return c.forward + (2.0 * uv.x - 1.0) * c.right + (1.0 - 2.0 * uv.y) * c.up;
}

// Image position of a world point, and its distance to the camera (negative behind it).
vec3 camera_project(Camera c, vec3 p) {
  vec3 v = p - c.position;
  float depth = dot(v, c.forward);
  float x = dot(v, c.right) / (dot(c.right, c.right) * depth);
  float y = dot(v, c.up) / (dot(c.up, c.up) * depth);
  return vec3(0.5 + 0.5 * x, 0.5 - 0.5 * y, depth > 0.0 ? length(v) : -1.0);
}

float luminance(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

// Branchless orthonormal basis (Duff et al.). Columns: tangent, bitangent, n.
mat3 frame_from_normal(vec3 n) {
  float s = n.z >= 0.0 ? 1.0 : -1.0;
  float a = -1.0 / (s + n.z);
  float b = n.x * n.y * a;
  return mat3(
    vec3(1.0 + s * n.x * n.x * a, s * b, -s * n.x),
    vec3(b, s + n.y * n.y * a, -n.y),
    n);
}

vec2 dir_to_equirect(vec3 d) {
  return vec2(0.5 + atan(d.x, -d.z) / (2.0 * PI), acos(clamp(d.y, -1.0, 1.0)) * INV_PI);
}

vec3 equirect_to_dir(vec2 uv) {
  float phi = (uv.x - 0.5) * 2.0 * PI;
  float theta = uv.y * PI;
  return vec3(sin(theta) * sin(phi), cos(theta), -sin(theta) * cos(phi));
}

// Moves a ray origin off the surface by a few ulps, whatever the scene scale (Wachter and Binder).
vec3 offset_ray(vec3 p, vec3 n) {
  ivec3 steps = ivec3(256.0 * n) * ivec3(mix(vec3(1.0), vec3(-1.0), lessThan(p, vec3(0.0))));
  vec3 shifted = intBitsToFloat(floatBitsToInt(p) + steps);
  return mix(shifted, p + n / 65536.0, lessThan(abs(p), vec3(1.0 / 32.0)));
}

vec3 oct_decode(vec2 e) {
  float z = 1.0 - abs(e.x) - abs(e.y);
  float t = max(-z, 0.0);
  return normalize(vec3(e.x + (e.x >= 0.0 ? -t : t), e.y + (e.y >= 0.0 ? -t : t), z));
}
