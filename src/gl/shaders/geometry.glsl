//!use common

// Octahedral normal (2x8 snorm) under the material index. GLSL ES 3.00 has no pack4x8snorm.
vec2 reproject_oct_encode(vec3 n) {
  vec2 p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
  vec2 folded = (1.0 - abs(p.yx)) * mix(vec2(-1.0), vec2(1.0), greaterThanEqual(p, vec2(0.0)));
  return n.z >= 0.0 ? p : folded;
}

uint reproject_pack(vec3 n, uint material) {
  ivec2 q = ivec2(round(clamp(reproject_oct_encode(n), -1.0, 1.0) * 127.0));
  return uint(q.x & 255) | (uint(q.y & 255) << 8) | (material << 16);
}

vec3 geometry_normal(uint packed_) {
  ivec2 q = ivec2(int(packed_ << 24) >> 24, int(packed_ << 16) >> 24);
  return oct_decode(clamp(vec2(q) / 127.0, -1.0, 1.0));
}
