//!use common

// Storage buffers are textures this wide, one texel per vec4u: `DATA_WIDTH` in scene.ts.
uvec4 data_texel(highp usampler2D data, uint index) {
  return texelFetch(data, ivec2(index & 2047u, index >> 11u), 0);
}

uniform highp usampler2D bvh_nodes;
uniform highp usampler2D bvh_triangles;

// MAX_DEPTH of the builder. At most one entry is pushed per ancestor of the current node.
const uint BVH_STACK = 24u;
// Stands in for a zero direction component, whose inverse would give NaN slabs.
const float BVH_TINY = 1e-20;
// Widens the exit distance by the rounding of the slab test.
const float BVH_SLACK = 1.0000004;

struct BvhRay {
  vec3 o;
  vec3 d;
  vec3 invD;
  float tmin;
  // Bit 4, 2, 1 set when the ray goes up x, y, z: the order in which child slots are visited.
  uint octant;
};

// BVH order index of the last accepted triangle, and the hit of the current traversal.
uint bvh_last;
Hit bvh_hit;

// Columns v0, e1, e2 of the triangle of the last hit. Read it before tracing again.
mat3 trace_hit_triangle() {
  uint at = 3u * bvh_last;
  return mat3(
    uintBitsToFloat(data_texel(bvh_triangles, at).xyz),
    uintBitsToFloat(data_texel(bvh_triangles, at + 1u).xyz),
    uintBitsToFloat(data_texel(bvh_triangles, at + 2u).xyz));
}

BvhRay bvh_ray(vec3 o, vec3 d, float tmin) {
  vec3 invD = 1.0 / mix(d, vec3(BVH_TINY), lessThan(abs(d), vec3(BVH_TINY)));
  uvec3 up = uvec3(greaterThan(invD, vec3(0.0))) * uvec3(4u, 2u, 1u);
  return BvhRay(o, d, invD, tmin, up.x | up.y | up.z);
}

// Index of the highest set bit of a non zero value of at most 24 bits, exact as a float.
uint bvh_top_bit(uint bits) {
  return (floatBitsToUint(float(bits)) >> 23u) - 127u;
}

uint bvh_count_bits(uint bits) {
  bits -= (bits >> 1u) & 0x55u;
  bits = (bits & 0x33u) + ((bits >> 2u) & 0x33u);
  return (bits + (bits >> 4u)) & 0x0fu;
}

// One bit per triangle of a hit leaf child, one bit at 24 + visit priority per hit inner child.
uint bvh_hit_children(BvhRay ray, uvec4 header, uvec2 info, uvec4 x, uvec4 y, uvec4 z) {
  vec3 size = uintBitsToFloat(((header.www >> uvec3(0u, 8u, 16u)) & 255u) << 23u);
  vec3 a = size * ray.invD;
  vec3 b = (uintBitsToFloat(header.xyz) - ray.o) * ray.invD;
  // The plane met first is the low one going up, the high one going down.
  bvec3 down = lessThan(ray.invD, vec3(0.0));
  uvec2 nearX = down.x ? x.zw : x.xy;
  uvec2 farX = down.x ? x.xy : x.zw;
  uvec2 nearY = down.y ? y.zw : y.xy;
  uvec2 farY = down.y ? y.xy : y.zw;
  uvec2 nearZ = down.z ? z.zw : z.xy;
  uvec2 farZ = down.z ? z.xy : z.zw;

  uvec4 shifts = uvec4(0u, 8u, 16u, 24u);
  uvec4 hits = uvec4(0u);
  for (int side = 0; side < 2; side++) {
    vec4 enter = max(
      max(vec4((uvec4(nearX[side]) >> shifts) & 255u) * a.x + b.x, vec4((uvec4(nearY[side]) >> shifts) & 255u) * a.y + b.y),
      max(vec4((uvec4(nearZ[side]) >> shifts) & 255u) * a.z + b.z, vec4(ray.tmin)));
    vec4 leave = min(
      min(vec4((uvec4(farX[side]) >> shifts) & 255u) * a.x + b.x, vec4((uvec4(farY[side]) >> shifts) & 255u) * a.y + b.y),
      min(vec4((uvec4(farZ[side]) >> shifts) & 255u) * a.z + b.z, vec4(bvh_hit.t))) * BVH_SLACK;
    // Per child: unary triangle count or 1 in the top 3 bits, bit position in the low 5.
    uvec4 child = (uvec4(info[side]) >> shifts) & 255u;
    uvec4 position = child & 31u;
    uvec4 ordered = position ^ (uvec4(greaterThanEqual(position, uvec4(24u))) * ray.octant);
    hits |= ((child >> 5u) << ordered) * uvec4(lessThanEqual(enter, leave));
  }
  return hits.x | hits.y | hits.z | hits.w;
}

// Möller and Trumbore, both faces.
void bvh_hit_triangle(BvhRay ray, uint index) {
  uvec4 v0 = data_texel(bvh_triangles, 3u * index);
  vec3 e1 = uintBitsToFloat(data_texel(bvh_triangles, 3u * index + 1u).xyz);
  vec3 e2 = uintBitsToFloat(data_texel(bvh_triangles, 3u * index + 2u).xyz);
  vec3 p = cross(ray.d, e2);
  // No test for a zero determinant, unlike the WGSL: the infinities it gives fail the bounds below, and the branch costs.
  float inverted = 1.0 / dot(e1, p);
  vec3 s = ray.o - uintBitsToFloat(v0.xyz);
  float u = dot(s, p) * inverted;
  vec3 q = cross(s, e1);
  float v = dot(ray.d, q) * inverted;
  float t = dot(e2, q) * inverted;
  if (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t > ray.tmin && t < bvh_hit.t) {
    bvh_hit = Hit(t, u, v, v0.w);
    bvh_last = index;
  }
}

// A global: a local array is zeroed again at each traversal.
uvec2 bvh_stack[BVH_STACK];

// The shadow ray of the last vertex, then the closest hit of the next segment, in one loop: a lane goes on to its
// second ray while the others of its SIMD group are still on their first. Returns whether the shadow ray is blocked.
bool bvh_trace(bool shadow, vec3 shadow_o, vec3 shadow_d, float reach, bool closest, vec3 o, vec3 d) {
  BvhRay ray;
  if (shadow) {
    ray = bvh_ray(shadow_o, shadow_d, 0.0);
  } else {
    ray = bvh_ray(o, d, 0.0);
  }
  bvh_hit = Hit(shadow ? reach : T_MAX, 0.0, 0.0, NO_HIT);
  bool occluded = false;
  uint size = 0u;
  // x: index of the first child node. y: children still to visit (bits 24 to 31), inner child mask (bits 0 to 7).
  uvec2 group = uvec2(0u, 0x80000000u);
  while (true) {
    uint bit = bvh_top_bit(group.y >> 24u) + 24u;
    group.y &= ~(1u << bit);
    uint slot = (bit - 24u) ^ ray.octant;
    uint node = 5u * (group.x + bvh_count_bits(group.y & ((1u << slot) - 1u)));
    if (group.y >= 0x01000000u) {
      bvh_stack[size] = group;
      size++;
    }

    uvec4 header = data_texel(bvh_nodes, node);
    uvec4 links = data_texel(bvh_nodes, node + 1u);
    uint hits = bvh_hit_children(
      ray, header, links.zw,
      data_texel(bvh_nodes, node + 2u), data_texel(bvh_nodes, node + 3u), data_texel(bvh_nodes, node + 4u));
    group = uvec2(links.x, (hits & 0xff000000u) | (header.w >> 24u));

    uint triangles = hits & 0x00ffffffu;
    while (triangles != 0u) {
      // The lowest set bit, alone.
      bvh_hit_triangle(ray, links.y + bvh_top_bit(triangles & (~triangles + 1u)));
      // Any hit will do for a shadow ray.
      if (shadow && bvh_hit.tri != NO_HIT) {
        group.y = 0u;
        size = 0u;
        break;
      }
      triangles &= triangles - 1u;
    }

    if (group.y >= 0x01000000u) {
      continue;
    }
    if (size != 0u) {
      size--;
      group = bvh_stack[size];
      continue;
    }
    if (!shadow) {
      return occluded;
    }
    occluded = bvh_hit.tri != NO_HIT;
    if (!closest) {
      return occluded;
    }
    shadow = false;
    ray = bvh_ray(o, d, 0.0);
    bvh_hit = Hit(T_MAX, 0.0, 0.0, NO_HIT);
    group = uvec2(0u, 0x80000000u);
  }
}
