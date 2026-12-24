//!use common

// Traversal of the 8-wide compressed BVH (Ylitie, Karras and Laine 2017). Node layout: crates/photon-bvh.
// Read whole: an access costs one bounds check, however much it loads.
struct BvhNode {
  origin: vec3f,
  // Three biased exponents of the grid step, then the inner child mask.
  grid: u32,
  childBase: u32,
  triangleBase: u32,
  info: vec2u,
  x: vec4u,
  y: vec4u,
  z: vec4u,
}

struct BvhTriangle {
  v0: vec3f,
  // Original index.
  id: u32,
  e1: vec3f,
  e2: vec3f,
}

@group(0) @binding(0) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(1) var<storage, read> bvh_triangles: array<BvhTriangle>;

// MAX_DEPTH of the builder. At most one entry is pushed per ancestor of the current node.
const BVH_STACK = 24u;
// Stands in for a zero direction component, whose inverse would give NaN slabs.
const BVH_TINY = 1e-20;
// Widens the exit distance by the rounding of the slab test.
const BVH_SLACK = 1.0000004;
// Never reached. A loop with a constant bound spares the counter Metal gets to prove that it ends.
const BVH_ENDLESS = 0x7fffffffu;

struct BvhRay {
  o: vec3f,
  d: vec3f,
  invD: vec3f,
  tmin: f32,
  // Bit 4, 2, 1 set when the ray goes up x, y, z: the order in which child slots are visited.
  octant: u32,
}

// BVH order index of the last accepted triangle.
var<private> bvh_last: u32;

// Columns v0, e1, e2 of the triangle of the last hit. Read it before tracing again.
fn trace_hit_triangle() -> mat3x3f {
  let triangle = bvh_triangles[bvh_last];
  return mat3x3f(triangle.v0, triangle.e1, triangle.e2);
}

fn trace_closest(o: vec3f, d: vec3f, tmin: f32, tmax: f32) -> Hit {
  var hit = Hit(tmax, 0.0, 0.0, NO_HIT);
  bvh_traverse(bvh_ray(o, d, tmin), false, &hit);
  return hit;
}

fn trace_any(o: vec3f, d: vec3f, tmin: f32, tmax: f32) -> bool {
  var hit = Hit(tmax, 0.0, 0.0, NO_HIT);
  bvh_traverse(bvh_ray(o, d, tmin), true, &hit);
  return hit.tri != NO_HIT;
}

fn bvh_ray(o: vec3f, d: vec3f, tmin: f32) -> BvhRay {
  let invD = 1.0 / select(d, vec3f(BVH_TINY), abs(d) < vec3f(BVH_TINY));
  let up = select(vec3u(0u), vec3u(4u, 2u, 1u), invD > vec3f(0.0));
  return BvhRay(o, d, invD, tmin, up.x | up.y | up.z);
}

fn bvh_traverse(ray: BvhRay, anyHit: bool, hit: ptr<function, Hit>) {
  var stack: array<vec2u, BVH_STACK>;
  var size = 0u;
  // x: index of the first child node. y: children still to visit (bits 24 to 31), inner child mask (bits 0 to 7).
  var group = vec2u(0u, 0x80000000u);
  for (var turn = 0u; turn < BVH_ENDLESS; turn++) {
    let bit = firstLeadingBit(group.y);
    group.y &= ~(1u << bit);
    let slot = (bit - 24u) ^ ray.octant;
    let index = group.x + countOneBits(group.y & ((1u << slot) - 1u));
    if (group.y >= 0x01000000u) {
      stack[size] = group;
      size++;
    }

    let node = bvh_nodes[index];
    let hits = bvh_hit_children(ray, (*hit).t, node);
    group = vec2u(node.childBase, (hits & 0xff000000u) | (node.grid >> 24u));

    var triangles = hits & 0x00ffffffu;
    for (var k = 0u; k < 24u; k++) {
      if (triangles == 0u) {
        break;
      }
      bvh_hit_triangle(ray, node.triangleBase + countTrailingZeros(triangles), hit);
      if (anyHit & ((*hit).tri != NO_HIT)) {
        return;
      }
      triangles &= triangles - 1u;
    }

    if (group.y < 0x01000000u) {
      if (size == 0u) {
        return;
      }
      size--;
      group = stack[size];
    }
  }
}

// One bit per triangle of a hit leaf child, one bit at 24 + visit priority per hit inner child.
fn bvh_hit_children(ray: BvhRay, tmax: f32, node: BvhNode) -> u32 {
  // Times 255, which is exact, since the bytes are unpacked as fractions of it.
  let step = bitcast<vec3f>((vec3u(node.grid, node.grid >> 8u, node.grid >> 16u) & vec3u(255u)) << vec3u(23u)) * 255.0;
  let a = step * ray.invD;
  let b = (node.origin - ray.o) * ray.invD;
  // The plane met first is the low one going up, the high one going down.
  let down = ray.invD < vec3f(0.0);
  let x = node.x;
  let y = node.y;
  let z = node.z;
  let nearX = select(x.xy, x.zw, down.x);
  let farX = select(x.zw, x.xy, down.x);
  let nearY = select(y.xy, y.zw, down.y);
  let farY = select(y.zw, y.xy, down.y);
  let nearZ = select(z.xy, z.zw, down.z);
  let farZ = select(z.zw, z.xy, down.z);

  var hits = vec4u(0u);
  for (var half = 0u; half < 2u; half++) {
    let enter = max(
      max(unpack4x8unorm(nearX[half]) * a.x + b.x, unpack4x8unorm(nearY[half]) * a.y + b.y),
      max(unpack4x8unorm(nearZ[half]) * a.z + b.z, vec4f(ray.tmin)),
    );
    let exit = min(
      min(unpack4x8unorm(farX[half]) * a.x + b.x, unpack4x8unorm(farY[half]) * a.y + b.y),
      min(unpack4x8unorm(farZ[half]) * a.z + b.z, vec4f(tmax)),
    ) * BVH_SLACK;
    // Per child: unary triangle count or 1 in the top 3 bits, bit position in the low 5.
    let child = unpack4xU8(node.info[half]);
    let position = child & vec4u(31u);
    let ordered = select(position, position ^ vec4u(ray.octant), position >= vec4u(24u));
    hits |= select(vec4u(0u), (child >> vec4u(5u)) << ordered, enter <= exit);
  }
  return hits.x | hits.y | hits.z | hits.w;
}

// Möller and Trumbore, both faces. No early exit: lanes of a group would only wait at it.
fn bvh_hit_triangle(ray: BvhRay, index: u32, hit: ptr<function, Hit>) {
  let triangle = bvh_triangles[index];
  let p = cross(ray.d, triangle.e2);
  let det = dot(triangle.e1, p);
  let inverse = 1.0 / det;
  let s = ray.o - triangle.v0;
  let u = dot(s, p) * inverse;
  let q = cross(s, triangle.e1);
  let v = dot(ray.d, q) * inverse;
  let t = dot(triangle.e2, q) * inverse;
  if ((det != 0.0) & (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0) & (t > ray.tmin) & (t < (*hit).t)) {
    *hit = Hit(t, u, v, triangle.id);
    bvh_last = index;
  }
}
