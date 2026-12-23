//!use common
//!use rng
//!use bvh
//!use bsdf
//!use env
//!use lights

struct Frame {
  camera: Camera,
  previousCamera: Camera,
  size: vec2u,
  firstSample: u32,
  samples: u32,
  maxBounces: u32,
  clampValue: f32,
  // Probability that a light sample goes to the environment.
  envProbability: f32,
}

@group(0) @binding(2) var<storage, read> pathtrace_triangles: array<vec4u>;
@group(0) @binding(3) var<storage, read> pathtrace_vertices: array<vec4u>;
@group(0) @binding(4) var<storage, read> pathtrace_materials: array<Material>;
@group(0) @binding(10) var pathtrace_colour: texture_2d_array<f32>;
@group(0) @binding(11) var pathtrace_data: texture_2d_array<f32>;
@group(0) @binding(12) var pathtrace_sampler: sampler;

@group(1) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(1) var pathtrace_radiance_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(2) var pathtrace_albedo_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(3) var pathtrace_normal_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(4) var pathtrace_depth_out: texture_storage_2d<rg32float, write>;

const PATHTRACE_MEDIA = 4u;
// Overlapping boundaries crossed by one path before it is given up.
const PATHTRACE_FALSE_HITS = 32u;

// Materials of the solids the current path is inside of. The highest index of refraction wins.
var<private> pathtrace_media: array<u32, PATHTRACE_MEDIA>;
var<private> pathtrace_media_count: u32;

struct Path {
  o: vec3f,
  d: vec3f,
  throughput: vec3f,
  radiance: vec3f,
  // Last scattering vertex and the solid angle pdf of the direction taken there.
  from_: vec3f,
  pdf: f32,
  delta: bool,
  bounces: u32,
  roughBounces: u32,
  falseHits: u32,
  // Ray cone, for the texture level of detail.
  width: f32,
  spread: f32,
  // Distance from the camera up to the first real hit.
  distance: f32,
  hasSurface: bool,
  material: u32,
  // Index of the sample within the frame.
  sample: u32,
  // Like radiance, sums over the samples of the pixel so far.
  albedo: vec3f,
  normal: vec4f,
}

struct Surface {
  position: vec3f,
  // Geometric and shading normals, both on the side of the viewer.
  faceNormal: vec3f,
  normal: vec3f,
  geometricNormal: vec3f,
  front: bool,
  solid: bool,
  material: u32,
  emissive: vec3f,
  texturedEmitter: bool,
  bsdf: Bsdf,
}

// A path between two dispatches. Paths that end leave no hole: the next dispatch only runs the survivors, so
// that no lane waits for the longest path of its group.
struct State {
  o: vec3f,
  width: f32,
  d: vec3f,
  spread: f32,
  throughput: vec3f,
  pdf: f32,
  radiance: vec3f,
  distance: f32,
  from_: vec3f,
  // material, sample << 16.
  what: u32,
  albedo: vec3f,
  // bounces, roughBounces << 8, falseHits << 16, then delta, hasSurface and the media count.
  flags: u32,
  normal: vec4f,
  pixel: u32,
  seed: u32,
  // Four 16 bit material indices.
  media: vec2u,
}

struct Queue {
  count: atomic<u32>,
  states: array<State>,
}

@group(2) @binding(0) var<storage, read_write> pathtrace_waiting: Queue;
@group(2) @binding(1) var<storage, read_write> pathtrace_survivors: Queue;
@group(2) @binding(2) var<storage, read_write> pathtrace_dispatch: array<u32, 3>;

// Paths per workgroup of an indirect dispatch: its single row of 65535 groups then holds a 4K image.
const PATHTRACE_GROUP = 128u;

@compute @workgroup_size(8, 8)
fn pathtrace_first(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= frame.size)) {
    return;
  }
  var path = pathtrace_start(id.xy, 0u);
  pathtrace_advance(&path, id.xy);
}

@compute @workgroup_size(PATHTRACE_GROUP)
fn pathtrace_next(@builtin(global_invocation_id) id: vec3u) {
  let index = id.x;
  if (index >= atomicLoad(&pathtrace_waiting.count)) {
    return;
  }
  var path: Path;
  let pixel = pathtrace_load(index, &path);
  pathtrace_advance(&path, pixel);
}

// Takes what is still waiting to the end of every sample.
@compute @workgroup_size(PATHTRACE_GROUP)
fn pathtrace_last(@builtin(global_invocation_id) id: vec3u) {
  let index = id.x;
  if (index >= atomicLoad(&pathtrace_waiting.count)) {
    return;
  }
  var path: Path;
  let pixel = pathtrace_load(index, &path);
  loop {
    if (!pathtrace_step(&path) && !pathtrace_next_sample(&path, pixel)) {
      break;
    }
  }
}

// Sizes the next dispatch from the survivors and empties the queue they will replace.
@compute @workgroup_size(1)
fn pathtrace_prepare() {
  // Never a second row: the tracing is far slower over a two dimensional dispatch.
  let groups = (atomicLoad(&pathtrace_survivors.count) + PATHTRACE_GROUP - 1u) / PATHTRACE_GROUP;
  pathtrace_dispatch = array(groups, 1u, 1u);
  atomicStore(&pathtrace_waiting.count, 0u);
}

// One segment, then back to the queue unless the pixel is done. Kept apart from the loop of the last
// dispatch: the compiler does far worse with one function for both.
fn pathtrace_advance(path: ptr<function, Path>, pixel: vec2u) {
  if (pathtrace_step(path) || pathtrace_next_sample(path, pixel)) {
    pathtrace_save(path, pixel);
  }
}

// Closes a sample. The last one writes the pixel, the others start the next one on top of the sums.
fn pathtrace_next_sample(path: ptr<function, Path>, pixel: vec2u) -> bool {
  // The sky, and a path given up before any surface.
  if (!(*path).hasSurface) {
    (*path).albedo += vec3f(1.0);
  }
  if ((*path).sample == 0u) {
    var depth = vec2f(-1.0, 0.0);
    if ((*path).hasSurface) {
      depth = vec2f((*path).distance, f32((*path).material));
    }
    textureStore(pathtrace_depth_out, pixel, vec4f(depth, 0.0, 0.0));
  }
  let index = (*path).sample + 1u;
  if (index == frame.samples) {
    let weight = 1.0 / f32(frame.samples);
    textureStore(pathtrace_radiance_out, pixel, vec4f(min((*path).radiance * weight, vec3f(65000.0)), 1.0));
    textureStore(pathtrace_albedo_out, pixel, vec4f((*path).albedo * weight, 1.0));
    textureStore(pathtrace_normal_out, pixel, (*path).normal * weight);
    return false;
  }
  let done = *path;
  *path = pathtrace_start(pixel, index);
  (*path).radiance = done.radiance;
  (*path).albedo = done.albedo;
  (*path).normal = done.normal;
  return true;
}

fn pathtrace_save(path: ptr<function, Path>, pixel: vec2u) {
  let p = *path;
  let flags = p.bounces | (p.roughBounces << 8u) | (p.falseHits << 16u) | (u32(p.delta) << 24u)
    | (u32(p.hasSurface) << 25u) | (pathtrace_media_count << 26u);
  let media = vec2u(pathtrace_media[0] | (pathtrace_media[1] << 16u), pathtrace_media[2] | (pathtrace_media[3] << 16u));
  pathtrace_survivors.states[atomicAdd(&pathtrace_survivors.count, 1u)] = State(
    p.o, p.width, p.d, p.spread, p.throughput, p.pdf, p.radiance, p.distance, p.from_, p.material | (p.sample << 16u),
    p.albedo, flags, p.normal, pixel.x | (pixel.y << 16u), rng_seed, media,
  );
}

fn pathtrace_load(index: u32, path: ptr<function, Path>) -> vec2u {
  let s = pathtrace_waiting.states[index];
  *path = Path(
    s.o, s.d, s.throughput, s.radiance, s.from_, s.pdf, (s.flags & (1u << 24u)) != 0u,
    s.flags & 255u, (s.flags >> 8u) & 255u, (s.flags >> 16u) & 255u, s.width, s.spread, s.distance,
    (s.flags & (1u << 25u)) != 0u, s.what & 0xffffu, s.what >> 16u, s.albedo, s.normal,
  );
  pathtrace_media_count = s.flags >> 26u;
  pathtrace_media = array(s.media.x & 0xffffu, s.media.x >> 16u, s.media.y & 0xffffu, s.media.y >> 16u);
  rng_seed = s.seed;
  rng_index = frame.firstSample + (s.what >> 16u);
  return vec2u(s.pixel & 0xffffu, s.pixel >> 16u);
}

// A ray through the pixel: Gaussian filter of radius 1.5 pixels, thin lens.
fn pathtrace_start(pixel: vec2u, index: u32) -> Path {
  // One subpixel offset for the whole image, as temporal antialiasing does: drawn pixel by pixel, it dots
  // every outline at low sample counts. NO_HIT stands for a pixel that does not exist.
  rng_init(vec2u(NO_HIT), frame.firstSample + index);
  let jitter = rand2();
  rng_init(pixel, frame.firstSample + index);
  let radius = 0.5 * sqrt(-2.0 * log(1.0 - jitter.x * 0.98889));
  let angle = 2.0 * PI * jitter.y;
  let uv = (vec2f(pixel) + 0.5 + radius * vec2f(cos(angle), sin(angle))) / vec2f(frame.size);

  let camera = frame.camera;
  var origin = camera.position;
  var direction = camera_direction(camera, uv);
  if (camera.lensRadius > 0.0) {
    let focus = origin + direction * camera.focusDistance;
    let lens = rand2();
    let r = camera.lensRadius * sqrt(lens.x);
    let phi = 2.0 * PI * lens.y;
    origin += r * (cos(phi) * normalize(camera.right) + sin(phi) * normalize(camera.up));
    direction = focus - origin;
  }

  pathtrace_media_count = 0u;
  var path: Path;
  path.o = origin;
  path.d = normalize(direction);
  path.throughput = vec3f(1.0);
  path.delta = true;
  path.spread = camera.pixelAngle;
  path.sample = index;
  return path;
}

// Traces one segment. False once the path is over.
fn pathtrace_step(path: ptr<function, Path>) -> bool {
  let hit = trace_closest((*path).o, (*path).d, 0.0, T_MAX);
  if (hit.tri == NO_HIT) {
    pathtrace_miss(path);
    return false;
  }
  pathtrace_absorb(path, hit.t);
  (*path).width += (*path).spread * hit.t;
  if (!(*path).hasSurface) {
    (*path).distance += hit.t;
  }

  let triangle = pathtrace_triangles[hit.tri];
  let corners = trace_hit_triangle();
  let position = corners[0] + hit.b1 * corners[1] + hit.b2 * corners[2];
  let geometricNormal = normalize(cross(corners[1], corners[2]));
  let front = dot((*path).d, geometricNormal) < 0.0;

  // Where solids overlap only the boundary of the one with the highest index is real.
  let material = triangle.w;
  let solid = pathtrace_materials[material].transmission > 0.0 && pathtrace_materials[material].thinWalled == 0u;
  let ior = pathtrace_materials[material].ior;
  let around = pathtrace_surrounding(select(material, NO_HIT, front || !solid));
  if (solid && around >= ior) {
    pathtrace_cross(material, front);
    (*path).o = offset_ray(position, select(geometricNormal, -geometricNormal, front));
    (*path).falseHits++;
    return (*path).falseHits <= PATHTRACE_FALSE_HITS;
  }
  // Ratio of the index on the side of the ray to the one behind the surface.
  let eta = select(ior / max(around, 1.0), max(around, 1.0) / ior, front || !solid);

  let surface = pathtrace_surface(path, hit, triangle, corners, position, geometricNormal, eta, solid);
  let basis = frame_from_normal(surface.normal);
  let wo = -(*path).d * basis;
  if (!(*path).hasSurface) {
    (*path).hasSurface = true;
    (*path).material = material;
    // Guides of the first hit, like depth, and free of chance: the denoiser divides by the albedo and multiplies back.
    (*path).normal += vec4f(surface.normal, surface.bsdf.roughness);
    var albedo = vec3f(1.0);
    if (!pathtrace_delta_only(surface.bsdf)) {
      albedo = bsdf_albedo(surface.bsdf, wo);
    }
    (*path).albedo += albedo;
  }
  pathtrace_emission(path, surface);
  if ((*path).bounces >= frame.maxBounces) {
    return false;
  }

  pathtrace_light(path, surface, basis, wo);
  return pathtrace_scatter(path, surface, basis, wo);
}

// Index of refraction of the winning medium, leaving out one entry of `skip`. 0 in the open.
fn pathtrace_surrounding(skip: u32) -> f32 {
  var best = 0.0;
  var skipped = false;
  for (var i = 0u; i < pathtrace_media_count; i++) {
    if (!skipped && pathtrace_media[i] == skip) {
      skipped = true;
      continue;
    }
    best = max(best, pathtrace_materials[pathtrace_media[i]].ior);
  }
  return best;
}

fn pathtrace_cross(material: u32, entering: bool) {
  if (entering) {
    if (pathtrace_media_count < PATHTRACE_MEDIA) {
      pathtrace_media[pathtrace_media_count] = material;
      pathtrace_media_count++;
    }
    return;
  }
  for (var i = 0u; i < pathtrace_media_count; i++) {
    if (pathtrace_media[i] == material) {
      pathtrace_media_count--;
      pathtrace_media[i] = pathtrace_media[pathtrace_media_count];
      return;
    }
  }
}

// Beer and Lambert, for the medium that wins along the segment.
fn pathtrace_absorb(path: ptr<function, Path>, distance: f32) {
  var winner = NO_HIT;
  var best = 0.0;
  for (var i = 0u; i < pathtrace_media_count; i++) {
    let ior = pathtrace_materials[pathtrace_media[i]].ior;
    if (ior > best) {
      best = ior;
      winner = pathtrace_media[i];
    }
  }
  if (winner == NO_HIT || pathtrace_materials[winner].attenuationDistance <= 0.0) {
    return;
  }
  let colour = max(pathtrace_materials[winner].attenuationColor, vec3f(1e-6));
  (*path).throughput *= pow(colour, vec3f(distance / pathtrace_materials[winner].attenuationDistance));
}

fn pathtrace_miss(path: ptr<function, Path>) {
  var weight = 1.0;
  if (!(*path).delta) {
    weight = pathtrace_bsdf_weight((*path).pdf, env_pdf((*path).d) * frame.envProbability);
  }
  pathtrace_add(path, (*path).throughput * env_radiance((*path).d) * weight, (*path).roughBounces);
}

fn pathtrace_surface(
  path: ptr<function, Path>,
  hit: Hit,
  triangle: vec4u,
  corners: mat3x3f,
  position: vec3f,
  geometricNormal: vec3f,
  eta: f32,
  solid: bool,
) -> Surface {
  let material = pathtrace_materials[triangle.w];
  let a = pathtrace_vertices[triangle.x];
  let b = pathtrace_vertices[triangle.y];
  let c = pathtrace_vertices[triangle.z];
  let w = vec3f(1.0 - hit.b1 - hit.b2, hit.b1, hit.b2);
  var normal = normalize(
    w.x * oct_decode(unpack2x16snorm(a.x)) + w.y * oct_decode(unpack2x16snorm(b.x)) + w.z * oct_decode(unpack2x16snorm(c.x)),
  );

  var baseColor = material.baseColor;
  var roughness = material.roughness;
  var metallic = material.metallic;
  var emissive = material.emissive;
  let textures = vec4i(material.baseColorTexture, material.metallicRoughnessTexture, material.normalTexture, material.emissiveTexture);
  if (any(textures >= vec4i(0))) {
    let uvA = bitcast<vec2f>(a.zw) * material.uvScale;
    let uvB = bitcast<vec2f>(b.zw) * material.uvScale;
    let uvC = bitcast<vec2f>(c.zw) * material.uvScale;
    let uv = w.x * uvA + w.y * uvB + w.z * uvC;
    // Level of detail of a one texel texture, from the area the ray cone covers in uv.
    let uvArea = abs(determinant(mat2x2f(uvB - uvA, uvC - uvA)));
    let area = length(cross(corners[1], corners[2]));
    // The short side of the footprint: samples are averaged, so blur would cost detail for nothing.
    let level = 0.5 * log2(max(uvArea / area, 1e-20)) + log2(max((*path).width, 1e-20));
    let colourLevel = level + log2(f32(textureDimensions(pathtrace_colour).x));
    let dataLevel = level + log2(f32(textureDimensions(pathtrace_data).x));

    if (textures.x >= 0) {
      baseColor *= textureSampleLevel(pathtrace_colour, pathtrace_sampler, uv, textures.x, colourLevel).rgb;
    }
    if (textures.w >= 0) {
      emissive *= textureSampleLevel(pathtrace_colour, pathtrace_sampler, uv, textures.w, colourLevel).rgb;
    }
    if (textures.y >= 0) {
      let texel = textureSampleLevel(pathtrace_data, pathtrace_sampler, uv, textures.y, dataLevel);
      roughness *= texel.g;
      metallic *= texel.b;
    }
    if (textures.z >= 0) {
      let tangent = w.x * oct_decode(unpack2x16snorm(a.y)) + w.y * oct_decode(unpack2x16snorm(b.y)) + w.z * oct_decode(unpack2x16snorm(c.y));
      let t = normalize(tangent - normal * dot(normal, tangent));
      let bitangent = cross(normal, t) * select(1.0, -1.0, (a.y & 1u) != 0u);
      let texel = textureSampleLevel(pathtrace_data, pathtrace_sampler, uv, textures.z, dataLevel).xyz * 2.0 - 1.0;
      normal = normalize(mat3x3f(t, bitangent, normal) * (texel * vec3f(material.normalScale, material.normalScale, 1.0)));
    }
  }

  let front = dot((*path).d, geometricNormal) < 0.0;
  let faceNormal = select(-geometricNormal, geometricNormal, front);
  if (dot(normal, faceNormal) < 0.0) {
    normal = -normal;
  }
  // Keeps the viewer above the shading surface, which would otherwise show black fringes.
  let wo = -(*path).d;
  let below = 0.01 - dot(normal, wo);
  if (below > 0.0) {
    normal = normalize(normal + below * wo);
  }

  let bsdf = Bsdf(
    baseColor, roughness, material.sheenColor, material.sheenRoughness, metallic, material.transmission,
    material.clearcoat, material.clearcoatRoughness, eta, material.thinWalled,
  );
  return Surface(
    position, faceNormal, normal, geometricNormal, front, solid, triangle.w, emissive, textures.w >= 0, bsdf,
  );
}

// Power heuristic: the share of the strategy with pdf a against the one with pdf b.
fn pathtrace_power(a: f32, b: f32) -> f32 {
  return a * a / (a * a + b * b);
}

fn pathtrace_nee_weight(a: f32, b: f32) -> f32 {
  return pathtrace_power(a, b);
}

fn pathtrace_bsdf_weight(a: f32, b: f32) -> f32 {
  return pathtrace_power(a, b);
}

fn pathtrace_emission(path: ptr<function, Path>, surface: Surface) {
  if (all(surface.emissive <= vec3f(0.0))) {
    return;
  }
  var weight = 1.0;
  if (!(*path).delta && !surface.texturedEmitter) {
    let pdf = light_pdf((*path).from_, surface.position, surface.geometricNormal, surface.emissive);
    weight = pathtrace_bsdf_weight((*path).pdf, pdf * (1.0 - frame.envProbability));
  }
  pathtrace_add(path, (*path).throughput * surface.emissive * weight, (*path).roughBounces);
}

// Nothing but mirror-like lobes: no light sample can reach them.
fn pathtrace_delta_only(m: Bsdf) -> bool {
  return m.roughness * m.roughness < bsdf_SMOOTH_ALPHA && (m.metallic == 1.0 || m.transmission == 1.0)
    && all(m.sheenColor <= vec3f(0.0)) && (m.clearcoat == 0.0 || m.clearcoatRoughness * m.clearcoatRoughness < bsdf_SMOOTH_ALPHA);
}

// Next event estimation: one sample of either the environment or a lamp, and its shadow ray.
fn pathtrace_light(path: ptr<function, Path>, surface: Surface, basis: mat3x3f, wo: vec3f) {
  var wi: vec3f;
  var radiance: vec3f;
  var pdf: f32;
  var reach = T_MAX;
  if (rand1() < frame.envProbability) {
    let light = env_sample(rand3());
    wi = light.dir;
    radiance = light.radiance;
    pdf = light.pdf * frame.envProbability;
  } else {
    let light = light_sample(surface.position, rand3());
    let towards = light.position - surface.position;
    reach = length(towards) * 0.9999;
    wi = normalize(towards);
    radiance = light.radiance;
    pdf = light.pdf * (1.0 - frame.envProbability);
  }
  if (!(pdf > 0.0)) {
    return;
  }
  let local = wi * basis;
  let value = bsdf_eval(surface.bsdf, wo, local);
  let side = dot(wi, surface.faceNormal);
  // The geometry and the shading normal must agree on which side the light is.
  if (value.w <= 0.0 || all(value.rgb <= vec3f(0.0)) || side * local.z <= 0.0) {
    return;
  }
  let origin = offset_ray(surface.position, select(-surface.faceNormal, surface.faceNormal, side > 0.0));
  if (trace_any(origin, wi, 0.0, reach)) {
    return;
  }
  let weight = pathtrace_nee_weight(pdf, value.w) / pdf;
  pathtrace_add(path, (*path).throughput * value.rgb * radiance * weight, (*path).roughBounces + 1u);
}

fn pathtrace_scatter(path: ptr<function, Path>, surface: Surface, basis: mat3x3f, wo: vec3f) -> bool {
  let chosen = bsdf_sample(surface.bsdf, wo, rand3());
  let delta = (chosen.lobe & LOBE_DELTA) != 0u;
  if (!(chosen.pdf > 0.0)) {
    return false;
  }

  let wi = normalize(basis * chosen.wi);
  let transmitted = (chosen.lobe & LOBE_TRANSMIT) != 0u;
  // A direction the shading normal allows but the geometry does not would leak light.
  if ((dot(wi, surface.faceNormal) > 0.0) == transmitted) {
    return false;
  }
  if (transmitted && surface.solid) {
    pathtrace_cross(surface.material, surface.front);
  }

  (*path).throughput *= chosen.weight;
  (*path).from_ = surface.position;
  (*path).pdf = chosen.pdf;
  (*path).delta = delta;
  if (!delta) {
    (*path).roughBounces++;
    (*path).spread += 0.25 * surface.bsdf.roughness;
  }
  (*path).o = offset_ray(surface.position, select(surface.faceNormal, -surface.faceNormal, transmitted));
  (*path).d = wi;
  (*path).bounces++;

  // Russian roulette.
  if ((*path).bounces < 3u) {
    return true;
  }
  let t = (*path).throughput;
  let survival = min(max(t.r, max(t.g, t.b)), 0.95);
  if (!(rand1() < survival)) {
    return false;
  }
  (*path).throughput /= survival;
  return true;
}

// Adds light to the path, dimming bright indirect contributions that would leave fireflies.
fn pathtrace_add(path: ptr<function, Path>, light: vec3f, roughBounces: u32) {
  var kept = light;
  if (roughBounces >= 2u && frame.clampValue > 0.0) {
    kept *= min(1.0, frame.clampValue / max(luminance(light), 1e-10));
  }
  // False for NaN as well as for infinity.
  if (all(abs(kept) < vec3f(T_MAX))) {
    (*path).radiance += kept;
  }
}
