//!use common
//!use rng
//!use bvh
//!use bsdf
//!use env
//!use lights

// The mean of `frame_samples` per draw, whole paths in one invocation: no queue, and state in globals. A pixel whose
// path ends starts its next sample at once, so that the lanes of a SIMD group do not wait for each other.
uniform vec4 camera[4];
uniform ivec2 frame_size;
uniform uint frame_sample;
uniform uint frame_samples;
uniform uint frame_maxBounces;
uniform float frame_clamp;
// Probability that a light sample goes to the environment.
uniform float frame_envProbability;

uniform highp usampler2D pathtrace_triangles;
uniform highp usampler2D pathtrace_vertices;
uniform highp usampler2D pathtrace_materials;
uniform sampler2DArray pathtrace_colour;
uniform sampler2DArray pathtrace_data;

layout(location = 0) out vec4 pathtrace_radiance_out;
layout(location = 1) out vec4 pathtrace_albedo_out;
layout(location = 2) out vec4 pathtrace_normal_out;
layout(location = 3) out vec4 pathtrace_depth_out;

const uint PATHTRACE_MEDIA = 4u;
// Overlapping boundaries crossed by one path before it is given up.
const uint PATHTRACE_FALSE_HITS = 32u;

// Materials of the solids the current path is inside of. The highest index of refraction wins.
uint pathtrace_media[PATHTRACE_MEDIA];
uint pathtrace_media_count;

struct Path {
  vec3 o;
  vec3 d;
  vec3 throughput;
  vec3 radiance;
  // Last scattering vertex and the solid angle pdf of the direction taken there.
  vec3 from_;
  float pdf;
  bool delta;
  uint bounces;
  uint roughBounces;
  uint falseHits;
  // Ray cone, for the texture level of detail.
  float width;
  float spread;
  // Distance from the camera up to the first real hit.
  float distance;
  bool hasSurface;
  uint material;
};

Path path;
// Sums over the samples of the pixel.
vec3 pathtrace_albedo_sum;
vec4 pathtrace_normal_sum;

struct Surface {
  vec3 position;
  // Geometric and shading normals, both on the side of the viewer.
  vec3 faceNormal;
  vec3 normal;
  vec3 geometricNormal;
  bool front;
  bool solid;
  uint material;
  vec3 emissive;
  bool texturedEmitter;
  Bsdf bsdf;
};

// Texel `slot` of the eight of a material, as packMaterials lays them out.
uvec4 pathtrace_texel(uint material, uint slot) {
  return data_texel(pathtrace_materials, 8u * material + slot);
}

float pathtrace_ior(uint material) {
  return uintBitsToFloat(pathtrace_texel(material, 4u).x);
}

// A ray through the pixel: Gaussian filter of radius 1.5 pixels, thin lens.
void pathtrace_start(uvec2 pixel, uint index) {
  // One subpixel offset for the whole image: NO_HIT stands for a pixel that does not exist.
  rng_init(uvec2(NO_HIT), index);
  vec2 jitter = rand2();
  rng_init(pixel, index);
  float radius = 0.5 * sqrt(-2.0 * log(1.0 - jitter.x * 0.98889));
  float angle = 2.0 * PI * jitter.y;
  vec2 uv = (vec2(pixel) + 0.5 + radius * vec2(cos(angle), sin(angle))) / vec2(frame_size);

  Camera view = Camera(
    camera[0].xyz, camera[0].w, camera[1].xyz, camera[1].w, camera[2].xyz, camera[2].w, camera[3].xyz, camera[3].w);
  vec3 origin = view.position;
  vec3 direction = camera_direction(view, uv);
  if (view.lensRadius > 0.0) {
    vec3 focus = origin + direction * view.focusDistance;
    vec2 lens = rand2();
    float r = view.lensRadius * sqrt(lens.x);
    float phi = 2.0 * PI * lens.y;
    origin += r * (cos(phi) * normalize(view.right) + sin(phi) * normalize(view.up));
    direction = focus - origin;
  }

  pathtrace_media_count = 0u;
  path = Path(
    origin, normalize(direction), vec3(1.0), vec3(0.0), vec3(0.0), 0.0, true, 0u, 0u, 0u, 0.0, view.pixelAngle,
    0.0, false, 0u);
}

// Index of refraction of the winning medium, leaving out one entry of `skip`. 0 in the open.
float pathtrace_surrounding(uint skip) {
  float best = 0.0;
  bool skipped = false;
  for (uint i = 0u; i < pathtrace_media_count; i++) {
    if (!skipped && pathtrace_media[i] == skip) {
      skipped = true;
      continue;
    }
    best = max(best, pathtrace_ior(pathtrace_media[i]));
  }
  return best;
}

void pathtrace_cross(uint material, bool entering) {
  if (entering) {
    if (pathtrace_media_count < PATHTRACE_MEDIA) {
      pathtrace_media[pathtrace_media_count] = material;
      pathtrace_media_count++;
    }
    return;
  }
  for (uint i = 0u; i < pathtrace_media_count; i++) {
    if (pathtrace_media[i] == material) {
      pathtrace_media_count--;
      pathtrace_media[i] = pathtrace_media[pathtrace_media_count];
      return;
    }
  }
}

// Beer and Lambert, for the medium that wins along the segment.
void pathtrace_absorb(float distance) {
  uint winner = NO_HIT;
  float best = 0.0;
  for (uint i = 0u; i < pathtrace_media_count; i++) {
    float ior = pathtrace_ior(pathtrace_media[i]);
    if (ior > best) {
      best = ior;
      winner = pathtrace_media[i];
    }
  }
  if (winner == NO_HIT) {
    return;
  }
  vec4 attenuation = uintBitsToFloat(pathtrace_texel(winner, 2u));
  if (attenuation.w <= 0.0) {
    return;
  }
  path.throughput *= pow(max(attenuation.rgb, vec3(1e-6)), vec3(distance / attenuation.w));
}

// Power heuristic: the share of the strategy with pdf a against the one with pdf b.
float pathtrace_power(float a, float b) {
  return a * a / (a * a + b * b);
}

// The shadow ray of the last vertex, traced by the next step, and what it brings if nothing blocks it.
bool pathtrace_shadow;
vec3 pathtrace_shadow_o;
vec3 pathtrace_shadow_d;
float pathtrace_shadow_reach;
vec3 pathtrace_shadow_light;

// Dims bright indirect contributions that would leave fireflies.
vec3 pathtrace_kept(vec3 light, uint roughBounces) {
  vec3 kept = light;
  if (roughBounces >= 2u && frame_clamp > 0.0) {
    kept *= min(1.0, frame_clamp / max(luminance(light), 1e-10));
  }
  // False for NaN as well as for infinity.
  return all(lessThan(abs(kept), vec3(T_MAX))) ? kept : vec3(0.0);
}

void pathtrace_add(vec3 light, uint roughBounces) {
  path.radiance += pathtrace_kept(light, roughBounces);
}

void pathtrace_miss() {
  float weight = 1.0;
  if (!path.delta) {
    weight = pathtrace_power(path.pdf, env_pdf(path.d) * frame_envProbability);
  }
  pathtrace_add(path.throughput * env_radiance(path.d) * weight, path.roughBounces);
}

Surface pathtrace_surface(Hit hit, uvec4 triangle, mat3 corners, vec3 position, vec3 geometricNormal, float eta, bool solid) {
  vec4 base = uintBitsToFloat(pathtrace_texel(triangle.w, 0u));
  vec4 glow = uintBitsToFloat(pathtrace_texel(triangle.w, 1u));
  vec4 sheen = uintBitsToFloat(pathtrace_texel(triangle.w, 3u));
  vec4 coat = uintBitsToFloat(pathtrace_texel(triangle.w, 4u));
  ivec4 textures = ivec4(pathtrace_texel(triangle.w, 5u));
  uvec4 mapping = pathtrace_texel(triangle.w, 6u);

  uvec4 a = data_texel(pathtrace_vertices, triangle.x);
  uvec4 b = data_texel(pathtrace_vertices, triangle.y);
  uvec4 c = data_texel(pathtrace_vertices, triangle.z);
  vec3 w = vec3(1.0 - hit.b1 - hit.b2, hit.b1, hit.b2);
  vec3 normal = normalize(
    w.x * oct_decode(unpackSnorm2x16(a.x)) + w.y * oct_decode(unpackSnorm2x16(b.x)) + w.z * oct_decode(unpackSnorm2x16(c.x)));

  vec3 baseColor = base.rgb;
  float roughness = base.w;
  float metallic = glow.w;
  vec3 emissive = glow.rgb;
  if (any(greaterThanEqual(textures, ivec4(0)))) {
    vec2 uvScale = uintBitsToFloat(mapping.xy);
    vec2 uvA = uintBitsToFloat(a.zw) * uvScale;
    vec2 uvB = uintBitsToFloat(b.zw) * uvScale;
    vec2 uvC = uintBitsToFloat(c.zw) * uvScale;
    vec2 uv = w.x * uvA + w.y * uvB + w.z * uvC;
    // Level of detail of a one texel texture, from the area the ray cone covers in uv.
    float uvArea = abs(determinant(mat2(uvB - uvA, uvC - uvA)));
    float area = length(cross(corners[1], corners[2]));
    // The short side of the footprint: samples are averaged, so blur would cost detail for nothing.
    float level = 0.5 * log2(max(uvArea / area, 1e-20)) + log2(max(path.width, 1e-20));
    float colourLevel = level + log2(float(textureSize(pathtrace_colour, 0).x));
    float dataLevel = level + log2(float(textureSize(pathtrace_data, 0).x));

    if (textures.x >= 0) {
      baseColor *= textureLod(pathtrace_colour, vec3(uv, textures.x), colourLevel).rgb;
    }
    if (textures.w >= 0) {
      emissive *= textureLod(pathtrace_colour, vec3(uv, textures.w), colourLevel).rgb;
    }
    if (textures.y >= 0) {
      vec4 texel = textureLod(pathtrace_data, vec3(uv, textures.y), dataLevel);
      roughness *= texel.g;
      metallic *= texel.b;
    }
    if (textures.z >= 0) {
      vec3 tangent = w.x * oct_decode(unpackSnorm2x16(a.y)) + w.y * oct_decode(unpackSnorm2x16(b.y))
        + w.z * oct_decode(unpackSnorm2x16(c.y));
      vec3 t = normalize(tangent - normal * dot(normal, tangent));
      vec3 bitangent = cross(normal, t) * ((a.y & 1u) != 0u ? -1.0 : 1.0);
      vec3 texel = textureLod(pathtrace_data, vec3(uv, textures.z), dataLevel).xyz * 2.0 - 1.0;
      float scale = uintBitsToFloat(mapping.z);
      normal = normalize(mat3(t, bitangent, normal) * (texel * vec3(scale, scale, 1.0)));
    }
  }

  bool front = dot(path.d, geometricNormal) < 0.0;
  vec3 faceNormal = front ? geometricNormal : -geometricNormal;
  if (dot(normal, faceNormal) < 0.0) {
    normal = -normal;
  }
  // Keeps the viewer above the shading surface, which would otherwise show black fringes.
  vec3 wo = -path.d;
  float below = 0.01 - dot(normal, wo);
  if (below > 0.0) {
    normal = normalize(normal + below * wo);
  }

  Bsdf bsdf = Bsdf(baseColor, roughness, sheen.rgb, sheen.w, metallic, coat.y, coat.z, coat.w, eta, mapping.w);
  return Surface(position, faceNormal, normal, geometricNormal, front, solid, triangle.w, emissive, textures.w >= 0, bsdf);
}

void pathtrace_emission(Surface surface) {
  if (all(lessThanEqual(surface.emissive, vec3(0.0)))) {
    return;
  }
  float weight = 1.0;
  if (!path.delta && !surface.texturedEmitter) {
    float pdf = light_pdf(path.from_, surface.position, surface.geometricNormal, surface.emissive);
    weight = pathtrace_power(path.pdf, pdf * (1.0 - frame_envProbability));
  }
  pathtrace_add(path.throughput * surface.emissive * weight, path.roughBounces);
}

// Nothing but mirror-like lobes: no light sample can reach them.
bool pathtrace_delta_only(Bsdf m) {
  return m.roughness * m.roughness < bsdf_SMOOTH_ALPHA && (m.metallic == 1.0 || m.transmission == 1.0)
    && all(lessThanEqual(m.sheenColor, vec3(0.0)))
    && (m.clearcoat == 0.0 || m.clearcoatRoughness * m.clearcoatRoughness < bsdf_SMOOTH_ALPHA);
}

// Next event estimation: one sample of either the environment or a lamp, and its shadow ray to trace.
void pathtrace_light(Surface surface, mat3 basis, vec3 wo) {
  vec3 wi;
  vec3 radiance;
  float pdf;
  float reach = T_MAX;
  if (rand1() < frame_envProbability) {
    EnvSample light = env_sample(rand3());
    wi = light.dir;
    radiance = light.radiance;
    pdf = light.pdf * frame_envProbability;
  } else {
    LightSample light = light_sample(surface.position, rand3());
    vec3 towards = light.position - surface.position;
    reach = length(towards) * 0.9999;
    wi = normalize(towards);
    radiance = light.radiance;
    pdf = light.pdf * (1.0 - frame_envProbability);
  }
  if (!(pdf > 0.0)) {
    return;
  }
  vec3 local = wi * basis;
  vec4 value = bsdf_eval(surface.bsdf, wo, local);
  float side = dot(wi, surface.faceNormal);
  // The geometry and the shading normal must agree on which side the light is.
  if (value.w <= 0.0 || all(lessThanEqual(value.rgb, vec3(0.0))) || side * local.z <= 0.0) {
    return;
  }
  vec3 origin = offset_ray(surface.position, side > 0.0 ? surface.faceNormal : -surface.faceNormal);
  float weight = pathtrace_power(pdf, value.w) / pdf;
  pathtrace_shadow = true;
  pathtrace_shadow_o = origin;
  pathtrace_shadow_d = wi;
  pathtrace_shadow_reach = reach;
  pathtrace_shadow_light = pathtrace_kept(path.throughput * value.rgb * radiance * weight, path.roughBounces + 1u);
}

bool pathtrace_scatter(Surface surface, mat3 basis, vec3 wo) {
  BsdfSample chosen = bsdf_sample(surface.bsdf, wo, rand3());
  bool delta = (chosen.lobe & LOBE_DELTA) != 0u;
  if (!(chosen.pdf > 0.0)) {
    return false;
  }

  vec3 wi = normalize(basis * chosen.wi);
  bool transmitted = (chosen.lobe & LOBE_TRANSMIT) != 0u;
  // A direction the shading normal allows but the geometry does not would leak light.
  if ((dot(wi, surface.faceNormal) > 0.0) == transmitted) {
    return false;
  }
  if (transmitted && surface.solid) {
    pathtrace_cross(surface.material, surface.front);
  }

  path.throughput *= chosen.weight;
  path.from_ = surface.position;
  path.pdf = chosen.pdf;
  path.delta = delta;
  if (!delta) {
    path.roughBounces++;
    path.spread += 0.25 * surface.bsdf.roughness;
  }
  path.o = offset_ray(surface.position, transmitted ? -surface.faceNormal : surface.faceNormal);
  path.d = wi;
  path.bounces++;

  // Russian roulette.
  if (path.bounces < 3u) {
    return true;
  }
  vec3 t = path.throughput;
  float survival = min(max(t.r, max(t.g, t.b)), 0.95);
  if (!(rand1() < survival)) {
    return false;
  }
  path.throughput /= survival;
  return true;
}

// Traces the pending shadow ray, and one segment if the path goes on. False once the path is over.
bool pathtrace_step(bool alive) {
  bool shadow = pathtrace_shadow;
  pathtrace_shadow = false;
  bool occluded = bvh_trace(
    shadow, pathtrace_shadow_o, pathtrace_shadow_d, pathtrace_shadow_reach, alive, path.o, path.d);
  if (shadow && !occluded) {
    path.radiance += pathtrace_shadow_light;
  }
  if (!alive) {
    return false;
  }
  Hit hit = bvh_hit;
  if (hit.tri == NO_HIT) {
    pathtrace_miss();
    return false;
  }
  pathtrace_absorb(hit.t);
  path.width += path.spread * hit.t;
  if (!path.hasSurface) {
    path.distance += hit.t;
  }

  uvec4 triangle = data_texel(pathtrace_triangles, hit.tri);
  mat3 corners = trace_hit_triangle();
  vec3 position = corners[0] + hit.b1 * corners[1] + hit.b2 * corners[2];
  vec3 geometricNormal = normalize(cross(corners[1], corners[2]));
  bool front = dot(path.d, geometricNormal) < 0.0;

  // Where solids overlap only the boundary of the one with the highest index is real.
  uint material = triangle.w;
  vec4 optics = uintBitsToFloat(pathtrace_texel(material, 4u));
  bool solid = optics.y > 0.0 && pathtrace_texel(material, 6u).w == 0u;
  float ior = optics.x;
  float around = pathtrace_surrounding(front || !solid ? NO_HIT : material);
  if (solid && around >= ior) {
    pathtrace_cross(material, front);
    path.o = offset_ray(position, front ? -geometricNormal : geometricNormal);
    path.falseHits++;
    return path.falseHits <= PATHTRACE_FALSE_HITS;
  }
  // Ratio of the index on the side of the ray to the one behind the surface.
  float eta = front || !solid ? max(around, 1.0) / ior : ior / max(around, 1.0);

  Surface surface = pathtrace_surface(hit, triangle, corners, position, geometricNormal, eta, solid);
  mat3 basis = frame_from_normal(surface.normal);
  vec3 wo = -path.d * basis;
  if (!path.hasSurface) {
    path.hasSurface = true;
    path.material = material;
    // Guides of the first hit, like depth, and free of chance: the denoiser divides by the albedo and multiplies back.
    pathtrace_normal_sum += vec4(surface.normal, surface.bsdf.roughness);
    vec3 albedo = vec3(1.0);
    if (!pathtrace_delta_only(surface.bsdf)) {
      albedo = bsdf_albedo(surface.bsdf, wo);
    }
    pathtrace_albedo_sum += albedo;
  }
  pathtrace_emission(surface);
  if (path.bounces >= frame_maxBounces) {
    return false;
  }

  pathtrace_light(surface, basis, wo);
  return pathtrace_scatter(surface, basis, wo);
}

void main() {
  uvec2 pixel = uvec2(gl_FragCoord.xy);
  vec3 radiance = vec3(0.0);
  float squares = 0.0;
  vec4 depth = vec4(-1.0, 0.0, 0.0, 0.0);
  uint done = 0u;
  pathtrace_start(pixel, frame_sample);
  bool alive = true;
  while (done < frame_samples) {
    alive = pathtrace_step(alive);
    // A path that ends still has its last shadow ray to trace.
    if (alive || pathtrace_shadow) {
      continue;
    }
    // The sky, and a path given up before any surface.
    if (!path.hasSurface) {
      pathtrace_albedo_sum += vec3(1.0);
    } else if (done == 0u) {
      depth.xy = vec2(path.distance, float(path.material));
    }
    vec3 light = min(path.radiance, vec3(65000.0));
    float lum = luminance(light);
    radiance += light;
    squares += min(lum * lum, 65000.0);
    done++;
    if (done < frame_samples) {
      pathtrace_start(pixel, frame_sample + done);
      alive = true;
    }
  }
  float weight = 1.0 / float(frame_samples);
  // a: mean squared luminance of a sample, for the variance of the mean.
  pathtrace_radiance_out = vec4(radiance, squares) * weight;
  pathtrace_albedo_out = vec4(pathtrace_albedo_sum * weight, 1.0);
  pathtrace_normal_out = pathtrace_normal_sum * weight;
  pathtrace_depth_out = depth;
}
