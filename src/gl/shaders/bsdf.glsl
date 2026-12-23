//!use common
// glTF metallic-roughness in the local frame: a GGX interface (reflection, rough dielectric after
// Walter 2007) over a Lambert base, under sheen (Estevez and Kulla 2017) and a clearcoat.
// Known limit: the clearcoat lobe loses multiple scattering.

const float bsdf_SMOOTH_ALPHA = 1e-3;
const float bsdf_COAT_ETA = 1.0 / 1.5;
// Below this, the sheen lobe would reflect more than it receives at grazing angles.
const float bsdf_MIN_SHEEN_ROUGHNESS = 0.3;

// Fit of the directional albedo of white height-correlated GGX. Columns are powers of the roughness.
const mat4 bsdf_FIT = mat4(
  1.45881, -2.23868, 2.81967, -1.0357,
  -2.50164, 8.62518, -10.5984, 4.65589,
  4.92592, -10.6076, 8.88426, -4.28976,
  -4.42702, 6.15972, -13.1644, 15.9197);
const vec4 bsdf_FIT_R4 = vec4(1.53103, -4.20877, 15.4518, -17.9013);

float bsdf_ggx_albedo(float mu, float roughness) {
  float r = clamp(roughness, 0.04, 1.0);
  float c = max(mu, 0.01);
  float x = c / (c + 0.75 * r * r);
  float r2 = r * r;
  vec4 coefficients = bsdf_FIT * vec4(1.0, r, r2, r2 * r) + bsdf_FIT_R4 * (r2 * r2);
  // Biased up a little so that the compensation never creates energy.
  return min(dot(vec4(1.0, x, x * x, x * x * x), coefficients) * 1.003, 1.0);
}

float bsdf_fresnel(float c, float eta) {
  float cosI = max(c, 1e-6);
  float sin2 = eta * eta * (1.0 - cosI * cosI);
  if (sin2 >= 1.0) { return 1.0; }
  float cosT = sqrt(1.0 - sin2);
  float s = (eta * cosI - cosT) / (eta * cosI + cosT);
  float p = (cosI - eta * cosT) / (cosI + eta * cosT);
  return 0.5 * (s * s + p * p);
}

vec3 bsdf_schlick(vec3 f0, float c) {
  float m = clamp(1.0 - c, 0.0, 1.0);
  float m2 = m * m;
  return f0 + (1.0 - f0) * (m2 * m2 * m);
}

// Directional albedo E of the opaque dielectric reflection, compensation included, and its cosine
// average. Constants of scripts/fit-dielectric-albedo.ts.
const mat4 bsdf_ALBEDO_A = mat4(
  -66.5608, 245.106, -293.083, 115.458,
  232.264, -811.59, 1038.16, -458.627,
  -260.329, 959.497, -1369.21, 659.459,
  82.4463, -320.156, 494.501, -247.386);
const mat4 bsdf_ALBEDO_B = mat4(
  -1.03752, 13.0473, -20.5952, 9.59051,
  10.5401, -60.8515, 68.9445, -17.9087,
  -23.8219, 129.671, -252.992, 150.632,
  16.5461, -98.2932, 223.163, -56.4139);
const mat4 bsdf_ALBEDO_C = mat4(
  11.0638, -8.58069, -24.0646, 21.9443,
  27.9824, -290.961, 490.499, -229.133,
  -147.15, 921.736, -1752.09, 969.316,
  133.76, -812.182, 1689.83, -725.976);
const mat4 bsdf_ALBEDO_D = mat4(
  103.829, -392.67, 492.146, -203.245,
  -365.367, 1401.79, -1942.95, 909.008,
  419.483, -1780.67, 2744.16, -1383.31,
  -136.81, 659.571, -1121.45, 613.485);
const mat4 bsdf_ALBEDO_E = mat4(
  4.28388, -39.7941, 72.1379, -36.8588,
  -50.1229, 301.363, -440.089, 189.928,
  122.757, -723.86, 1415.65, -812.101,
  -89.2884, 559.906, -1216.12, 403.773);
const mat4 bsdf_ALBEDO_AVERAGE = mat4(
  -2.75605, 27.998, -51.2447, 25.8613,
  9.0634, -98.6588, 198.644, -107.976,
  0.669862, -2.07708, 2.48251, -0.983456,
  -8.4309, 108.797, -231.582, 131.316);

// The part of the fit that depends on the material only: E = dot(x, a) + F * dot(x, b).
struct bsdf_Interface {
  vec4 a;
  vec4 b;
  float average;
  float roughness;
  // Ratio of indices seen from outside.
  float eta;
};

bsdf_Interface bsdf_interface(float roughness, float eta) {
  float root = (1.0 - eta) / (1.0 + eta);
  float f0 = root * root;
  float r = clamp(roughness, 0.04, 1.0);
  vec4 powers = vec4(1.0, r, r * r, r * r * r);
  vec4 b = (bsdf_ALBEDO_B + bsdf_ALBEDO_C * root + bsdf_ALBEDO_E * sqrt(root)) * powers;
  vec4 a = f0 * ((bsdf_ALBEDO_A + bsdf_ALBEDO_D * root) * powers - b);
  float average = dot(powers, bsdf_ALBEDO_AVERAGE * vec4(f0, root * f0, root, f0 * f0));
  return bsdf_Interface(a, b, clamp(average, 0.0, 1.0), roughness, eta);
}

float bsdf_dielectric_albedo(bsdf_Interface i, float mu) {
  // A mirror-like surface reflects its Fresnel term exactly.
  if (i.roughness * i.roughness < bsdf_SMOOTH_ALPHA) { return bsdf_fresnel(mu, i.eta); }
  float r = clamp(i.roughness, 0.04, 1.0);
  float c = max(mu, 0.01);
  float x = c / (c + 0.75 * r * r);
  vec4 powers = vec4(1.0, x, x * x, x * x * x);
  return clamp(dot(powers, i.a) + bsdf_fresnel(max(mu, 0.25 * r), i.eta) * dot(powers, i.b), 0.0, 1.0);
}

// Energy that one scattering event on rough glass keeps (reflection plus transmission, without eta^2),
// entering (IN) and leaving (OUT). Constants of scripts/fit-dielectric-albedo.ts.
const mat4 bsdf_GLASS_IN_0 = mat4(
  0.802748, -1.9959, 1.97095, 0.202341,
  -1.76157, 19.4629, -24.5683, 7.97021,
  3.09126, -33.5883, 46.0167, -18.6603,
  -1.39814, 14.5069, -18.1414, 8.29188);
const mat4 bsdf_GLASS_IN_1 = mat4(
  -0.0189163, -8.57717, 16.1985, -7.58609,
  -11.9199, 85.4643, -119.448, 42.1564,
  14.013, -60.99, 20.4186, 42.5399,
  -3.09905, -3.13428, 52.4846, -65.2047);
const mat4 bsdf_GLASS_IN_2 = mat4(
  0.453343, 8.13251, -16.7332, 8.10143,
  13.6324, -111.384, 176.985, -73.7246,
  -20.9166, 130.896, -151.941, -0.629553,
  7.41044, -32.429, -19.9658, 120.084);
const mat4 bsdf_GLASS_IN_3 = mat4(
  -0.304284, 5.5052, -7.15784, 2.03392,
  5.85541, -25.4375, 2.97799, 14.8924,
  0.468169, -34.8916, 121.524, -46.0176,
  -4.03836, 32.777, -29.9572, -95.4617);
const mat4 bsdf_GLASS_OUT_0 = mat4(
  -41.2342, 134.919, -142.832, 50.1308,
  -4.83701, -8.19151, 13.7592, -0.858507,
  41.4092, -25.5204, 7.02505, -15.4319,
  -33.866, 107.499, -247.843, 138.766);
const mat4 bsdf_GLASS_OUT_1 = mat4(
  247.932, -617.495, 494.117, -124.282,
  162.71, -1062.32, 1612.36, -715.94,
  -180.86, 426.684, -458.527, 206.652,
  -220.78, 725.327, -32.8972, -353.94);
const mat4 bsdf_GLASS_OUT_2 = mat4(
  -9.12287, 38.3483, -45.6018, 15.9065,
  76.2245, -283.479, 264.692, -50.1027,
  -208.848, 539.228, -91.3018, -262.512,
  216.971, -307.363, -551.744, 636.819);
const mat4 bsdf_GLASS_OUT_3 = mat4(
  41.5053, -133.909, 142.913, -50.5014,
  11.0046, 4.15597, -27.5421, 13.0238,
  -60.403, 18.2358, 63.3265, -29.6323,
  52.195, -78.1591, 143.533, -80.9637);
const mat4 bsdf_GLASS_OUT_4 = mat4(
  -240.833, 590.314, -463.093, 113.622,
  -220.701, 1249.97, -1773.88, 743.145,
  341.075, -759.042, 463.965, -24.8788,
  57.2314, -570.066, 451.032, -54.5769);
const mat4 bsdf_GLASS_OUT_R4 = mat4(
  5.35248, -21.5238, 25.4595, 40.1262,
  160.12, -419.326, 151.145, -122.562,
  -76.424, 28.7567, 370.3, -275.171,
  -11.114, 5.18813, 17.2533, -58.439);
const vec4 bsdf_GLASS_OUT_R4_LAST = vec4(-103.774, 419.806, -400.667, 280.258);

float bsdf_glass_albedo(float mu, float roughness, float eta) {
  bool leaving = eta > 1.0;
  float n = clamp(max(eta, 1.0 / eta), 1.2, 2.5);
  float v = 1.0 - 1.0 / n;
  float r = clamp(roughness, 0.04, 1.0);
  float c = max(mu, 0.01);
  float x = c / (c + 0.75 * r * r);
  vec4 xs = vec4(1.0, x, x * x, x * x * x);
  vec4 rs = vec4(1.0, r, r * r, r * r * r);
  float f = bsdf_fresnel(max(mu, 0.25 * r), leaving ? n : 1.0 / n);
  vec4 k;
  if (leaving) {
    k = (bsdf_GLASS_OUT_0 + bsdf_GLASS_OUT_1 * v + bsdf_GLASS_OUT_2 * (v * v)
      + bsdf_GLASS_OUT_3 * f + bsdf_GLASS_OUT_4 * (f * v)) * rs;
    k += (bsdf_GLASS_OUT_R4 * vec4(1.0, v, v * v, f) + bsdf_GLASS_OUT_R4_LAST * (f * v)) * (rs.z * rs.z);
  } else {
    k = (bsdf_GLASS_IN_0 + bsdf_GLASS_IN_1 * v + bsdf_GLASS_IN_2 * (v * v) + bsdf_GLASS_IN_3 * f) * rs;
  }
  return dot(xs, k);
}

// What rough glass multiplies both of its sides by, to give back the light bouncing between
// microfacets (Turquin 2019). A thin wall mirrors its reflection, so the white albedo is exact.
float bsdf_glass_compensation(Bsdf m, float mu, bool thin, float multi) {
  if (thin) { return 1.0 + multi; }
  // No loss between equal indices, and the fit starts at 1.2.
  float fade = clamp((max(m.eta, 1.0 / m.eta) - 1.1) * 10.0, 0.0, 1.0);
  return mix(1.0, 1.0 / clamp(bsdf_glass_albedo(mu, m.roughness, m.eta), 0.25, 1.0), fade);
}

// Upper bound of the sheen albedo over the allowed roughness range.
float bsdf_sheen_albedo(float mu, float roughness) {
  float r = max(roughness, bsdf_MIN_SHEEN_ROUGHNESS);
  float m = 1.0 - clamp(mu, 0.0, 1.0);
  float m2 = m * m;
  return mix(mix(m2 * m2, m, 0.6 * r), 1.0, 0.19 * r * r);
}

// Curve fit of the shadowing of the Charlie distribution, from the glTF sheen extension.
float bsdf_sheen_curve(float x, float alpha) {
  float t = (1.0 - alpha) * (1.0 - alpha);
  float a = mix(21.5473, 25.3245, t);
  float b = mix(3.82987, 3.32435, t);
  float c = mix(0.19823, 0.16801, t);
  float d = mix(-1.97760, -1.27393, t);
  float e = mix(-4.32054, -4.85967, t);
  return a / (1.0 + b * pow(max(x, 1e-4), c)) + d * x + e;
}

float bsdf_sheen_lambda(float mu, float alpha) {
  if (mu < 0.5) { return exp(bsdf_sheen_curve(mu, alpha)); }
  return exp(2.0 * bsdf_sheen_curve(0.5, alpha) - bsdf_sheen_curve(1.0 - mu, alpha));
}

// f * cos(wi) of a white sheen.
float bsdf_sheen(vec3 wo, vec3 wi, float roughness) {
  float r = max(roughness, bsdf_MIN_SHEEN_ROUGHNESS);
  float alpha = r * r;
  vec3 h = normalize(wo + wi);
  float d = (2.0 + 1.0 / alpha) * pow(max(length(h.xy), 1e-4), 1.0 / alpha) * 0.5 * INV_PI;
  return d / (4.0 * wo.z * (1.0 + bsdf_sheen_lambda(wo.z, alpha) + bsdf_sheen_lambda(wi.z, alpha)));
}

float bsdf_ggx_d(vec3 h, float alpha) {
  float a2 = alpha * alpha;
  float d = dot(h.xy, h.xy) / a2 + h.z * h.z;
  return INV_PI / (a2 * d * d);
}

float bsdf_lambda(vec3 v, float alpha) {
  float z = max(abs(v.z), 1e-7);
  return 0.5 * (sqrt(1.0 + alpha * alpha * dot(v.xy, v.xy) / (z * z)) - 1.0);
}

// Visible normal sampling by spherical caps (Dupuy and Benyoub 2023).
vec3 bsdf_visible_normal(vec3 wo, float alpha, vec2 u) {
  vec3 stretched = normalize(vec3(wo.xy * alpha, wo.z));
  float phi = 2.0 * PI * u.x;
  float z = (1.0 - u.y) * (1.0 + stretched.z) - stretched.z;
  float s = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
  vec3 h = vec3(s * cos(phi), s * sin(phi), z) + stretched;
  return normalize(vec3(h.xy * alpha, h.z));
}

// Everything that depends on the material and wo only.
struct bsdf_View {
  vec3 wo;
  float alpha;
  bool smoothReflect;
  bool smoothTransmit;
  bool thin;
  // Fresnel index ratio of an opaque surface, seen from outside whatever the side.
  float etaOpaque;
  float f0;
  // Turquin 2019: extra reflectance per unit F0 for the light bouncing between microfacets.
  float multi;
  float glass;
  bsdf_Interface base;
  bsdf_Interface varnish;
  // Albedo of the dielectric reflection, of the clearcoat and of the sheen towards wo.
  float dielectric;
  float coat;
  float sheen;
  float sheenStrength;
  float coatAlpha;
  bool smoothCoat;
  // Probabilities of sampling the clearcoat and the GGX lobes, the rest goes to the cosine one.
  float pCoat;
  float pSpec;
};

bsdf_View bsdf_view(Bsdf m, vec3 direction) {
  bsdf_View v;
  v.wo = vec3(direction.xy, max(direction.z, 1e-4));
  float alpha = m.roughness * m.roughness;
  v.alpha = max(alpha, bsdf_SMOOTH_ALPHA);
  v.thin = m.thinWalled != 0u;
  v.smoothReflect = alpha < bsdf_SMOOTH_ALPHA;
  // Refraction between equal indices has no half vector.
  v.smoothTransmit = v.smoothReflect || (!v.thin && abs(m.eta - 1.0) < 1e-3);
  v.etaOpaque = min(m.eta, 1.0 / m.eta);
  float root = (1.0 - v.etaOpaque) / (1.0 + v.etaOpaque);
  v.f0 = root * root;
  v.multi = 1.0 / bsdf_ggx_albedo(v.wo.z, m.roughness) - 1.0;
  v.glass = 1.0;
  if (m.transmission > 0.0 && !v.smoothReflect) {
    v.glass = bsdf_glass_compensation(m, v.wo.z, v.thin, v.multi);
  }
  v.base = bsdf_interface(m.roughness, v.etaOpaque);
  v.dielectric = bsdf_dielectric_albedo(v.base, v.wo.z);
  // Locals start undefined in GLSL, zero in WGSL.
  v.coat = 0.0;
  if (m.clearcoat > 0.0) {
    v.varnish = bsdf_interface(m.clearcoatRoughness, bsdf_COAT_ETA);
    v.coat = bsdf_dielectric_albedo(v.varnish, v.wo.z);
  }
  v.sheen = bsdf_sheen_albedo(v.wo.z, m.sheenRoughness);
  v.sheenStrength = max(m.sheenColor.r, max(m.sheenColor.g, m.sheenColor.b));
  float coatAlpha = m.clearcoatRoughness * m.clearcoatRoughness;
  v.coatAlpha = max(coatAlpha, bsdf_SMOOTH_ALPHA);
  v.smoothCoat = coatAlpha < bsdf_SMOOTH_ALPHA;

  float base = luminance(m.baseColor);
  float metal = luminance(bsdf_schlick(m.baseColor, v.wo.z));
  float coat = m.clearcoat * v.coat;
  float under = (1.0 - coat) * (1.0 - v.sheenStrength * v.sheen);
  float specular = under * mix(mix(v.dielectric, 1.0, m.transmission), metal, m.metallic);
  float diffuse = under * (1.0 - m.metallic) * (1.0 - m.transmission) * (1.0 - v.dielectric) * base;
  float sheen = (1.0 - coat) * luminance(m.sheenColor) * v.sheen;
  float total = max(coat + specular + diffuse + sheen, 1e-6);
  v.pCoat = coat / total;
  v.pSpec = specular / total;
  return v;
}

// What the clearcoat lets through towards both directions. Symmetric, so that layering stays reciprocal.
float bsdf_under_coat(Bsdf m, bsdf_View v, float cosI) {
  if (m.clearcoat <= 0.0) { return 1.0; }
  return 1.0 - m.clearcoat * max(v.coat, bsdf_dielectric_albedo(v.varnish, cosI));
}

float bsdf_under_sheen(Bsdf m, bsdf_View v, float cosI) {
  return 1.0 - v.sheenStrength * max(v.sheen, bsdf_sheen_albedo(cosI, m.sheenRoughness));
}

// The interface at a microfacet seen under cosine c.
struct bsdf_Facet {
  vec3 reflected;
  vec3 transmitted;
  // Probability of following the reflection.
  float pReflect;
};

// Light crosses two faces of a closed glass, and one thin wall: both end up at baseColor.
vec3 bsdf_glass_tint(Bsdf m, bsdf_View v) {
  return v.thin ? m.baseColor : sqrt(m.baseColor);
}

bsdf_Facet bsdf_facet(Bsdf m, bsdf_View v, float c) {
  float opaque = bsdf_fresnel(c, v.etaOpaque);
  float through = 0.0;
  if (m.transmission > 0.0) {
    // A thin wall has two interfaces: the sum of the inner reflections.
    through = v.thin ? 2.0 * opaque / (1.0 + opaque) : bsdf_fresnel(c, m.eta);
  }
  float dielectric = mix(opaque * (1.0 + v.f0 * v.multi), through * v.glass, m.transmission);
  vec3 metal = bsdf_schlick(m.baseColor, c) * (1.0 + m.baseColor * v.multi);
  bsdf_Facet f;
  f.reflected = mix(vec3(dielectric), metal, m.metallic);
  f.transmitted = (1.0 - m.metallic) * m.transmission * (1.0 - through) * v.glass * bsdf_glass_tint(m, v);
  float r = luminance(f.reflected);
  float t = luminance(f.transmitted);
  f.pReflect = r + t > 0.0 ? r / (r + t) : 1.0;
  return f;
}

// Radiance is compressed by refraction, except through a thin wall.
float bsdf_radiance_scale(Bsdf m, bsdf_View v) {
  return v.thin ? 1.0 : m.eta * m.eta;
}

vec4 bsdf_evaluate(Bsdf m, bsdf_View v, vec3 wi) {
  vec3 wo = v.wo;
  float cosI = abs(wi.z);
  if (cosI < 1e-7) { return vec4(0.0); }
  bool reflecting = wi.z > 0.0;
  vec3 value = vec3(0.0);
  float pdf = 0.0;
  vec3 coated = vec3(0.0);
  float underCoat = bsdf_under_coat(m, v, cosI);
  float underSheen = bsdf_under_sheen(m, v, cosI);

  if (reflecting) {
    // What the interface lets in and out, renormalised so that nothing is lost (Kulla and Conty 2017).
    float through = (1.0 - v.dielectric) * (1.0 - bsdf_dielectric_albedo(v.base, cosI)) / max(1.0 - v.base.average, 1e-3);
    value = (1.0 - m.metallic) * (1.0 - m.transmission) * through * underSheen * INV_PI * cosI * m.baseColor;
    pdf = (1.0 - v.pCoat - v.pSpec) * INV_PI * cosI;
    if (v.sheenStrength > 0.0) { value += m.sheenColor * bsdf_sheen(wo, wi, m.sheenRoughness); }
    value *= underCoat;
    if (m.clearcoat > 0.0 && !v.smoothCoat) {
      vec3 h = normalize(wo + wi);
      float density = bsdf_ggx_d(h, v.coatAlpha) / (4.0 * wo.z);
      float lambdaO = bsdf_lambda(wo, v.coatAlpha);
      float f = m.clearcoat * bsdf_fresnel(dot(wo, h), bsdf_COAT_ETA);
      coated = vec3(f * density / (1.0 + lambdaO + bsdf_lambda(wi, v.coatAlpha)));
      pdf += v.pCoat * density / (1.0 + lambdaO);
    }
  }

  if (reflecting ? v.smoothReflect : v.smoothTransmit) { return vec4(value + coated, pdf); }
  // A thin wall transmits the mirror image of the reflection lobe.
  bool refracting = !reflecting && !v.thin;
  vec3 h = normalize(refracting ? m.eta * wo + wi : wo + vec3(wi.xy, cosI));
  h *= h.z < 0.0 ? -1.0 : 1.0;
  float co = dot(wo, h);
  float ci = dot(wi, h);
  if (co <= 0.0 || (refracting && ci >= 0.0)) { return vec4(value + coated, pdf); }

  bsdf_Facet facet = bsdf_facet(m, v, co);
  // Solid angle density of wi over that of a reflection.
  float jacobian = 1.0;
  vec3 lobe = reflecting ? facet.reflected : facet.transmitted;
  if (refracting) {
    float denominator = ci + m.eta * co;
    jacobian = 4.0 * co * -ci / (denominator * denominator);
    lobe *= bsdf_radiance_scale(m, v);
  }
  float density = bsdf_ggx_d(h, v.alpha) * jacobian / (4.0 * wo.z);
  float lambdaO = bsdf_lambda(wo, v.alpha);
  value += lobe * underCoat * underSheen * density / (1.0 + lambdaO + bsdf_lambda(wi, v.alpha));
  pdf += v.pSpec * (reflecting ? facet.pReflect : 1.0 - facet.pReflect) * density / (1.0 + lambdaO);
  return vec4(value + coated, pdf);
}

/// rgb = f * abs(cos(wi)), a = solid angle pdf of bsdf_sample. Delta lobes are not included.
vec4 bsdf_eval(Bsdf m, vec3 wo, vec3 wi) {
  return bsdf_evaluate(m, bsdf_view(m, wo), wi);
}

/// u.xy picks the direction, u.z the lobe.
BsdfSample bsdf_sample(Bsdf m, vec3 wo, vec3 u) {
  bsdf_View v = bsdf_view(m, wo);
  BsdfSample none = BsdfSample(vec3(0.0, 0.0, 1.0), 0.0, vec3(0.0), LOBE_REFLECT);
  vec3 wi;

  if (u.z < v.pCoat) {
    vec3 h = vec3(0.0, 0.0, 1.0);
    if (!v.smoothCoat) { h = bsdf_visible_normal(v.wo, v.coatAlpha, u.xy); }
    wi = reflect(-v.wo, h);
    if (wi.z <= 0.0) { return none; }
    if (v.smoothCoat) {
      float weight = m.clearcoat * bsdf_fresnel(v.wo.z, bsdf_COAT_ETA) / v.pCoat;
      return BsdfSample(wi, v.pCoat, vec3(weight), LOBE_REFLECT | LOBE_DELTA);
    }
  } else if (u.z < v.pCoat + v.pSpec) {
    vec3 h = vec3(0.0, 0.0, 1.0);
    if (!v.smoothReflect) { h = bsdf_visible_normal(v.wo, v.alpha, u.xy); }
    float c = dot(v.wo, h);
    bsdf_Facet facet = bsdf_facet(m, v, c);
    bool reflecting = u.z - v.pCoat < v.pSpec * facet.pReflect;
    wi = reflect(-v.wo, h);
    if (!reflecting) {
      if (v.thin) { wi.z = -wi.z; } else { wi = refract(-v.wo, h, m.eta); }
    }
    if (reflecting ? wi.z <= 0.0 : wi.z >= 0.0) { return none; }
    if (reflecting ? v.smoothReflect : v.smoothTransmit) {
      float p = reflecting ? facet.pReflect : 1.0 - facet.pReflect;
      vec3 value = facet.reflected;
      if (!reflecting) { value = facet.transmitted * bsdf_radiance_scale(m, v); }
      uint side = reflecting ? LOBE_REFLECT : LOBE_TRANSMIT;
      value *= bsdf_under_coat(m, v, abs(wi.z)) * bsdf_under_sheen(m, v, abs(wi.z));
      return BsdfSample(wi, v.pSpec * p, value / (v.pSpec * p), side | LOBE_DELTA);
    }
  } else {
    float radius = sqrt(u.x);
    float phi = 2.0 * PI * u.y;
    wi = vec3(radius * cos(phi), radius * sin(phi), sqrt(1.0 - u.x));
  }

  vec4 e = bsdf_evaluate(m, v, wi);
  if (e.a <= 0.0) { return none; }
  return BsdfSample(wi, e.a, e.rgb / e.a, wi.z > 0.0 ? LOBE_REFLECT : LOBE_TRANSMIT);
}

/// Approximate directional albedo, for the denoiser.
vec3 bsdf_albedo(Bsdf m, vec3 wo) {
  bsdf_View v = bsdf_view(m, wo);
  vec3 metal = bsdf_schlick(m.baseColor, v.wo.z) * (1.0 + m.baseColor * v.multi);
  vec3 opaque = v.dielectric + (1.0 - v.dielectric) * m.baseColor;
  vec3 glass = mix(bsdf_glass_tint(m, v), vec3(1.0), v.dielectric);
  vec3 base = mix(mix(opaque, glass, m.transmission), metal, m.metallic);
  vec3 cloth = m.sheenColor * v.sheen + (1.0 - v.sheenStrength * v.sheen) * base;
  float coat = m.clearcoat * v.coat;
  return min(coat + (1.0 - coat) * cloth, vec3(1.0));
}
