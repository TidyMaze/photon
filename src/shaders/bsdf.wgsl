//!use common
// glTF metallic-roughness in the local frame: a GGX interface (reflection, rough dielectric after
// Walter 2007) over a Lambert base, under sheen (Estevez and Kulla 2017) and a clearcoat.
// Known limit: the clearcoat lobe loses multiple scattering.

const bsdf_SMOOTH_ALPHA = 1e-3;
const bsdf_COAT_ETA = 1.0 / 1.5;
// Below this, the sheen lobe would reflect more than it receives at grazing angles.
const bsdf_MIN_SHEEN_ROUGHNESS = 0.3;

// Fit of the directional albedo of white height-correlated GGX. Columns are powers of the roughness.
const bsdf_FIT = mat4x4f(
  1.45881, -2.23868, 2.81967, -1.0357,
  -2.50164, 8.62518, -10.5984, 4.65589,
  4.92592, -10.6076, 8.88426, -4.28976,
  -4.42702, 6.15972, -13.1644, 15.9197);
const bsdf_FIT_R4 = vec4f(1.53103, -4.20877, 15.4518, -17.9013);

fn bsdf_ggx_albedo(mu: f32, roughness: f32) -> f32 {
  let r = clamp(roughness, 0.04, 1.0);
  let c = max(mu, 0.01);
  let x = c / (c + 0.75 * r * r);
  let r2 = r * r;
  let coefficients = bsdf_FIT * vec4f(1.0, r, r2, r2 * r) + bsdf_FIT_R4 * (r2 * r2);
  // Biased up a little so that the compensation never creates energy.
  return min(dot(vec4f(1.0, x, x * x, x * x * x), coefficients) * 1.003, 1.0);
}

fn bsdf_fresnel(c: f32, eta: f32) -> f32 {
  let cosI = max(c, 1e-6);
  let sin2 = eta * eta * (1.0 - cosI * cosI);
  if (sin2 >= 1.0) { return 1.0; }
  let cosT = sqrt(1.0 - sin2);
  let s = (eta * cosI - cosT) / (eta * cosI + cosT);
  let p = (cosI - eta * cosT) / (cosI + eta * cosT);
  return 0.5 * (s * s + p * p);
}

fn bsdf_schlick(f0: vec3f, c: f32) -> vec3f {
  let m = saturate(1.0 - c);
  let m2 = m * m;
  return f0 + (1.0 - f0) * (m2 * m2 * m);
}

// Directional albedo E of the opaque dielectric reflection, compensation included, and its cosine
// average. Constants of scripts/fit-dielectric-albedo.ts.
const bsdf_ALBEDO_A = mat4x4f(
  -66.5608, 245.106, -293.083, 115.458,
  232.264, -811.59, 1038.16, -458.627,
  -260.329, 959.497, -1369.21, 659.459,
  82.4463, -320.156, 494.501, -247.386);
const bsdf_ALBEDO_B = mat4x4f(
  -1.03752, 13.0473, -20.5952, 9.59051,
  10.5401, -60.8515, 68.9445, -17.9087,
  -23.8219, 129.671, -252.992, 150.632,
  16.5461, -98.2932, 223.163, -56.4139);
const bsdf_ALBEDO_C = mat4x4f(
  11.0638, -8.58069, -24.0646, 21.9443,
  27.9824, -290.961, 490.499, -229.133,
  -147.15, 921.736, -1752.09, 969.316,
  133.76, -812.182, 1689.83, -725.976);
const bsdf_ALBEDO_D = mat4x4f(
  103.829, -392.67, 492.146, -203.245,
  -365.367, 1401.79, -1942.95, 909.008,
  419.483, -1780.67, 2744.16, -1383.31,
  -136.81, 659.571, -1121.45, 613.485);
const bsdf_ALBEDO_E = mat4x4f(
  4.28388, -39.7941, 72.1379, -36.8588,
  -50.1229, 301.363, -440.089, 189.928,
  122.757, -723.86, 1415.65, -812.101,
  -89.2884, 559.906, -1216.12, 403.773);
const bsdf_ALBEDO_AVERAGE = mat4x4f(
  -2.75605, 27.998, -51.2447, 25.8613,
  9.0634, -98.6588, 198.644, -107.976,
  0.669862, -2.07708, 2.48251, -0.983456,
  -8.4309, 108.797, -231.582, 131.316);

// The part of the fit that depends on the material only: E = dot(x, a) + F * dot(x, b).
struct bsdf_Interface {
  a: vec4f,
  b: vec4f,
  average: f32,
  roughness: f32,
  // Ratio of indices seen from outside.
  eta: f32,
}

fn bsdf_interface(roughness: f32, eta: f32) -> bsdf_Interface {
  let root = (1.0 - eta) / (1.0 + eta);
  let f0 = root * root;
  let r = clamp(roughness, 0.04, 1.0);
  let powers = vec4f(1.0, r, r * r, r * r * r);
  let b = (bsdf_ALBEDO_B + bsdf_ALBEDO_C * root + bsdf_ALBEDO_E * sqrt(root)) * powers;
  let a = f0 * ((bsdf_ALBEDO_A + bsdf_ALBEDO_D * root) * powers - b);
  let average = dot(powers, bsdf_ALBEDO_AVERAGE * vec4f(f0, root * f0, root, f0 * f0));
  return bsdf_Interface(a, b, saturate(average), roughness, eta);
}

fn bsdf_dielectric_albedo(i: bsdf_Interface, mu: f32) -> f32 {
  // A mirror-like surface reflects its Fresnel term exactly.
  if (i.roughness * i.roughness < bsdf_SMOOTH_ALPHA) { return bsdf_fresnel(mu, i.eta); }
  let r = clamp(i.roughness, 0.04, 1.0);
  let c = max(mu, 0.01);
  let x = c / (c + 0.75 * r * r);
  let powers = vec4f(1.0, x, x * x, x * x * x);
  return saturate(dot(powers, i.a) + bsdf_fresnel(max(mu, 0.25 * r), i.eta) * dot(powers, i.b));
}

// Energy that one scattering event on rough glass keeps (reflection plus transmission, without eta^2),
// entering (IN) and leaving (OUT). Constants of scripts/fit-dielectric-albedo.ts.
const bsdf_GLASS_IN_0 = mat4x4f(
  0.802748, -1.9959, 1.97095, 0.202341,
  -1.76157, 19.4629, -24.5683, 7.97021,
  3.09126, -33.5883, 46.0167, -18.6603,
  -1.39814, 14.5069, -18.1414, 8.29188);
const bsdf_GLASS_IN_1 = mat4x4f(
  -0.0189163, -8.57717, 16.1985, -7.58609,
  -11.9199, 85.4643, -119.448, 42.1564,
  14.013, -60.99, 20.4186, 42.5399,
  -3.09905, -3.13428, 52.4846, -65.2047);
const bsdf_GLASS_IN_2 = mat4x4f(
  0.453343, 8.13251, -16.7332, 8.10143,
  13.6324, -111.384, 176.985, -73.7246,
  -20.9166, 130.896, -151.941, -0.629553,
  7.41044, -32.429, -19.9658, 120.084);
const bsdf_GLASS_IN_3 = mat4x4f(
  -0.304284, 5.5052, -7.15784, 2.03392,
  5.85541, -25.4375, 2.97799, 14.8924,
  0.468169, -34.8916, 121.524, -46.0176,
  -4.03836, 32.777, -29.9572, -95.4617);
const bsdf_GLASS_OUT_0 = mat4x4f(
  -41.2342, 134.919, -142.832, 50.1308,
  -4.83701, -8.19151, 13.7592, -0.858507,
  41.4092, -25.5204, 7.02505, -15.4319,
  -33.866, 107.499, -247.843, 138.766);
const bsdf_GLASS_OUT_1 = mat4x4f(
  247.932, -617.495, 494.117, -124.282,
  162.71, -1062.32, 1612.36, -715.94,
  -180.86, 426.684, -458.527, 206.652,
  -220.78, 725.327, -32.8972, -353.94);
const bsdf_GLASS_OUT_2 = mat4x4f(
  -9.12287, 38.3483, -45.6018, 15.9065,
  76.2245, -283.479, 264.692, -50.1027,
  -208.848, 539.228, -91.3018, -262.512,
  216.971, -307.363, -551.744, 636.819);
const bsdf_GLASS_OUT_3 = mat4x4f(
  41.5053, -133.909, 142.913, -50.5014,
  11.0046, 4.15597, -27.5421, 13.0238,
  -60.403, 18.2358, 63.3265, -29.6323,
  52.195, -78.1591, 143.533, -80.9637);
const bsdf_GLASS_OUT_4 = mat4x4f(
  -240.833, 590.314, -463.093, 113.622,
  -220.701, 1249.97, -1773.88, 743.145,
  341.075, -759.042, 463.965, -24.8788,
  57.2314, -570.066, 451.032, -54.5769);
const bsdf_GLASS_OUT_R4 = mat4x4f(
  5.35248, -21.5238, 25.4595, 40.1262,
  160.12, -419.326, 151.145, -122.562,
  -76.424, 28.7567, 370.3, -275.171,
  -11.114, 5.18813, 17.2533, -58.439);
const bsdf_GLASS_OUT_R4_LAST = vec4f(-103.774, 419.806, -400.667, 280.258);

fn bsdf_glass_albedo(mu: f32, roughness: f32, eta: f32) -> f32 {
  let leaving = eta > 1.0;
  let n = clamp(max(eta, 1.0 / eta), 1.2, 2.5);
  let v = 1.0 - 1.0 / n;
  let r = clamp(roughness, 0.04, 1.0);
  let c = max(mu, 0.01);
  let x = c / (c + 0.75 * r * r);
  let xs = vec4f(1.0, x, x * x, x * x * x);
  let rs = vec4f(1.0, r, r * r, r * r * r);
  let f = bsdf_fresnel(max(mu, 0.25 * r), select(1.0 / n, n, leaving));
  var k: vec4f;
  if (leaving) {
    k = (bsdf_GLASS_OUT_0 + bsdf_GLASS_OUT_1 * v + bsdf_GLASS_OUT_2 * (v * v)
      + bsdf_GLASS_OUT_3 * f + bsdf_GLASS_OUT_4 * (f * v)) * rs;
    k += (bsdf_GLASS_OUT_R4 * vec4f(1.0, v, v * v, f) + bsdf_GLASS_OUT_R4_LAST * (f * v)) * (rs.z * rs.z);
  } else {
    k = (bsdf_GLASS_IN_0 + bsdf_GLASS_IN_1 * v + bsdf_GLASS_IN_2 * (v * v) + bsdf_GLASS_IN_3 * f) * rs;
  }
  return dot(xs, k);
}

// What rough glass multiplies both of its sides by, to give back the light bouncing between
// microfacets (Turquin 2019). A thin wall mirrors its reflection, so the white albedo is exact.
fn bsdf_glass_compensation(m: Bsdf, mu: f32, thin: bool, multi: f32) -> f32 {
  if (thin) { return 1.0 + multi; }
  // No loss between equal indices, and the fit starts at 1.2.
  let fade = saturate((max(m.eta, 1.0 / m.eta) - 1.1) * 10.0);
  return mix(1.0, 1.0 / clamp(bsdf_glass_albedo(mu, m.roughness, m.eta), 0.25, 1.0), fade);
}

// Upper bound of the sheen albedo over the allowed roughness range.
fn bsdf_sheen_albedo(mu: f32, roughness: f32) -> f32 {
  let r = max(roughness, bsdf_MIN_SHEEN_ROUGHNESS);
  let m = 1.0 - saturate(mu);
  let m2 = m * m;
  return mix(mix(m2 * m2, m, 0.6 * r), 1.0, 0.19 * r * r);
}

// Curve fit of the shadowing of the Charlie distribution, from the glTF sheen extension.
fn bsdf_sheen_curve(x: f32, alpha: f32) -> f32 {
  let t = (1.0 - alpha) * (1.0 - alpha);
  let a = mix(21.5473, 25.3245, t);
  let b = mix(3.82987, 3.32435, t);
  let c = mix(0.19823, 0.16801, t);
  let d = mix(-1.97760, -1.27393, t);
  let e = mix(-4.32054, -4.85967, t);
  return a / (1.0 + b * pow(max(x, 1e-4), c)) + d * x + e;
}

fn bsdf_sheen_lambda(mu: f32, alpha: f32) -> f32 {
  if (mu < 0.5) { return exp(bsdf_sheen_curve(mu, alpha)); }
  return exp(2.0 * bsdf_sheen_curve(0.5, alpha) - bsdf_sheen_curve(1.0 - mu, alpha));
}

// f * cos(wi) of a white sheen.
fn bsdf_sheen(wo: vec3f, wi: vec3f, roughness: f32) -> f32 {
  let r = max(roughness, bsdf_MIN_SHEEN_ROUGHNESS);
  let alpha = r * r;
  let h = normalize(wo + wi);
  let d = (2.0 + 1.0 / alpha) * pow(max(length(h.xy), 1e-4), 1.0 / alpha) * 0.5 * INV_PI;
  return d / (4.0 * wo.z * (1.0 + bsdf_sheen_lambda(wo.z, alpha) + bsdf_sheen_lambda(wi.z, alpha)));
}

fn bsdf_ggx_d(h: vec3f, alpha: f32) -> f32 {
  let a2 = alpha * alpha;
  let d = dot(h.xy, h.xy) / a2 + h.z * h.z;
  return INV_PI / (a2 * d * d);
}

fn bsdf_lambda(v: vec3f, alpha: f32) -> f32 {
  let z = max(abs(v.z), 1e-7);
  return 0.5 * (sqrt(1.0 + alpha * alpha * dot(v.xy, v.xy) / (z * z)) - 1.0);
}

// Visible normal sampling by spherical caps (Dupuy and Benyoub 2023).
fn bsdf_visible_normal(wo: vec3f, alpha: f32, u: vec2f) -> vec3f {
  let stretched = normalize(vec3f(wo.xy * alpha, wo.z));
  let phi = 2.0 * PI * u.x;
  let z = (1.0 - u.y) * (1.0 + stretched.z) - stretched.z;
  let s = sqrt(saturate(1.0 - z * z));
  let h = vec3f(s * cos(phi), s * sin(phi), z) + stretched;
  return normalize(vec3f(h.xy * alpha, h.z));
}

// Everything that depends on the material and wo only.
struct bsdf_View {
  wo: vec3f,
  alpha: f32,
  smoothReflect: bool,
  smoothTransmit: bool,
  thin: bool,
  // Fresnel index ratio of an opaque surface, seen from outside whatever the side.
  etaOpaque: f32,
  f0: f32,
  // Turquin 2019: extra reflectance per unit F0 for the light bouncing between microfacets.
  multi: f32,
  glass: f32,
  base: bsdf_Interface,
  varnish: bsdf_Interface,
  // Albedo of the dielectric reflection, of the clearcoat and of the sheen towards wo.
  dielectric: f32,
  coat: f32,
  sheen: f32,
  sheenStrength: f32,
  coatAlpha: f32,
  smoothCoat: bool,
  // Probabilities of sampling the clearcoat and the GGX lobes, the rest goes to the cosine one.
  pCoat: f32,
  pSpec: f32,
}

fn bsdf_view(m: Bsdf, direction: vec3f) -> bsdf_View {
  var v: bsdf_View;
  v.wo = vec3f(direction.xy, max(direction.z, 1e-4));
  let alpha = m.roughness * m.roughness;
  v.alpha = max(alpha, bsdf_SMOOTH_ALPHA);
  v.thin = m.thinWalled != 0u;
  v.smoothReflect = alpha < bsdf_SMOOTH_ALPHA;
  // Refraction between equal indices has no half vector.
  v.smoothTransmit = v.smoothReflect || (!v.thin && abs(m.eta - 1.0) < 1e-3);
  v.etaOpaque = min(m.eta, 1.0 / m.eta);
  let root = (1.0 - v.etaOpaque) / (1.0 + v.etaOpaque);
  v.f0 = root * root;
  v.multi = 1.0 / bsdf_ggx_albedo(v.wo.z, m.roughness) - 1.0;
  v.glass = 1.0;
  if (m.transmission > 0.0 && !v.smoothReflect) {
    v.glass = bsdf_glass_compensation(m, v.wo.z, v.thin, v.multi);
  }
  v.base = bsdf_interface(m.roughness, v.etaOpaque);
  v.dielectric = bsdf_dielectric_albedo(v.base, v.wo.z);
  if (m.clearcoat > 0.0) {
    v.varnish = bsdf_interface(m.clearcoatRoughness, bsdf_COAT_ETA);
    v.coat = bsdf_dielectric_albedo(v.varnish, v.wo.z);
  }
  v.sheen = bsdf_sheen_albedo(v.wo.z, m.sheenRoughness);
  v.sheenStrength = max(m.sheenColor.r, max(m.sheenColor.g, m.sheenColor.b));
  let coatAlpha = m.clearcoatRoughness * m.clearcoatRoughness;
  v.coatAlpha = max(coatAlpha, bsdf_SMOOTH_ALPHA);
  v.smoothCoat = coatAlpha < bsdf_SMOOTH_ALPHA;

  let base = luminance(m.baseColor);
  let metal = luminance(bsdf_schlick(m.baseColor, v.wo.z));
  let coat = m.clearcoat * v.coat;
  let under = (1.0 - coat) * (1.0 - v.sheenStrength * v.sheen);
  let specular = under * mix(mix(v.dielectric, 1.0, m.transmission), metal, m.metallic);
  let diffuse = under * (1.0 - m.metallic) * (1.0 - m.transmission) * (1.0 - v.dielectric) * base;
  let sheen = (1.0 - coat) * luminance(m.sheenColor) * v.sheen;
  let total = max(coat + specular + diffuse + sheen, 1e-6);
  v.pCoat = coat / total;
  v.pSpec = specular / total;
  return v;
}

// What the clearcoat lets through towards both directions. Symmetric, so that layering stays reciprocal.
fn bsdf_under_coat(m: Bsdf, v: bsdf_View, cosI: f32) -> f32 {
  if (m.clearcoat <= 0.0) { return 1.0; }
  return 1.0 - m.clearcoat * max(v.coat, bsdf_dielectric_albedo(v.varnish, cosI));
}

fn bsdf_under_sheen(m: Bsdf, v: bsdf_View, cosI: f32) -> f32 {
  return 1.0 - v.sheenStrength * max(v.sheen, bsdf_sheen_albedo(cosI, m.sheenRoughness));
}

// The interface at a microfacet seen under cosine c.
struct bsdf_Facet {
  reflect: vec3f,
  transmit: vec3f,
  // Probability of following the reflection.
  pReflect: f32,
}

// Light crosses two faces of a closed glass, and one thin wall: both end up at baseColor.
fn bsdf_glass_tint(m: Bsdf, v: bsdf_View) -> vec3f {
  return select(sqrt(m.baseColor), m.baseColor, v.thin);
}

fn bsdf_facet(m: Bsdf, v: bsdf_View, c: f32) -> bsdf_Facet {
  let opaque = bsdf_fresnel(c, v.etaOpaque);
  var through = 0.0;
  if (m.transmission > 0.0) {
    // A thin wall has two interfaces: the sum of the inner reflections.
    through = select(bsdf_fresnel(c, m.eta), 2.0 * opaque / (1.0 + opaque), v.thin);
  }
  let dielectric = mix(opaque * (1.0 + v.f0 * v.multi), through * v.glass, m.transmission);
  let metal = bsdf_schlick(m.baseColor, c) * (1.0 + m.baseColor * v.multi);
  var f: bsdf_Facet;
  f.reflect = mix(vec3f(dielectric), metal, m.metallic);
  f.transmit = (1.0 - m.metallic) * m.transmission * (1.0 - through) * v.glass * bsdf_glass_tint(m, v);
  let r = luminance(f.reflect);
  let t = luminance(f.transmit);
  f.pReflect = select(1.0, r / (r + t), r + t > 0.0);
  return f;
}

// Radiance is compressed by refraction, except through a thin wall.
fn bsdf_radiance_scale(m: Bsdf, v: bsdf_View) -> f32 {
  return select(m.eta * m.eta, 1.0, v.thin);
}

fn bsdf_evaluate(m: Bsdf, v: bsdf_View, wi: vec3f) -> vec4f {
  let wo = v.wo;
  let cosI = abs(wi.z);
  if (cosI < 1e-7) { return vec4f(0.0); }
  let reflecting = wi.z > 0.0;
  var value = vec3f(0.0);
  var pdf = 0.0;
  var coated = vec3f(0.0);
  let underCoat = bsdf_under_coat(m, v, cosI);
  let underSheen = bsdf_under_sheen(m, v, cosI);

  if (reflecting) {
    // What the interface lets in and out, renormalised so that nothing is lost (Kulla and Conty 2017).
    let through = (1.0 - v.dielectric) * (1.0 - bsdf_dielectric_albedo(v.base, cosI)) / max(1.0 - v.base.average, 1e-3);
    value = (1.0 - m.metallic) * (1.0 - m.transmission) * through * underSheen * INV_PI * cosI * m.baseColor;
    pdf = (1.0 - v.pCoat - v.pSpec) * INV_PI * cosI;
    if (v.sheenStrength > 0.0) { value += m.sheenColor * bsdf_sheen(wo, wi, m.sheenRoughness); }
    value *= underCoat;
    if (m.clearcoat > 0.0 && !v.smoothCoat) {
      let h = normalize(wo + wi);
      let density = bsdf_ggx_d(h, v.coatAlpha) / (4.0 * wo.z);
      let lambdaO = bsdf_lambda(wo, v.coatAlpha);
      let f = m.clearcoat * bsdf_fresnel(dot(wo, h), bsdf_COAT_ETA);
      coated = vec3f(f * density / (1.0 + lambdaO + bsdf_lambda(wi, v.coatAlpha)));
      pdf += v.pCoat * density / (1.0 + lambdaO);
    }
  }

  if (select(v.smoothTransmit, v.smoothReflect, reflecting)) { return vec4f(value + coated, pdf); }
  // A thin wall transmits the mirror image of the reflection lobe.
  let refracting = !reflecting && !v.thin;
  var h = normalize(select(wo + vec3f(wi.xy, cosI), m.eta * wo + wi, refracting));
  h *= select(1.0, -1.0, h.z < 0.0);
  let co = dot(wo, h);
  let ci = dot(wi, h);
  if (co <= 0.0 || (refracting && ci >= 0.0)) { return vec4f(value + coated, pdf); }

  let facet = bsdf_facet(m, v, co);
  // Solid angle density of wi over that of a reflection.
  var jacobian = 1.0;
  var lobe = select(facet.transmit, facet.reflect, reflecting);
  if (refracting) {
    let denominator = ci + m.eta * co;
    jacobian = 4.0 * co * -ci / (denominator * denominator);
    lobe *= bsdf_radiance_scale(m, v);
  }
  let density = bsdf_ggx_d(h, v.alpha) * jacobian / (4.0 * wo.z);
  let lambdaO = bsdf_lambda(wo, v.alpha);
  value += lobe * underCoat * underSheen * density / (1.0 + lambdaO + bsdf_lambda(wi, v.alpha));
  pdf += v.pSpec * select(1.0 - facet.pReflect, facet.pReflect, reflecting) * density / (1.0 + lambdaO);
  return vec4f(value + coated, pdf);
}

/// rgb = f * abs(cos(wi)), a = solid angle pdf of bsdf_sample. Delta lobes are not included.
fn bsdf_eval(m: Bsdf, wo: vec3f, wi: vec3f) -> vec4f {
  return bsdf_evaluate(m, bsdf_view(m, wo), wi);
}

/// u.xy picks the direction, u.z the lobe.
fn bsdf_sample(m: Bsdf, wo: vec3f, u: vec3f) -> BsdfSample {
  let v = bsdf_view(m, wo);
  let none = BsdfSample(vec3f(0.0, 0.0, 1.0), 0.0, vec3f(0.0), LOBE_REFLECT);
  var wi: vec3f;

  if (u.z < v.pCoat) {
    var h = vec3f(0.0, 0.0, 1.0);
    if (!v.smoothCoat) { h = bsdf_visible_normal(v.wo, v.coatAlpha, u.xy); }
    wi = reflect(-v.wo, h);
    if (wi.z <= 0.0) { return none; }
    if (v.smoothCoat) {
      let weight = m.clearcoat * bsdf_fresnel(v.wo.z, bsdf_COAT_ETA) / v.pCoat;
      return BsdfSample(wi, v.pCoat, vec3f(weight), LOBE_REFLECT | LOBE_DELTA);
    }
  } else if (u.z < v.pCoat + v.pSpec) {
    var h = vec3f(0.0, 0.0, 1.0);
    if (!v.smoothReflect) { h = bsdf_visible_normal(v.wo, v.alpha, u.xy); }
    let c = dot(v.wo, h);
    let facet = bsdf_facet(m, v, c);
    let reflecting = u.z - v.pCoat < v.pSpec * facet.pReflect;
    wi = reflect(-v.wo, h);
    if (!reflecting) {
      if (v.thin) { wi.z = -wi.z; } else { wi = refract(-v.wo, h, m.eta); }
    }
    if (select(wi.z >= 0.0, wi.z <= 0.0, reflecting)) { return none; }
    if (select(v.smoothTransmit, v.smoothReflect, reflecting)) {
      let p = select(1.0 - facet.pReflect, facet.pReflect, reflecting);
      var value = facet.reflect;
      if (!reflecting) { value = facet.transmit * bsdf_radiance_scale(m, v); }
      let side = select(LOBE_TRANSMIT, LOBE_REFLECT, reflecting);
      value *= bsdf_under_coat(m, v, abs(wi.z)) * bsdf_under_sheen(m, v, abs(wi.z));
      return BsdfSample(wi, v.pSpec * p, value / (v.pSpec * p), side | LOBE_DELTA);
    }
  } else {
    let radius = sqrt(u.x);
    let phi = 2.0 * PI * u.y;
    wi = vec3f(radius * cos(phi), radius * sin(phi), sqrt(1.0 - u.x));
  }

  let e = bsdf_evaluate(m, v, wi);
  if (e.a <= 0.0) { return none; }
  return BsdfSample(wi, e.a, e.rgb / e.a, select(LOBE_TRANSMIT, LOBE_REFLECT, wi.z > 0.0));
}

/// Approximate directional albedo, for the denoiser.
fn bsdf_albedo(m: Bsdf, wo: vec3f) -> vec3f {
  let v = bsdf_view(m, wo);
  let metal = bsdf_schlick(m.baseColor, v.wo.z) * (1.0 + m.baseColor * v.multi);
  let opaque = v.dielectric + (1.0 - v.dielectric) * m.baseColor;
  let glass = mix(bsdf_glass_tint(m, v), vec3f(1.0), v.dielectric);
  let base = mix(mix(opaque, glass, m.transmission), metal, m.metallic);
  let cloth = m.sheenColor * v.sheen + (1.0 - v.sheenStrength * v.sheen) * base;
  let coat = m.clearcoat * v.coat;
  return min(coat + (1.0 - coat) * cloth, vec3f(1.0));
}
