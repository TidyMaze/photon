// Prints the constants of the directional albedos used by src/shaders/bsdf.wgsl: opaque GGX dielectric, then rough glass.
//   bun scripts/fit-dielectric-albedo.ts
// The albedo is that of the specular lobe as shaded: exact Fresnel, height-correlated Smith, Turquin compensation.

// The white albedo fit and the raise of the cosine are copied from bsdf.wgsl: refit if they change there.
const WHITE = [[1.45881, -2.23868, 2.81967, -1.0357], [-2.50164, 8.62518, -10.5984, 4.65589], [4.92592, -10.6076, 8.88426, -4.28976], [-4.42702, 6.15972, -13.1644, 15.9197], [1.53103, -4.20877, 15.4518, -17.9013]];
const RAISE = 0.25;

const f0Of = (ior: number) => ((ior - 1) / (ior + 1)) ** 2;

function fresnel(c: number, ior: number): number {
  const eta = 1 / ior;
  const t = Math.sqrt(1 - eta * eta * (1 - c * c));
  return (((eta * c - t) / (eta * c + t)) ** 2 + ((c - eta * t) / (c + eta * t)) ** 2) / 2;
}

const smithX = (mu: number, r: number) => mu / (mu + 0.75 * r * r);

function white(mu: number, r: number): number {
  let sum = 0;
  WHITE.forEach((column, j) => column.forEach((c, i) => (sum += c * smithX(mu, r) ** i * r ** j)));
  return Math.min(sum * 1.003, 1);
}

/** Quadrature over the visible normals. */
function albedo(mu: number, r: number, ior: number, res = 96): number {
  const a = r * r;
  const lambda = (z: number) => (Math.sqrt(1 + (a * a * (1 - z * z)) / (z * z)) - 1) / 2;
  const s = Math.sqrt(1 - mu * mu);
  const length = Math.hypot(s * a, mu);
  const [wx, wz] = [(s * a) / length, mu / length];
  let sum = 0;
  for (let i = 0; i < res; i++)
    for (let j = 0; j < res; j++) {
      const phi = (2 * Math.PI * (i + 0.5)) / res;
      const z = (1 - (j + 0.5) / res) * (1 + wz) - wz;
      const ring = Math.sqrt(Math.max(0, 1 - z * z));
      const [x, y, hz] = [(ring * Math.cos(phi) + wx) * a, ring * Math.sin(phi) * a, z + wz];
      const n = Math.hypot(x, y, hz);
      const c = (s * x + mu * hz) / n;
      const reflected = (2 * c * hz) / n - mu;
      if (reflected > 0) sum += (fresnel(c, ior) * (1 + lambda(mu))) / (1 + lambda(mu) + lambda(reflected));
    }
  return (sum / (res * res)) * (1 + f0Of(ior) * (1 / white(mu, r) - 1));
}

function leastSquares(rows: number[][], y: number[], weights: number[]): number[] {
  const n = rows[0]!.length;
  const m = Array.from({ length: n }, () => new Array<number>(n + 1).fill(0));
  rows.forEach((row, k) => {
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) m[i]![j]! += weights[k]! * row[i]! * row[j]!;
      m[i]![n]! += weights[k]! * row[i]! * y[k]!;
    }
  });
  for (let c = 0; c < n; c++) {
    m[c]![c]! += 1e-13;
    let pivot = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(m[r]![c]!) > Math.abs(m[pivot]![c]!)) pivot = r;
    [m[c], m[pivot]] = [m[pivot]!, m[c]!];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = m[r]![c]! / m[c]![c]!;
      for (let k = c; k <= n; k++) m[r]![k]! -= f * m[c]![k]!;
    }
  }
  return m.map((row, i) => row[n]! / row[i]!);
}

const dot = (a: number[], b: number[]) => a.reduce((sum, v, i) => sum + v * b[i]!, 0);

/** Lawson iterations towards: -under <= fit - y <= over, as tight as possible relative to both bounds. */
function fit(rows: number[][], y: number[], under: number[], over: number[]) {
  const target = y.map((v, k) => v + (over[k]! - under[k]!) / 2);
  const half = y.map((_, k) => (over[k]! + under[k]!) / 2);
  let weights = y.map(() => 1);
  let best = { c: [] as number[], worst: Infinity };
  for (let it = 0; it < 200; it++) {
    const c = leastSquares(rows, target, weights.map((w, k) => w / half[k]! ** 2));
    const errors = rows.map((row, k) => Math.abs(dot(row, c) - target[k]!) / half[k]!);
    const worst = Math.max(...errors);
    if (worst < best.worst) best = { c, worst };
    const total = dot(weights, errors);
    weights = weights.map((w, k) => (w * errors[k]!) / total + 1e-7);
  }
  return best.c;
}

const powers = (x: number) => [1, x, x * x, x * x * x];
const tensor = (a: number[], b: number[]) => a.flatMap((x) => b.map((y) => x * y));

const MUS = [0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1];
const ROUGHNESS = [0.04, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.36, 0.42, 0.5, 0.58, 0.66, 0.74, 0.82, 0.9, 1];
const IORS = [1.02, 1.05, 1.1, 1.15, 1.25, 1.33, 1.45, 1.5, 1.6, 1.8, 2, 2.2, 2.4, 2.5];

// E = F0 * A + (F - F0) * (B + sqrt(F0) * C) + F0 * sqrt(F0) * D + (F - F0) * F0^(1/4) * E, F the Fresnel at the raised cosine.
const terms = (mu: number, r: number, ior: number) => {
  const [f0, f] = [f0Of(ior), fresnel(Math.max(mu, RAISE * r), ior)];
  const basis = tensor(powers(smithX(mu, r)), powers(r));
  return [f0, f - f0, Math.sqrt(f0) * (f - f0), Math.sqrt(f0) * f0, (f - f0) * f0 ** 0.25].flatMap((s) => basis.map((v) => v * s));
};
const points = IORS.flatMap((ior) => ROUGHNESS.flatMap((r) => MUS.map((mu) => ({ mu, r, ior, y: albedo(mu, r, ior) }))));
const common = points.map((p) => p.ior >= 1.4 && p.ior <= 1.6);
const coefficients = fit(
  points.map((p) => terms(p.mu, p.r, p.ior)),
  points.map((p) => p.y),
  points.map(() => 0.005),
  common.map((c) => (c ? 0.014 : 0.022)),
);

/** Cosine average of the fitted albedo. Fitted from below: too high an average would create energy. */
function average(r: number, ior: number): number {
  const n = 256;
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const mu = (i + 0.5) / n;
    sum += (2 * mu * dot(terms(mu, r, ior), coefficients)) / n;
  }
  return sum;
}
const averageTerms = (r: number, ior: number) => [f0Of(ior), Math.sqrt(f0Of(ior)) * f0Of(ior), Math.sqrt(f0Of(ior)), f0Of(ior) ** 2].flatMap((s) => powers(r).map((v) => v * s));
const pairs = IORS.flatMap((ior) => ROUGHNESS.map((r) => ({ r, ior, y: average(r, ior) })));
const averaged = fit(pairs.map((p) => averageTerms(p.r, p.ior)), pairs.map((p) => p.y), pairs.map(() => 0.007), pairs.map(() => 0.0005));

const range = (errors: number[]) => `${Math.min(...errors).toFixed(4)} ${Math.max(...errors).toFixed(4)}`;
const errors = points.map((p) => dot(terms(p.mu, p.r, p.ior), coefficients) - p.y);
console.log('// albedo error, all iors:', range(errors), ' ior 1.45 to 1.6:', range(errors.filter((_, i) => common[i])));
console.log('// average error:', range(pairs.map((p) => dot(averageTerms(p.r, p.ior), averaged) - p.y)));

const number = (v: number) => {
  const s = String(Number(v.toPrecision(6)));
  return /[.e]/.test(s) ? s : `${s}.0`;
};
// Column j of a matrix holds the coefficients of roughness^j across the powers of x.
['A', 'B', 'C', 'D', 'E'].forEach((name, t) => {
  const columns = [0, 1, 2, 3].map((j) => [0, 1, 2, 3].map((i) => number(coefficients[t * 16 + i * 4 + j]!)).join(', '));
  console.log(`const bsdf_ALBEDO_${name} = mat4x4f(\n  ${columns.join(',\n  ')});`);
});
// Column j: the powers of the roughness for the j-th function of F0.
const columns = [0, 1, 2, 3].map((j) => [0, 1, 2, 3].map((i) => number(averaged[j * 4 + i]!)).join(', '));
console.log(`const bsdf_ALBEDO_AVERAGE = mat4x4f(\n  ${columns.join(',\n  ')});`);

// Rough glass: directional albedo of reflection plus transmission, entering (eta = 1 / n) and leaving
// (eta = n), without the eta^2 of radiance. The shader divides by it (Turquin 2019).

function fresnelEta(c: number, eta: number): number {
  const s = eta * eta * (1 - c * c);
  if (s >= 1) return 1;
  const t = Math.sqrt(1 - s);
  return (((eta * c - t) / (eta * c + t)) ** 2 + ((c - eta * t) / (c + eta * t)) ** 2) / 2;
}

function glassAlbedo(mu: number, r: number, eta: number, res = 96): number {
  const a = r * r;
  const lambda = (z: number) => (Math.sqrt(1 + (a * a * (1 - z * z)) / (z * z)) - 1) / 2;
  const s = Math.sqrt(1 - mu * mu);
  const length = Math.hypot(s * a, mu);
  const [wx, wz] = [(s * a) / length, mu / length];
  const lo = 1 + lambda(mu);
  let sum = 0;
  for (let i = 0; i < res; i++)
    for (let j = 0; j < res; j++) {
      const phi = (2 * Math.PI * (i + 0.5)) / res;
      const z = (1 - (j + 0.5) / res) * (1 + wz) - wz;
      const ring = Math.sqrt(Math.max(0, 1 - z * z));
      const [x, y, hz] = [(ring * Math.cos(phi) + wx) * a, ring * Math.sin(phi) * a, z + wz];
      const n = Math.hypot(x, y, hz);
      const c = (s * x + mu * hz) / n;
      const f = fresnelEta(c, eta);
      const reflected = (2 * c * hz) / n - mu;
      if (reflected > 0) sum += (f * lo) / (lo + lambda(reflected));
      if (f < 1) {
        const transmitted = -eta * mu + ((eta * c - Math.sqrt(1 - eta * eta * (1 - c * c))) * hz) / n;
        if (transmitted < 0) sum += ((1 - f) * lo) / (lo + lambda(-transmitted));
      }
    }
  return sum / (res * res);
}

const GLASS_MUS = [0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1];
const GLASS_IORS = [1.2, 1.33, 1.45, 1.5, 1.6, 1.8, 2, 2.4, 2.5];
const rows = (values: number[]) => [0, 1, 2, 3].map((j) => values.slice(j * 4, j * 4 + 4).map(number).join(', ')).join(',\n  ');

for (const [side, leaving, roughnessTerms] of [['IN', false, 4], ['OUT', true, 5]] as const) {
  const terms = (mu: number, r: number, n: number) => {
    const v = 1 - 1 / n;
    const f = fresnelEta(Math.max(mu, RAISE * r), leaving ? n : 1 / n);
    const basis = tensor(powers(smithX(mu, r)), Array.from({ length: roughnessTerms }, (_, j) => r ** j));
    return [1, v, v * v, f, ...(leaving ? [f * v] : [])].flatMap((s) => basis.map((b) => b * s));
  };
  const points = GLASS_IORS.flatMap((n) => ROUGHNESS.flatMap((r) => GLASS_MUS.map((mu) => ({ mu, r, n, y: glassAlbedo(mu, r, leaving ? n : 1 / n) }))));
  const matrix = points.map((p) => terms(p.mu, p.r, p.n));
  // The furnace returns true / fit: an albedo fitted too low creates energy, too high only loses some.
  const c = fit(matrix, points.map((p) => p.y), points.map((p) => 0.006 * p.y), points.map((p) => 0.026 * p.y));
  const errors = points.map((p, k) => dot(matrix[k]!, c) / p.y - 1);
  console.log(`// glass ${side}, relative error: ${range(errors)}`);

  const count = c.length / (4 * roughnessTerms);
  const at = (term: number, i: number, j: number) => c[(term * 4 + i) * roughnessTerms + j]!;
  const four = [0, 1, 2, 3];
  for (let t = 0; t < count; t++) {
    console.log(`const bsdf_GLASS_${side}_${t} = mat4x4f(\n  ${rows(four.flatMap((j) => four.map((i) => at(t, i, j))))});`);
  }
  if (roughnessTerms === 5) {
    // The fourth power of the roughness: one column per term, the last term apart.
    console.log(`const bsdf_GLASS_${side}_R4 = mat4x4f(\n  ${rows(four.flatMap((t) => four.map((i) => at(t, i, 4))))});`);
    console.log(`const bsdf_GLASS_${side}_R4_LAST = vec4f(${four.map((i) => number(at(4, i, 4))).join(', ')});`);
  }
}
