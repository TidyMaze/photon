import { describe, expect, test } from 'vitest';
import { shader } from '../src/shaders/compose';
import { compute, gpuBuffer } from './gpu';

interface Params {
  baseColor: number[];
  roughness: number;
  sheenColor: number[];
  sheenRoughness: number;
  metallic: number;
  transmission: number;
  clearcoat: number;
  clearcoatRoughness: number;
  eta: number;
  thinWalled: number;
}

interface Case {
  m: Params;
  wo: number[];
}

const WHITE: Params = {
  baseColor: [1, 1, 1],
  roughness: 0.5,
  sheenColor: [0, 0, 0],
  sheenRoughness: 0.5,
  metallic: 0,
  transmission: 0,
  clearcoat: 0,
  clearcoatRoughness: 0.2,
  eta: 1 / 1.5,
  thinWalled: 0,
};

const view = (mu: number): number[] => [Math.sqrt(1 - mu * mu) * 0.8, Math.sqrt(1 - mu * mu) * 0.6, mu];
const make = (m: Partial<Params>, mu = 0.7): Case => ({ m: { ...WHITE, ...m }, wo: view(mu) });
const name = (c: Case) => JSON.stringify({ ...c.m, mu: c.wo[2] });

/** Runs `body` once per case. It sees `m`, `wo`, `k` (case index) and writes `result[0..width)`. */
async function perCase(cases: Case[], width: number, body: string, declarations = ''): Promise<Float32Array[]> {
  // Bsdf is 16 words, followed by wo.
  const data = new Float32Array(cases.length * 20);
  const words = new Uint32Array(data.buffer);
  cases.forEach(({ m, wo }, k) => {
    data.set(
      [...m.baseColor, m.roughness, ...m.sheenColor, m.sheenRoughness, m.metallic, m.transmission, m.clearcoat, m.clearcoatRoughness, m.eta],
      k * 20,
    );
    words[k * 20 + 13] = m.thinWalled;
    data.set(wo, k * 20 + 16);
  });
  const code = `${shader('bsdf', 'rng')}
    struct Case { m: Bsdf, wo: vec3f }
    @group(0) @binding(0) var<storage> cases: array<Case>;
    @group(3) @binding(0) var<storage, read_write> out: array<f32>;
    ${declarations}
    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
      let k = id.x;
      let m = cases[k].m;
      let wo = normalize(cases[k].wo);
      var result: array<f32, ${width}>;
      ${body}
      for (var i = 0u; i < ${width}u; i++) { out[k * ${width}u + i] = result[i]; }
    }`;
  const buffer = await gpuBuffer(data);
  const bytes = await compute({
    code,
    outputBytes: cases.length * width * 4,
    workgroups: [cases.length],
    resources: { 0: { 0: { buffer } } },
  });
  buffer.destroy();
  const all = new Float32Array(bytes);
  return cases.map((_, k) => all.subarray(k * width, (k + 1) * width));
}

/**
 * result: rgb of the mean weight (energy, so the radiance scale eta^2 of refraction is removed),
 * fraction of valid non-delta samples, rgb of the reflected part, fraction of valid samples.
 */
const FURNACE = (samples: number) => `
  var total = vec3f(0.0);
  var reflected = vec3f(0.0);
  var rough = 0.0;
  var valid = 0.0;
  for (var i = 0u; i < ${samples}u; i++) {
    rng_init(vec2u(k, 7u), i);
    let s = bsdf_sample(m, wo, rand3());
    if (s.pdf <= 0.0) { continue; }
    var w = s.weight;
    if (s.wi.z < 0.0 && m.thinWalled == 0u) { w /= m.eta * m.eta; }
    total += w;
    if (s.wi.z > 0.0) { reflected += w; }
    valid += 1.0;
    if ((s.lobe & LOBE_DELTA) == 0u) { rough += 1.0; }
  }
  let n = f32(${samples});
  result = array<f32, 8>(total.x / n, total.y / n, total.z / n, rough / n,
    reflected.x / n, reflected.y / n, reflected.z / n, valid / n);`;

const CLEARCOATS = [0, 1];
const SHEENS = [0, 1];

/** Cases of the parameter grid, grazing views included. */
function grid(extra: Partial<Params> = {}): Case[] {
  const cases: Case[] = [];
  for (const roughness of [0.05, 0.25, 0.5, 0.75, 1])
    for (const metallic of [0, 0.5, 1])
      for (const transmission of [0, 0.5, 1])
        for (const clearcoat of CLEARCOATS)
          for (const sheen of SHEENS)
            for (const mu of [1, 0.5, 0.15, 0.02])
              cases.push(
                make({ roughness, metallic, transmission, clearcoat, sheenColor: [sheen, sheen, sheen], sheenRoughness: roughness, ...extra }, mu),
              );
  return cases;
}

describe('bsdf.wgsl: white furnace', () => {
  async function energies(cases: Case[], samples = 4096) {
    const results = await perCase(cases, 8, FURNACE(samples));
    return results.map((r, i) => ({ energy: Math.max(r[0]!, r[1]!, r[2]!), lowest: Math.min(r[0]!, r[1]!, r[2]!), at: name(cases[i]!) }));
  }
  type Energy = Awaited<ReturnType<typeof energies>>[number];
  const highest = (list: Energy[]) => list.reduce((a, b) => (b.energy > a.energy ? b : a));
  const lowest = (list: Energy[]) => list.reduce((a, b) => (b.lowest < a.lowest ? b : a));

  test('a white rough metal returns 1 within 2 %', async () => {
    const cases: Case[] = [];
    for (const roughness of [0.05, 0.15, 0.25, 0.4, 0.5, 0.65, 0.8, 1])
      for (const mu of [1, 0.8, 0.5, 0.3, 0.15, 0.05, 0.02]) cases.push(make({ metallic: 1, roughness }, mu));
    const list = await energies(cases);
    console.log('white metal', lowest(list).lowest, highest(list).energy);
    expect(lowest(list).lowest, lowest(list).at).toBeGreaterThan(0.98);
    expect(highest(list).energy, highest(list).at).toBeLessThan(1.02);
  });

  test('no parameter set returns more than 1.01', async () => {
    const cases = [
      ...grid(),
      ...grid({ eta: 1.5 }),
      ...grid({ eta: 1 / 1.5, thinWalled: 1 }),
      ...[1, 1.05, 1.15, 1.33, 2, 2.4].flatMap((ior) =>
        [ior, 1 / ior].flatMap((eta) =>
          [0.05, 0.3, 0.6, 1].flatMap((roughness) =>
            [0, 1].flatMap((transmission) => [1, 0.6, 0.2, 0.02].map((mu) => make({ eta, roughness, transmission }, mu))),
          ),
        ),
      ),
    ];
    // Some expectations sit just under the bound and the noise of one estimate reaches 1 %,
    // so whatever looks above 1 is measured again on 64 times as many samples.
    const screened = await energies(cases);
    const suspects = cases.filter((_, i) => screened[i]!.energy > 1);
    const repeats = await energies(suspects.flatMap((c) => [c, c, c, c]), 65536);
    const list = suspects.map((_, i) => ({
      ...repeats[4 * i]!,
      energy: repeats.slice(4 * i, 4 * i + 4).reduce((sum, r) => sum + r.energy / 4, 0),
    }));
    console.log('grid max', suspects.length, highest(list).energy, highest(list).at);
    expect(highest(list).energy, highest(list).at).toBeLessThan(1.01);
  });

  test('clear glass returns 1, entering, leaving and thin', async () => {
    const cases = [{ eta: 1 / 1.5 }, { eta: 1.5 }, { eta: 1 / 2.4 }, { thinWalled: 1 }].flatMap((extra) =>
      [1, 0.7, 0.3, 0.05].map((mu) => make({ transmission: 1, roughness: 0, ...extra }, mu)),
    );
    const list = await energies(cases);
    expect(lowest(list).lowest, lowest(list).at).toBeGreaterThan(0.995);
    expect(highest(list).energy, highest(list).at).toBeLessThan(1.005);
  });

  test('a white glass returns between 0.97 and 1.01, entering, leaving and thin', async () => {
    const cases: Case[] = [];
    for (const extra of [{ eta: 1 / 1.5 }, { eta: 1.5 }, { eta: 1 / 1.33 }, { eta: 1.33 }, { thinWalled: 1 }])
      for (const roughness of [0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 1])
        for (const mu of [0.1, 0.2, 0.4, 0.9]) cases.push(make({ transmission: 1, roughness, ...extra }, mu));
    // Compensated weights are noisy: four seeds of 65536 samples each.
    const repeats = await energies(cases.flatMap((c) => [c, c, c, c]), 65536);
    const values = cases.map((_, i) => repeats.slice(4 * i, 4 * i + 4).reduce((sum, r) => sum + r.energy / 4, 0));
    console.log('white glass', Math.min(...values), Math.max(...values));
    const bad = values.flatMap((v, i) => (v < 0.97 || v > 1.01 ? [`${cases[i]!.m.thinWalled ? 'thin' : cases[i]!.m.eta.toFixed(2)} r ${cases[i]!.m.roughness} mu ${cases[i]!.wo[2]!.toFixed(2)}: ${v.toFixed(3)}`] : []));
    expect(bad).toEqual([]);
  });

  // Known limit of the sheen: its albedo is bounded from above and applied to both directions,
  // so a base under a pure white sheen gets darker than it should.
  test('a white dielectric, coated or with sheen, stays bright', async () => {
    const layers: [Partial<Params>, number][] = [
      [{ clearcoat: 1 }, 0.85],
      [{ sheenColor: [1, 1, 1] }, 0.75],
    ];
    for (const [extra, floor] of layers) {
      const cases = [0.3, 0.7, 1].map((roughness) => make({ roughness, sheenRoughness: roughness, ...extra }, 0.9));
      const list = await energies(cases);
      console.log('layered', JSON.stringify(extra), lowest(list).lowest);
      expect(lowest(list).lowest, lowest(list).at).toBeGreaterThan(floor);
    }
  });

  // Specular plus base give back all the light, at every elevation, not only near the normal.
  test('a white opaque dielectric returns between 0.98 and 1.01 at every elevation', async () => {
    const cases: Case[] = [];
    for (const roughness of [0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 1])
      for (const mu of [0.1, 0.2, 0.4, 0.9]) cases.push(make({ roughness }, mu));
    const list = await energies(cases);
    console.log('dielectric', lowest(list).lowest, highest(list).energy);
    const bad = list.flatMap((e, i) =>
      e.lowest < 0.98 || e.energy > 1.01 ? [`r ${cases[i]!.m.roughness} mu ${cases[i]!.wo[2]!.toFixed(2)}: ${e.energy.toFixed(3)}`] : [],
    );
    expect(bad).toEqual([]);
  });

  test('a white dielectric stays bright', async () => {
    const cases = [0.05, 0.2, 0.5, 1].map((roughness) => make({ roughness }, 0.9));
    const list = await energies(cases);
    console.log('white dielectric', lowest(list).lowest, lowest(list).at);
    expect(lowest(list).lowest, lowest(list).at).toBeGreaterThan(0.93);
  });
});

/** Cases whose pdf is integrated and histogrammed: every lobe, both sides of the surface. */
const MIXTURES: Case[] = [
  ...[0.25, 0.6, 1].flatMap((roughness) =>
    [1, 0.5, 0.1].flatMap((mu) => [
      make({ roughness, metallic: 1 }, mu),
      make({ roughness }, mu),
      make({ roughness, transmission: 1 }, mu),
      make({ roughness, transmission: 1, eta: 1.5 }, mu),
    ]),
  ),
  make({ roughness: 0.4, transmission: 1, thinWalled: 1 }, 0.6),
  make({ roughness: 0.6, metallic: 0.5, transmission: 0.5 }, 0.4),
  make({ roughness: 0 }, 0.6),
  make({ roughness: 0.3, clearcoat: 1, clearcoatRoughness: 0.4, sheenColor: [1, 0.5, 0.2] }, 0.6),
  make({ roughness: 0.6, metallic: 0.5, transmission: 0.5, clearcoat: 0.5, sheenColor: [0.3, 0.3, 0.3] }, 0.4),
  make({ roughness: 0, clearcoat: 1, clearcoatRoughness: 0.5 }, 0.6),
  make({ roughness: 0.5, clearcoat: 1, clearcoatRoughness: 0 }, 0.6),
];

// Polar coordinates around the mirror direction above the surface, around the refracted one below,
// with the polar angle squared to resolve narrow lobes.
const AXES = `
  fn pole(m: Bsdf, wo: vec3f, below: bool) -> vec3f {
    if (!below) { return vec3f(-wo.xy, wo.z); }
    let through = refract(-wo, vec3f(0.0, 0.0, 1.0), m.eta);
    if (m.thinWalled != 0u || dot(through, through) == 0.0) { return -wo; }
    return through;
  }`;

describe('bsdf.wgsl: sampling', () => {
  test('the pdf integrates to the fraction of samples that are not rejected', async () => {
    const cases = [...MIXTURES, make({ roughness: 0.05, metallic: 1 }, 0.7), make({ roughness: 0.05, transmission: 1 }, 0.7)];
    const integrals = await perCase(
      cases,
      1,
      `
      let res = 768u;
      var sum = 0.0;
      for (var side = 0u; side < 2u; side++) {
        let below = side == 1u;
        let axis = frame_from_normal(normalize(pole(m, wo, below)));
        var part = 0.0;
        for (var i = 0u; i < res; i++) {
          let t = (f32(i) + 0.5) / f32(res);
          let theta = PI * t * t;
          let solid = sin(theta) * 2.0 * PI * t * (2.0 * PI / f32(res)) / f32(res);
          var ring = 0.0;
          for (var j = 0u; j < res; j++) {
            let phi = 2.0 * PI * (f32(j) + 0.5) / f32(res);
            let wi = axis * vec3f(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
            if ((wi.z < 0.0) == below) { ring += bsdf_eval(m, wo, wi).a; }
          }
          part += ring * solid;
        }
        sum += part;
      }
      result[0] = sum;`,
      AXES,
    );
    const samples = await perCase(cases, 8, FURNACE(65536));
    cases.forEach((c, i) => {
      expect(integrals[i]![0]!, name(c)).toBeLessThan(1.005);
      expect(Math.abs(integrals[i]![0]! - samples[i]![3]!), `${name(c)} ${integrals[i]![0]} ${samples[i]![3]}`).toBeLessThan(0.01);
    });
  });

  // Bins are polar around the same poles as above, so that the quadrature resolves narrow lobes.
  test('a histogram of sampled directions matches the pdf', async () => {
    const [nt, nphi, sub, count] = [16, 8, 32, 65536];
    const bins = 2 * nt * nphi;
    const body = `
      for (var i = 0u; i < ${count}u; i++) {
        rng_init(vec2u(k, 11u), i);
        let s = bsdf_sample(m, wo, rand3());
        if (s.pdf <= 0.0 || (s.lobe & LOBE_DELTA) != 0u) { continue; }
        let below = s.wi.z < 0.0;
        let local = s.wi * frame_from_normal(normalize(pole(m, wo, below)));
        let t = sqrt(acos(clamp(local.z, -1.0, 1.0)) * INV_PI);
        let row = min(u32(t * ${nt}.0), ${nt - 1}u);
        let column = min(u32(fract(atan2(local.y, local.x) / (2.0 * PI) + 1.0) * ${nphi}.0), ${nphi - 1}u);
        result[(u32(below) * ${nt}u + row) * ${nphi}u + column] += 1.0;
      }
      for (var b = 0u; b < ${bins}u; b++) {
        let below = b >= ${bins / 2}u;
        let axis = frame_from_normal(normalize(pole(m, wo, below)));
        var sum = 0.0;
        for (var i = 0u; i < ${sub * sub}u; i++) {
          let t = (f32((b / ${nphi}u) % ${nt}u) + (f32(i / ${sub}u) + 0.5) / ${sub}.0) / ${nt}.0;
          let phi = (f32(b % ${nphi}u) + (f32(i % ${sub}u) + 0.5) / ${sub}.0) * ${(2 * Math.PI) / nphi};
          let theta = PI * t * t;
          let wi = axis * vec3f(sin(theta) * cos(phi), sin(theta) * sin(phi), cos(theta));
          if ((wi.z < 0.0) == below) { sum += bsdf_eval(m, wo, wi).a * sin(theta) * 2.0 * PI * t; }
        }
        result[${bins}u + b] = sum * ${(1 / nt / sub) * ((2 * Math.PI) / nphi / sub)} * ${count}.0;
      }`;
    const results = await perCase(MIXTURES, bins * 2, body, AXES);
    results.forEach((r, i) => {
      let chi = 0;
      let dof = 0;
      let [seenRest, expectedRest] = [0, 0];
      for (let b = 0; b < bins; b++) {
        const [seen, expected] = [r[b]!, r[bins + b]!];
        if (expected < 20) {
          seenRest += seen;
          expectedRest += expected;
          continue;
        }
        chi += (seen - expected) ** 2 / expected;
        dof++;
      }
      if (expectedRest >= 20) {
        chi += (seenRest - expectedRest) ** 2 / expectedRest;
        dof++;
      }
      expect(dof, name(MIXTURES[i]!)).toBeGreaterThan(0);
      expect(chi, `${name(MIXTURES[i]!)} dof ${dof}`).toBeLessThan(dof + 5 * Math.sqrt(2 * dof));
    });
  });

  test('sample agrees with eval: same pdf, weight = rgb / a', async () => {
    const cases = [...grid(), ...grid({ eta: 1.5 }), ...grid({ thinWalled: 1 })];
    const errors = await perCase(
      cases,
      2,
      `
      for (var i = 0u; i < 256u; i++) {
        rng_init(vec2u(k, 13u), i);
        let s = bsdf_sample(m, wo, rand3());
        if (s.pdf <= 0.0 || (s.lobe & LOBE_DELTA) != 0u) { continue; }
        let e = bsdf_eval(m, wo, s.wi);
        let expected = e.rgb / e.a;
        let w = abs(s.weight - expected) / max(expected, vec3f(1e-3));
        result[0] = max(result[0], max(abs(s.pdf - e.a) / e.a, max(w.x, max(w.y, w.z))));
        let side = select(LOBE_TRANSMIT, LOBE_REFLECT, s.wi.z > 0.0);
        if ((s.lobe & side) == 0u || abs(length(s.wi) - 1.0) > 1e-3) { result[1] += 1.0; }
      }`,
    );
    cases.forEach((c, i) => {
      expect(errors[i]![0]!, name(c)).toBeLessThan(1e-3);
      expect(errors[i]![1]!, name(c)).toBe(0);
    });
  });
});

describe('bsdf.wgsl: optics', () => {
  const normalReflectance = (n: number) => ((n - 1) / (n + 1)) ** 2;

  test('reflectance at normal incidence is ((n-1)/(n+1))^2', async () => {
    const iors = [1.33, 1.5, 2.4];
    const cases = iors.flatMap((n) => [
      make({ eta: 1 / n, roughness: 0, transmission: 1 }, 1),
      make({ eta: n, roughness: 0, transmission: 1 }, 1),
      make({ eta: 1 / n, roughness: 0, baseColor: [0, 0, 0] }, 1),
    ]);
    const results = await perCase(cases, 8, FURNACE(65536));
    cases.forEach((c, i) => expect(results[i]![4]!, name(c)).toBeCloseTo(normalReflectance(iors[Math.floor(i / 3)]!), 3));
  });

  test('a thin wall reflects 2R / (1 + R) and transmits straight through', async () => {
    const c = make({ roughness: 0, transmission: 1, thinWalled: 1, baseColor: [0.5, 0.5, 0.5] }, 1);
    const [r] = await perCase([c], 8, FURNACE(65536));
    const single = normalReflectance(1.5);
    const reflectance = (2 * single) / (1 + single);
    expect(r![4]!).toBeCloseTo(reflectance, 3);
    expect(r![0]! - r![4]!).toBeCloseTo(0.5 * (1 - reflectance), 3);
    const [through] = await perCase(
      [make({ roughness: 0, transmission: 1, thinWalled: 1 }, 0.4)],
      2,
      `for (var i = 0u; i < 64u; i++) {
        let s = bsdf_sample(m, wo, vec3f(0.3, 0.7, (f32(i) + 0.5) / 64.0));
        if (s.wi.z < 0.0) { result[0] = max(result[0], distance(s.wi, -wo)); result[1] = 1.0; }
        else { result[0] = max(result[0], distance(s.wi, vec3f(-wo.xy, wo.z))); }
      }`,
    );
    expect(through![1]).toBe(1);
    expect(through![0]!).toBeLessThan(1e-6);
  });

  test('a closed glass has its colour once both faces are crossed, a thin wall at once', async () => {
    const transmitted = async (extra: Partial<Params>, colour: number) => {
      const c = make({ transmission: 1, baseColor: [colour, colour, colour], ...extra }, 1);
      const [r] = await perCase([c], 8, FURNACE(16384));
      return r![0]! - r![4]!;
    };
    for (const roughness of [0, 0.5]) {
      const tint = async (extra: Partial<Params>) => (await transmitted({ roughness, ...extra }, 0.25)) / (await transmitted({ roughness, ...extra }, 1));
      expect((await tint({ eta: 1 / 1.5 })) * (await tint({ eta: 1.5 })), `closed, roughness ${roughness}`).toBeCloseTo(0.25, 2);
      expect(await tint({ thinWalled: 1 }), `thin, roughness ${roughness}`).toBeCloseTo(0.25, 2);
    }
  });

  // direction of the transmitted sample, fraction that reflects, count that is not a delta
  const REFRACT = `
    for (var i = 0u; i < 256u; i++) {
      let s = bsdf_sample(m, wo, vec3f(0.3, 0.7, (f32(i) + 0.5) / 256.0));
      if (s.pdf <= 0.0 || (s.lobe & LOBE_DELTA) == 0u) { result[4] += 1.0; continue; }
      if ((s.lobe & LOBE_TRANSMIT) != 0u) { result[0] = s.wi.x; result[1] = s.wi.y; result[2] = s.wi.z; }
      else { result[3] += 1.0 / 256.0; }
    }`;

  test('refraction follows Snell and reflects totally above the critical angle', async () => {
    const cases = [
      make({ roughness: 0, transmission: 1 }, 0.5),
      make({ roughness: 0, transmission: 1, eta: 1.5 }, 0.9),
      make({ roughness: 0, transmission: 1, eta: 1.5 }, 0.7),
    ];
    const [entering, leaving, total] = await perCase(cases, 5, REFRACT);
    for (const [r, eta, mu] of [
      [entering!, 1 / 1.5, 0.5],
      [leaving!, 1.5, 0.9],
    ] as const) {
      const sinT = eta * Math.sqrt(1 - mu * mu);
      expect(r[0]!).toBeCloseTo(-sinT * 0.8, 5);
      expect(r[1]!).toBeCloseTo(-sinT * 0.6, 5);
      expect(r[2]!).toBeCloseTo(-Math.sqrt(1 - sinT * sinT), 5);
      expect(r[4]).toBe(0);
    }
    expect(total![3]).toBe(1);
  });

  test('a smooth surface is a delta: eval is 0 for the mirror direction', async () => {
    const cases = [make({ roughness: 0, metallic: 1 }, 0.6), make({ roughness: 0, transmission: 1 }, 0.6)];
    const results = await perCase(
      cases,
      3,
      `let mirror = bsdf_eval(m, wo, vec3f(-wo.xy, wo.z));
       let s = bsdf_sample(m, wo, vec3f(0.3, 0.7, 0.0));
       result = array<f32, 3>(mirror.r + mirror.a, f32(s.lobe), s.pdf);`,
    );
    for (const r of results) {
      expect(r[0]).toBe(0);
      expect(r[1]! & 4).toBe(4);
      expect(r[2]).toBeGreaterThan(0);
    }
  });

  test('clearcoat reflects 4 % at normal incidence and dims what is under it', async () => {
    const base = { baseColor: [0, 0, 0], eta: 1, roughness: 0, clearcoat: 1, clearcoatRoughness: 0 };
    const [black, over] = await perCase([make(base, 1), make({ ...base, baseColor: [1, 1, 1], metallic: 1 }, 1)], 8, FURNACE(65536));
    expect(black![0]!).toBeCloseTo(0.04, 3);
    // Coat, then a perfect mirror attenuated by what the coat already reflected.
    expect(over![0]!).toBeCloseTo(0.04 + 0.96, 3);
  });

  test('sheen brightens grazing views of a dark cloth', async () => {
    const cloth = { baseColor: [0.02, 0.02, 0.02], roughness: 0.8, sheenRoughness: 0.5, eta: 1 };
    const cases = [make(cloth, 0.15), make({ ...cloth, sheenColor: [1, 0, 0] }, 0.15)];
    const [plain, sheen] = await perCase(cases, 8, FURNACE(16384));
    expect(sheen![0]!).toBeGreaterThan(plain![0]! + 0.3);
    expect(sheen![1]!).toBeLessThan(plain![1]! + 0.01);
  });

  test('rough reflection peaks at the mirror direction and a red metal is red', async () => {
    const [r] = await perCase(
      [make({ roughness: 0.2, metallic: 1, baseColor: [0.9, 0.1, 0.1] }, 0.6)],
      4,
      `let mirror = bsdf_eval(m, wo, vec3f(-wo.xy, wo.z));
       let away = bsdf_eval(m, wo, vec3f(0.0, 0.0, 1.0));
       result = array<f32, 4>(mirror.r, mirror.g, away.r, bsdf_albedo(m, wo).r);`,
    );
    expect(r![0]!).toBeGreaterThan(5 * r![1]!);
    expect(r![0]!).toBeGreaterThan(10 * r![2]!);
    expect(r![3]!).toBeGreaterThan(0.7);
  });

  test('bsdf_albedo approximates the sampled directional albedo', async () => {
    const cases = [
      make({ baseColor: [0.6, 0.3, 0.1] }),
      make({ baseColor: [0.9, 0.7, 0.3], metallic: 1, roughness: 0.3 }),
      make({ transmission: 1, roughness: 0.1 }),
      make({ baseColor: [0.2, 0.2, 0.8], clearcoat: 1 }),
      make({ baseColor: [0.2, 0.2, 0.2], sheenColor: [0.8, 0.4, 0.4] }),
    ];
    const albedo = await perCase(cases, 3, 'let a = bsdf_albedo(m, wo); result = array<f32, 3>(a.x, a.y, a.z);');
    const sampled = await perCase(cases, 8, FURNACE(16384));
    cases.forEach((c, i) => {
      for (let channel = 0; channel < 3; channel++)
        expect(Math.abs(albedo[i]![channel]! - sampled[i]![channel]!), name(c)).toBeLessThan(0.1);
    });
  });
});

/** Directional albedo of height-correlated GGX, by quadrature over visible normals. White by default. */
function ggxAlbedo(mu: number, roughness: number, weight: (cos: number) => number = () => 1): number {
  const a = roughness * roughness;
  const lambda = (z: number) => (Math.sqrt(1 + (a * a * (1 - z * z)) / (z * z)) - 1) / 2;
  const s = Math.sqrt(1 - mu * mu);
  const length = Math.hypot(s * a, mu);
  const [wx, wz] = [(s * a) / length, mu / length];
  const res = 256;
  let sum = 0;
  for (let i = 0; i < res; i++)
    for (let j = 0; j < res; j++) {
      const phi = (2 * Math.PI * (i + 0.5)) / res;
      const z = (1 - (j + 0.5) / res) * (1 + wz) - wz;
      const r = Math.sqrt(Math.max(0, 1 - z * z));
      const [x, y, hz] = [(r * Math.cos(phi) + wx) * a, r * Math.sin(phi) * a, z + wz];
      const n = Math.hypot(x, y, hz);
      const reflected = (2 * (s * x + mu * hz) * hz) / (n * n) - mu;
      if (reflected > 0) sum += (weight((s * x + mu * hz) / n) * (1 + lambda(mu))) / (1 + lambda(mu) + lambda(reflected));
    }
  return sum / (res * res);
}

describe('bsdf.wgsl: coloured dielectric', () => {
  // Reference written here: quadrature of the specular lobe over its visible normals, exact Fresnel
  // and Turquin's factor. The base returns baseColor times what the interface did not reflect.
  function fresnel(c: number, eta: number): number {
    const t = Math.sqrt(1 - eta * eta * (1 - c * c));
    return (((eta * c - t) / (eta * c + t)) ** 2 + ((c - eta * t) / (c + eta * t)) ** 2) / 2;
  }

  test('baseColor 0.5 returns E + 0.5 (1 - E), E the albedo of the specular lobe', async () => {
    const cases: Case[] = [];
    for (const ior of [1.33, 1.5, 2])
      for (const roughness of [0.05, 0.3, 0.6, 1])
        for (const mu of [0.1, 0.2, 0.4, 0.9]) cases.push(make({ roughness, eta: 1 / ior, baseColor: [0.5, 0.5, 0.5] }, mu));
    const results = await perCase(cases, 8, FURNACE(16384));
    const errors = cases.map((c, i) => {
      const [mu, eta, roughness] = [c.wo[2]!, c.m.eta, c.m.roughness];
      const f0 = ((1 - eta) / (1 + eta)) ** 2;
      const reflected = ggxAlbedo(mu, roughness, (cos) => fresnel(cos, eta)) * (1 + f0 * (1 / ggxAlbedo(mu, roughness) - 1));
      return { error: results[i]![0]! - (reflected + 0.5 * (1 - reflected)), at: name(c) };
    });
    const worst = errors.reduce((a, b) => (Math.abs(b.error) > Math.abs(a.error) ? b : a));
    console.log('coloured', worst.error, worst.at);
    expect(Math.abs(worst.error), worst.at).toBeLessThan(0.012);
  });
});

describe('bsdf.wgsl: reciprocity', () => {
  const MUS = [0.95, 0.6, 0.25, 0.08];
  const PAIRS = MUS.flatMap((a) => MUS.map((b) => [a, b] as const));

  /** f(a, b) / f(b, a), per pair of elevations, for the material. */
  async function asymmetry(m: Partial<Params>): Promise<number[]> {
    const cases = PAIRS.map(([a]) => make(m, a));
    const results = await perCase(
      cases,
      1,
      `var other = array<f32, 4>(${MUS.join(', ')});
       let b = other[k % 4u];
       let wi = vec3f(-0.6 * sqrt(1.0 - b * b), 0.8 * sqrt(1.0 - b * b), b);
       let forward = bsdf_eval(m, wo, wi).g / wi.z;
       let backward = bsdf_eval(m, wi, wo).g / wo.z;
       result[0] = forward / backward;`,
    );
    return results.map((r) => r[0]!);
  }

  // Turquin's factor depends on the viewing side only, so a white metal is asymmetric by exactly
  // the ratio of the two factors 1 / E. Each fitted factor is within 1.25 %, hence 2.5 % on the ratio.
  test('a metal is reciprocal up to the energy compensation factor of each side', async () => {
    for (const roughness of [0.1, 0.4, 1]) {
      const ratios = await asymmetry({ metallic: 1, roughness });
      PAIRS.forEach(([a, b], i) => {
        const expected = ggxAlbedo(b, roughness) / ggxAlbedo(a, roughness);
        expect(Math.abs(ratios[i]! / expected - 1), `${roughness} ${a} ${b}`).toBeLessThan(0.025);
      });
    }
  });

  // On a dielectric the factor is 1 + F0 (1/E - 1) with F0 = 0.04: at most 10 % apart down to E = 0.3.
  test('dielectric, clearcoat and sheen reflection are reciprocal', async () => {
    for (const extra of [{ roughness: 0.4 }, { roughness: 1 }, { roughness: 0.6, eta: 1 / 2 }, { roughness: 0.3, clearcoat: 1 }, { roughness: 0.6, sheenColor: [1, 1, 1] }]) {
      const ratios = await asymmetry(extra);
      PAIRS.forEach(([a, b], i) => expect(Math.abs(ratios[i]! - 1), `${JSON.stringify(extra)} ${a} ${b}`).toBeLessThan(0.1));
    }
  });
});

describe('bsdf.wgsl: rough glass reciprocity', () => {
  /** Energy reflected plus transmitted by one scattering event, by quadrature over visible normals. */
  function glassAlbedo(mu: number, roughness: number, eta: number): number {
    const a = roughness * roughness;
    const lambda = (z: number) => (Math.sqrt(1 + (a * a * (1 - z * z)) / (z * z)) - 1) / 2;
    const fresnel = (c: number) => {
      const k = 1 - eta * eta * (1 - c * c);
      if (k <= 0) return 1;
      const t = Math.sqrt(k);
      return (((eta * c - t) / (eta * c + t)) ** 2 + ((c - eta * t) / (c + eta * t)) ** 2) / 2;
    };
    const s = Math.sqrt(1 - mu * mu);
    const length = Math.hypot(s * a, mu);
    const [wx, wz] = [(s * a) / length, mu / length];
    const lo = 1 + lambda(mu);
    const res = 256;
    let sum = 0;
    for (let i = 0; i < res; i++)
      for (let j = 0; j < res; j++) {
        const phi = (2 * Math.PI * (i + 0.5)) / res;
        const z = (1 - (j + 0.5) / res) * (1 + wz) - wz;
        const r = Math.sqrt(Math.max(0, 1 - z * z));
        const [x, y, hz] = [(r * Math.cos(phi) + wx) * a, r * Math.sin(phi) * a, z + wz];
        const n = Math.hypot(x, y, hz);
        const c = (s * x + mu * hz) / n;
        const f = fresnel(c);
        const up = (2 * c * hz) / n - mu;
        if (up > 0) sum += (f * lo) / (lo + lambda(up));
        if (f < 1) {
          const down = -eta * mu + ((eta * c - Math.sqrt(1 - eta * eta * (1 - c * c))) * hz) / n;
          if (down < 0) sum += ((1 - f) * lo) / (lo + lambda(-down));
        }
      }
    return sum / (res * res);
  }

  // The compensation depends on the viewing side only, so f / eta^2 is asymmetric by exactly the ratio
  // of the two factors 1 / E. Each fitted factor is within 2.5 %, hence 5 % on the ratio.
  test('transmission is reciprocal up to eta^2 and the compensation factor of each side', async () => {
    const cases = [1 / 1.5, 1.5].flatMap((eta) =>
      [0.2, 0.5, 1].flatMap((roughness) => [0.95, 0.85, 0.75].map((mu) => make({ transmission: 1, roughness, eta }, mu))),
    );
    const results = await perCase(
      cases,
      2,
      `let wi = normalize(refract(-wo, vec3f(0.0, 0.0, 1.0), m.eta) + vec3f(0.15, -0.1, 0.0));
       var back = m;
       back.eta = 1.0 / m.eta;
       let forward = bsdf_eval(m, wo, wi).g / -wi.z;
       let backward = bsdf_eval(back, vec3f(wi.xy, -wi.z), vec3f(wo.xy, -wo.z)).g / wo.z;
       result = array<f32, 2>(forward / backward, -wi.z);`,
    );
    cases.forEach((c, i) => {
      const [mu, { eta, roughness }] = [c.wo[2]!, c.m];
      const expected = (eta * eta * glassAlbedo(results[i]![1]!, roughness, 1 / eta)) / glassAlbedo(mu, roughness, eta);
      expect(Math.abs(results[i]![0]! / expected - 1), name(c)).toBeLessThan(0.05);
    });
  });
});

describe('bsdf.wgsl: robustness', () => {
  test('no NaN, infinity or negative value, whatever the input', async () => {
    const extremes: Partial<Params>[] = [{}, { eta: 1 }, { eta: 1.5 }, { eta: 1 / 2.4 }, { thinWalled: 1 }, { baseColor: [0, 0, 0] }, { eta: 1, roughness: 0.5 }];
    const cases: Case[] = [];
    for (const extra of extremes)
      for (const roughness of [0, 0.03, 0.033, 1])
        for (const metallic of [0, 1])
          for (const transmission of [0, 1])
            for (const layers of [0, 1])
              for (const mu of [1, 1e-3, 1e-7, 0, -0.1]) {
                cases.push(
                  make({ roughness, metallic, transmission, clearcoat: layers, clearcoatRoughness: 0, sheenColor: [layers, layers, layers], sheenRoughness: 0, ...extra }, mu),
                );
              }
    const results = await perCase(
      cases,
      1,
      `var wis = array<vec3f, 8>(vec3f(0.0, 0.0, 1.0), vec3f(0.0, 0.0, -1.0), vec3f(1.0, 0.0, 0.0), vec3f(-wo.xy, wo.z),
        -wo, vec3f(0.6, 0.0, -0.8), vec3f(-0.8, -0.6, 1e-6), vec3f(0.0, 1.0, -1e-7));
       var values: array<vec4f, 4>;
       for (var i = 0u; i < 72u; i++) {
         let s = bsdf_sample(m, wo, vec3f(f32(i % 3u) * 0.4999999, f32((i / 3u) % 3u) * 0.4999999, f32(i / 9u) / 7.0 * 0.9999999));
         values[0] = vec4f(s.weight, s.pdf);
         values[1] = vec4f(select(vec3f(0.0), abs(s.wi), s.pdf > 0.0), 0.0);
         values[2] = bsdf_eval(m, wo, wis[i % 8u]);
         values[3] = vec4f(bsdf_albedo(m, wo), 0.0);
         for (var v = 0u; v < 4u; v++) {
           for (var c = 0u; c < 4u; c++) {
             // Exponent bits all set means infinity or NaN.
             let x = values[v][c];
             if ((bitcast<u32>(x) & 0x7f800000u) == 0x7f800000u || x < 0.0) { result[0] = f32(v * 4u + c + 1u); }
           }
         }
       }`,
    );
    const bad = cases.flatMap((c, i) => (results[i]![0] ? [`${results[i]![0]} ${name(c)}`] : []));
    expect(bad.slice(0, 5)).toEqual([]);
  });
});
