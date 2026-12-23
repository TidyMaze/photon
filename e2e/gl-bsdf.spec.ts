import { expect, type Page, test } from '@playwright/test';

// The GLSL twins of common, rng and bsdf against the WGSL, on the same inputs, in the same Chrome.

interface Twin {
  /** Shader modules, the same names on both sides. */
  modules: string[];
  /** Both see `inp(i)`, the i-th vec4 of the case, and fill `result[0..outputs)` with vec4 of raw bits. */
  wgsl: string;
  glsl: string;
  /** `inputs` vec4 per case, as raw bits. */
  data: number[];
  inputs: number;
  outputs: number;
}

/** Runs both sides and returns the words each wrote, `outputs` vec4 per case. */
async function run(page: Page, twin: Twin): Promise<{ wgsl: Uint32Array; glsl: Uint32Array }> {
  await page.goto('/');
  const result = await page.evaluate(async ({ modules, wgsl, glsl: body, data, inputs, outputs }) => {
    const { shader } = (await import('/src/shaders/compose.ts' as string)) as typeof import('../src/shaders/compose');
    const { glsl } = (await import('/src/gl/compose.ts' as string)) as typeof import('../src/gl/compose');
    const { createGl, createProgram, createTarget, createTexture, draw } = (await import(
      '/src/gl/context.ts' as string
    )) as typeof import('../src/gl/context');
    const words = new Uint32Array(data);
    const cases = words.length / (4 * inputs);

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    const device = await adapter!.requestDevice();
    device.pushErrorScope('validation');
    const code = `${shader(...modules)}
      @group(0) @binding(0) var<storage> data: array<vec4u>;
      @group(0) @binding(1) var<storage, read_write> out: array<vec4u>;
      var<private> k: u32;
      fn inp_bits(i: u32) -> vec4u { return data[k * ${inputs}u + i]; }
      fn inp(i: u32) -> vec4f { return bitcast<vec4f>(inp_bits(i)); }
      @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
        k = id.x;
        if (k >= ${cases}u) { return; }
        var result: array<vec4u, ${outputs}>;
        ${wgsl}
        for (var i = 0u; i < ${outputs}u; i++) { out[k * ${outputs}u + i] = result[i]; }
      }`;
    const module = device.createShaderModule({ code });
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module } });
    const bytes = cases * outputs * 16;
    const input = device.createBuffer({ size: words.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(input, 0, words);
    const output = device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: input } }, { binding: 1, resource: { buffer: output } }],
    }));
    pass.dispatchWorkgroups(Math.ceil(cases / 64));
    pass.end();
    encoder.copyBufferToBuffer(output, 0, readback, 0, bytes);
    device.queue.submit([encoder.finish()]);
    const error = await device.popErrorScope();
    if (error) throw new Error(error.message);
    await readback.mapAsync(GPUMapMode.READ);
    const fromWgsl = Array.from(new Uint32Array(readback.getMappedRange()));
    device.destroy();

    const context = createGl(document.createElement('canvas'));
    const { gl } = context;
    const started = performance.now();
    const program = await createProgram(context, `${glsl(...modules)}
      uniform usampler2D data;
      layout(location = 0) out uvec4 color;
      int k;
      uvec4 inp_bits(int i) { return texelFetch(data, ivec2(i, k), 0); }
      vec4 inp(int i) { return uintBitsToFloat(inp_bits(i)); }
      void main() {
        k = int(gl_FragCoord.y);
        uvec4 result[${outputs}];
        ${body}
        color = result[int(gl_FragCoord.x)];
      }`);
    console.log(`GLSL ${modules.join('+')} compiled and linked in ${Math.round(performance.now() - started)} ms`);
    const texture = createTexture(context, gl.RGBA32UI, inputs, cases, words);
    const target = createTarget(context, outputs, cases, [gl.RGBA32UI]);
    draw(context, program, target, { data: texture }, {});
    const fromGlsl = new Uint32Array(cases * outputs * 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
    gl.readPixels(0, 0, outputs, cases, gl.RGBA_INTEGER, gl.UNSIGNED_INT, fromGlsl);
    if (gl.getError() !== gl.NO_ERROR) throw new Error('GL error');
    return { wgsl: fromWgsl, glsl: Array.from(fromGlsl) };
  }, twin);
  return { wgsl: new Uint32Array(result.wgsl), glsl: new Uint32Array(result.glsl) };
}

test.beforeEach(({ page }) => {
  page.on('console', (message) => message.text().startsWith('GLSL') && console.log(message.text()));
});

const floats = (words: Uint32Array) => new Float32Array(words.buffer);
const bits = (values: number[]) => Array.from(new Uint32Array(new Float32Array(values).buffer));

/** mulberry32: the same cases at every run. */
function random(seed: number): () => number {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function direction(next: () => number, hemisphere = false): number[] {
  const z = hemisphere ? next() : 2 * next() - 1;
  const phi = 2 * Math.PI * next();
  const s = Math.sqrt(1 - z * z);
  return [s * Math.cos(phi), s * Math.sin(phi), z];
}

test('rng: every draw is bit-exact', async ({ page }) => {
  const data: number[] = [];
  const pixels = [[0, 0], [1, 0], [0, 1], [7, 3], [639, 359], [4095, 2047], [0xffffffff, 0xffffffff]];
  for (let x = 0; x < 8; x++) for (let y = 0; y < 8; y++) pixels.push([x * 97, y * 89]);
  for (const [x, y] of pixels) for (const sample of [0, 1, 2, 3, 17, 255, 1023, 65536, 1 << 20, 0x7fffffff]) data.push(x!, y!, sample, 0);
  const draws = `
    rng_init(inp_bits(0).xy, inp_bits(0).z);
    DECLARE_A = rand1(); DECLARE_B = rand2(); DECLARE_C = rand3(); DECLARE_D = rand2(); DECLARE_E = rand1();`;
  const results = await run(page, {
    modules: ['common', 'rng'],
    wgsl: draws.replace('(0)', '(0u)').replace('(0)', '(0u)').replace('DECLARE_A', 'let a').replace('DECLARE_B', 'let b').replace('DECLARE_C', 'let c').replace('DECLARE_D', 'let d').replace('DECLARE_E', 'let e') +
      `result[0] = bitcast<vec4u>(vec4f(a, b, c.x)); result[1] = bitcast<vec4u>(vec4f(c.yz, d)); result[2] = bitcast<vec4u>(vec4f(e, 0.0, 0.0, 0.0));`,
    glsl: draws.replace('DECLARE_A', 'float a').replace('DECLARE_B', 'vec2 b').replace('DECLARE_C', 'vec3 c').replace('DECLARE_D', 'vec2 d').replace('DECLARE_E', 'float e') +
      `result[0] = floatBitsToUint(vec4(a, b, c.x)); result[1] = floatBitsToUint(vec4(c.yz, d)); result[2] = floatBitsToUint(vec4(e, 0.0, 0.0, 0.0));`,
    data,
    inputs: 1,
    outputs: 3,
  });
  expect(new Set(results.wgsl).size).toBeGreaterThan(data.length);
  const different = results.wgsl.reduce((count, word, i) => count + (word === results.glsl[i] ? 0 : 1), 0);
  expect(different).toBe(0);
});

test('common: frames, mappings, ray offset and camera agree within 1e-5', async ({ page }) => {
  const next = random(1);
  const data: number[] = [];
  const count = 1024;
  for (let i = 0; i < count; i++) {
    const scale = 10 ** (Math.floor(next() * 9) - 5);
    const d = direction(next);
    const p = [0, 1, 2].map(() => (2 * next() - 1) * scale);
    data.push(...bits([...d, 0, ...p, 0, 2 * next() - 1, 2 * next() - 1, next(), next()]));
  }
  const camera = 'Camera(vec3V(1.0, 2.0, 3.0), 0.1, vec3V(0.5, 0.0, 0.1), 2.0, vec3V(0.0, 0.4, 0.0), 0.001, vec3V(0.2, -0.1, -0.97), 0.0)';
  const results = await run(page, {
    modules: ['common'],
    wgsl: `let d = inp(0u).xyz; let p = inp(1u).xyz; let e = inp(2u).xy; let uv = inp(2u).zw;
      let cam = ${camera.replaceAll('vec3V', 'vec3f')};
      let f = frame_from_normal(d);
      result[0] = bitcast<vec4u>(vec4f(oct_decode(e), 0.0));
      result[1] = bitcast<vec4u>(vec4f(f[0], 0.0));
      result[2] = bitcast<vec4u>(vec4f(f[1], 0.0));
      result[3] = bitcast<vec4u>(vec4f(f[2], 0.0));
      result[4] = bitcast<vec4u>(vec4f(dir_to_equirect(d), 0.0, 0.0));
      result[5] = bitcast<vec4u>(vec4f(equirect_to_dir(uv), 0.0));
      result[6] = bitcast<vec4u>(vec4f(offset_ray(p, d), 0.0));
      result[7] = bitcast<vec4u>(vec4f(camera_direction(cam, uv), 0.0));
      result[8] = bitcast<vec4u>(vec4f(camera_project(cam, p), 0.0));`,
    glsl: `vec3 d = inp(0).xyz; vec3 p = inp(1).xyz; vec2 e = inp(2).xy; vec2 uv = inp(2).zw;
      Camera cam = ${camera.replaceAll('vec3V', 'vec3')};
      mat3 f = frame_from_normal(d);
      result[0] = floatBitsToUint(vec4(oct_decode(e), 0.0));
      result[1] = floatBitsToUint(vec4(f[0], 0.0));
      result[2] = floatBitsToUint(vec4(f[1], 0.0));
      result[3] = floatBitsToUint(vec4(f[2], 0.0));
      result[4] = floatBitsToUint(vec4(dir_to_equirect(d), 0.0, 0.0));
      result[5] = floatBitsToUint(vec4(equirect_to_dir(uv), 0.0));
      result[6] = floatBitsToUint(vec4(offset_ray(p, d), 0.0));
      result[7] = floatBitsToUint(vec4(camera_direction(cam, uv), 0.0));
      result[8] = floatBitsToUint(vec4(camera_project(cam, p), 0.0));`,
    data,
    inputs: 3,
    outputs: 9,
  });
  const [wgsl, gl] = [floats(results.wgsl), floats(results.glsl)];
  const names = ['oct_decode', 'frame.x', 'frame.y', 'frame.z', 'dir_to_equirect', 'equirect_to_dir', 'offset_ray', 'camera_direction', 'camera_project'];
  const worst = names.map(() => 0);
  wgsl.forEach((expected, i) => {
    const output = Math.floor(i / 4) % names.length;
    // Unit quantities are compared to 1; a ray origin, whatever its scale, to itself.
    const size = output === 6 ? Math.abs(expected) + 1e-6 : Math.max(1, Math.abs(expected));
    worst[output] = Math.max(worst[output]!, Math.abs(gl[i]! - expected) / size);
  });
  expect(wgsl.some((v) => v !== 0)).toBe(true);
  names.forEach((name, i) => expect(worst[i]!, name).toBeLessThan(1e-5));
});

interface Sample {
  name: string;
  words: number[];
}

/** Materials of every family, with a viewing direction, a light direction and three random numbers. */
function bsdfCases(): Sample[] {
  const next = random(2);
  const cases: Sample[] = [];
  const pick = (values: number[]) => values[Math.floor(next() * values.length)]!;
  const colour = () => [next(), next(), next()];
  const rough = () => 0.04 + 0.96 * next();
  const glass = (eta: number) => ({ transmission: 1, eta });
  const families: Record<string, () => object> = {
    metal: () => ({ metallic: 1 }),
    dielectric: () => ({ eta: 1 / (1 + next() * 1.5) }),
    'glass entering': () => glass(1 / (1.05 + next() * 1.4)),
    'glass leaving': () => glass(1.05 + next() * 1.4),
    'smooth glass': () => ({ ...glass(pick([1 / 1.5, 1.5, 1 / 2.4, 2.4, 1])), roughness: pick([0, 0.02]) }),
    'thin wall': () => ({ ...glass(1 / 1.5), thinWalled: 1, roughness: pick([0, 0.3, 0.8]) }),
    clearcoat: () => ({ clearcoat: next(), clearcoatRoughness: pick([0, 0.1, 0.6]), metallic: pick([0, 1]) }),
    sheen: () => ({ sheenColor: colour(), sheenRoughness: next() }),
    mixed: () => ({
      metallic: next(), transmission: next(), clearcoat: next(), clearcoatRoughness: next(), sheenColor: colour(),
      sheenRoughness: next(), eta: pick([1 / 1.5, 1.5, 1 / 1.33]), thinWalled: pick([0, 1]), roughness: pick([0, next()]),
    }),
  };
  for (const [name, family] of Object.entries(families))
    for (let i = 0; i < 80; i++) {
      const m = {
        baseColor: colour(), roughness: rough(), sheenColor: [0, 0, 0], sheenRoughness: 0.5, metallic: 0, transmission: 0,
        clearcoat: 0, clearcoatRoughness: 0, eta: 1 / 1.5, thinWalled: 0, ...family(),
      };
      const wo = direction(next, true);
      // Half of the light directions near the mirror or the straight-through one, where the lobes are.
      const near = [-wo[0]! + 0.2 * next() - 0.1, -wo[1]! + 0.2 * next() - 0.1, (m.transmission > 0 && next() < 0.5 ? -1 : 1) * wo[2]!];
      const length = Math.hypot(...near);
      const wi = i % 2 ? near.map((v) => v / length) : direction(next);
      cases.push({
        name,
        words: bits([
          ...m.baseColor, m.roughness, ...m.sheenColor, m.sheenRoughness,
          m.metallic, m.transmission, m.clearcoat, m.clearcoatRoughness, m.eta, m.thinWalled, 0, 0,
          ...wo, 0, ...wi, 0, next(), next(), next(), 0,
        ]),
      });
    }
  return cases;
}

test('bsdf: eval, sample and albedo agree within 1e-3', async ({ page }) => {
  const cases = bsdfCases();
  const build = (n: string, type: string) =>
    `${type} = Bsdf(inp(${n}0).xyz, inp(${n}0).w, inp(${n}1).xyz, inp(${n}1).w,
      inp(${n}2).x, inp(${n}2).y, inp(${n}2).z, inp(${n}2).w, inp(${n}3).x, UINT(inp(${n}3).y));`;
  const results = await run(page, {
    modules: ['common', 'bsdf'],
    wgsl: `${build('', 'let m').replace(/inp\((\d)\)/g, 'inp($1u)').replace('UINT', 'u32')}
      let wo = inp(4u).xyz;
      let s = bsdf_sample(m, wo, inp(6u).xyz);
      result[0] = bitcast<vec4u>(bsdf_eval(m, wo, inp(5u).xyz));
      result[1] = bitcast<vec4u>(vec4f(s.wi, s.pdf));
      result[2] = vec4u(bitcast<vec3u>(s.weight), s.lobe);
      result[3] = bitcast<vec4u>(vec4f(bsdf_albedo(m, wo), 0.0));`,
    glsl: `${build('', 'Bsdf m').replace('UINT', 'uint')}
      vec3 wo = inp(4).xyz;
      BsdfSample s = bsdf_sample(m, wo, inp(6).xyz);
      result[0] = floatBitsToUint(bsdf_eval(m, wo, inp(5).xyz));
      result[1] = floatBitsToUint(vec4(s.wi, s.pdf));
      result[2] = uvec4(floatBitsToUint(s.weight), s.lobe);
      result[3] = floatBitsToUint(vec4(bsdf_albedo(m, wo), 0.0));`,
    data: cases.flatMap((c) => c.words),
    inputs: 7,
    outputs: 4,
  });
  const [wgsl, gl] = [floats(results.wgsl), floats(results.glsl)];
  const outputs = ['eval', 'sample wi + pdf', 'sample weight', 'albedo'];
  const worst = outputs.map(() => ({ error: 0, at: '' }));
  const covered = { eval: 0, delta: 0, transmitted: 0, invalid: 0 };
  let lobes = 0;
  cases.forEach((c, k) => {
    const base = 16 * k;
    if (results.wgsl[base + 11] !== results.glsl[base + 11]) lobes++;
    covered.eval += wgsl[base + 3]! > 0 ? 1 : 0;
    covered.delta += results.wgsl[base + 11]! & 4 ? 1 : 0;
    covered.transmitted += wgsl[base + 6]! < 0 ? 1 : 0;
    covered.invalid += wgsl[base + 7]! === 0 ? 1 : 0;
    for (let i = 0; i < 16; i++) {
      if (i === 11) continue;
      const [expected, actual] = [wgsl[base + i]!, gl[base + i]!];
      // Relative; below 0.01 absolute, where a relative error means nothing to the image.
      const error = Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-2);
      const output = worst[Math.floor(i / 4)]!;
      if (!(error <= output.error)) Object.assign(output, { error: Number.isNaN(error) ? Infinity : error, at: `${c.name} #${k}: ${expected} vs ${actual}` });
    }
  });
  console.log('bsdf', JSON.stringify(covered), 'lobe mismatches', lobes, worst.map((w, i) => `${outputs[i]} ${w.error.toExponential(1)}`).join(', '));
  expect(covered.eval).toBeGreaterThan(cases.length / 3);
  expect(covered.delta).toBeGreaterThan(50);
  expect(covered.transmitted).toBeGreaterThan(100);
  expect(lobes).toBe(0);
  worst.forEach((w, i) => expect(w.error, `${outputs[i]}: ${w.at}`).toBeLessThan(1e-3));
});
