import { expect, test } from '@playwright/test';

test('the Worker builds a BVH in the page and Chrome traces it', async ({ page }) => {
  await page.goto('/');
  const result = await page.evaluate(async () => {
    const { buildBvh } = (await import('/src/bvh/build.ts' as string)) as typeof import('../src/bvh/build');
    const { shader } = (await import('/src/shaders/compose.ts' as string)) as typeof import('../src/shaders/compose');

    // A floor of 40 x 40 unit quads, cell (x, z) at height x: a ray down through it has a known answer.
    const SIDE = 40;
    const positions = new Float32Array(SIDE * SIDE * 12);
    const indices = new Uint32Array(SIDE * SIDE * 6);
    for (let cell = 0; cell < SIDE * SIDE; cell++) {
      const x = cell % SIDE;
      const z = Math.floor(cell / SIDE);
      positions.set([x, x, z, x, x, z + 1, x + 1, x, z + 1, x + 1, x, z], cell * 12);
      indices.set([0, 1, 2, 0, 2, 3].map((corner) => cell * 4 + corner), cell * 6);
    }
    const bvh = await buildBvh(positions, indices);

    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    const device = await adapter!.requestDevice();
    device.pushErrorScope('validation');
    const module = device.createShaderModule({
      code: `${shader('bvh')}
        @group(3) @binding(0) var<storage, read_write> out: array<vec2u>;
        @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
          let o = vec3f(f32(id.x % 40u) + 0.75, 100.0, f32(id.x / 40u) + 0.25);
          let d = vec3f(0.0, -1.0, 0.0);
          let hit = trace_closest(o, d, 0.0, T_MAX);
          out[id.x] = vec2u(hit.tri, u32(100.0 - hit.t + 0.5) + 1000u * u32(trace_any(o, d, 0.0, T_MAX)));
        }`,
    });
    const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module } });
    const upload = (data: Uint32Array | Float32Array) => {
      const buffer = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buffer, 0, data as Uint32Array<ArrayBuffer>);
      return buffer;
    };
    const size = SIDE * SIDE * 8;
    const out = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const bind = (group: number, buffers: GPUBuffer[]) =>
      device.createBindGroup({
        layout: pipeline.getBindGroupLayout(group),
        entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bind(0, [upload(bvh.nodes), upload(bvh.triangles)]));
    pass.setBindGroup(3, bind(3, [out]));
    pass.dispatchWorkgroups((SIDE * SIDE) / 64);
    pass.end();
    encoder.copyBufferToBuffer(out, 0, readback, 0, size);
    device.queue.submit([encoder.finish()]);
    const error = await device.popErrorScope();
    await readback.mapAsync(GPUMapMode.READ);
    const words = new Uint32Array(readback.getMappedRange());

    // The ray over cell (x, z) meets its second triangle at height x.
    const wrong = [];
    for (let cell = 0; cell < SIDE * SIDE; cell++) {
      const expected = [cell * 2 + 1, (cell % SIDE) + 1000];
      if (words[cell * 2] !== expected[0] || words[cell * 2 + 1] !== expected[1]) wrong.push(cell);
    }
    const refused = await buildBvh(new Float32Array(9), new Uint32Array([0, 1, 3])).then(
      () => '',
      (reason: Error) => reason.message,
    );
    return { error: error?.message ?? null, wrong: wrong.slice(0, 5), refused };
  });
  expect(result).toEqual({ error: null, wrong: [], refused: expect.stringContaining('out of range') });
});
