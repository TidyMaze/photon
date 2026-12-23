import { describe, expect, test } from 'vitest';
import { shader } from '../src/shaders/compose';
import { compute } from './gpu';

const DIRECTIONS = `
fn direction(i: u32) -> vec3f {
  let z = 1.0 - 2.0 * (f32(i) + 0.5) / 256.0;
  let phi = f32(i) * 2.39996323;
  return vec3f(sqrt(1.0 - z * z) * cos(phi), sqrt(1.0 - z * z) * sin(phi), z);
}`;

async function perDirection(body: string): Promise<Float32Array> {
  const code = `${shader('common')}${DIRECTIONS}
    @group(3) @binding(0) var<storage, read_write> out: array<f32>;
    @compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
      let d = direction(id.x);
      ${body}
    }`;
  return new Float32Array(await compute({ code, outputBytes: 256 * 4, workgroups: [4] }));
}

describe('common.wgsl', () => {
  test('equirect mapping round-trips every direction', async () => {
    const errors = await perDirection('out[id.x] = distance(equirect_to_dir(dir_to_equirect(d)), d);');
    expect(Math.max(...errors)).toBeLessThan(2e-3);
  });

  test('the centre of the equirect map is -Z and its top is +Y', async () => {
    const values = await perDirection(`
      let forward = distance(dir_to_equirect(vec3f(0.0, 0.0, -1.0)), vec2f(0.5, 0.5));
      let up = distance(equirect_to_dir(vec2f(0.3, 0.0)), vec3f(0.0, 1.0, 0.0));
      out[id.x] = forward + up;`);
    expect(Math.max(...values)).toBeLessThan(1e-5);
  });

  test('frame_from_normal is a right-handed orthonormal basis whose third column is the normal', async () => {
    const errors = await perDirection(`
      let f = frame_from_normal(d);
      let gram = transpose(f) * f;
      out[id.x] = distance(gram[0], vec3f(1.0, 0.0, 0.0)) + distance(gram[1], vec3f(0.0, 1.0, 0.0))
        + distance(cross(f[0], f[1]), d) + distance(f[2], d);`);
    expect(Math.max(...errors)).toBeLessThan(1e-5);
  });

  test('offset_ray leaves the surface on the side of the normal', async () => {
    const sides = await perDirection('let p = d.yzx * 37.0; out[id.x] = dot(offset_ray(p, d) - p, d);');
    expect(Math.min(...sides)).toBeGreaterThan(0);
    expect(Math.max(...sides)).toBeLessThan(5e-3);
  });

  test('camera_project inverts camera_direction, and flags what is behind the camera', async () => {
    const errors = await perDirection(`
      let c = Camera(vec3f(1.0, 2.0, 3.0), 0.0, 0.7 * vec3f(0.0, 0.0, -1.0), 1.0, 0.4 * vec3f(0.0, 1.0, 0.0), 0.0, vec3f(1.0, 0.0, 0.0), 0.0);
      let uv = 0.5 + 0.5 * d.xy;
      let ray = normalize(camera_direction(c, uv));
      out[id.x] = distance(camera_project(c, c.position + 5.0 * ray), vec3f(uv, 5.0))
        + abs(camera_project(c, c.position - 5.0 * ray).z + 1.0);`);
    expect(Math.max(...errors)).toBeLessThan(1e-4);
  });

  test('the top left of the image looks up and left', async () => {
    const values = await perDirection(`
      let c = Camera(vec3f(0.0), 0.0, vec3f(1.0, 0.0, 0.0), 1.0, vec3f(0.0, 1.0, 0.0), 0.0, vec3f(0.0, 0.0, -1.0), 0.0);
      out[id.x] = distance(camera_direction(c, vec2f(0.0)), vec3f(-1.0, 1.0, -1.0));`);
    expect(Math.max(...values)).toBeLessThan(1e-6);
  });

  test('oct_decode inverts the octahedral projection', async () => {
    const errors = await perDirection(`
      let p = d.xy / (abs(d.x) + abs(d.y) + abs(d.z));
      let folded = (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
      out[id.x] = distance(oct_decode(select(folded, p, d.z >= 0.0)), d);`);
    expect(Math.max(...errors)).toBeLessThan(1e-5);
  });
});

describe('test harness', () => {
  test('a shader that does not compile fails with its line', async () => {
    await expect(compute({ code: 'fn main() { let x = ; }', outputBytes: 4, workgroups: [1] })).rejects.toThrow(/1:\d+/);
  });

  test('an unknown module is named', () => {
    expect(() => shader('nope')).toThrow('Unknown shader module "nope"');
  });

  test('a shared dependency is joined once', () => {
    expect(shader('common', 'common').match(/fn luminance/g)).toHaveLength(1);
  });
});
