import { describe, expect, test } from 'vitest';
import { createEnvironment } from '../src/light/environment';
import { generateSky } from '../src/light/sky';
import { shader } from '../src/shaders/compose';
import type { Vec3 } from '../src/types';
import { compute, gpuBuffer, gpuDevice } from './gpu';

const DEGREE = Math.PI / 180;
const sky = (elevation: number, turbidity = 2) => generateSky(elevation * DEGREE, turbidity);
type Sky = ReturnType<typeof sky>;

/** Texel at an elevation in degrees and a map azimuth in turns from the sun. */
function at({ width, height, data }: Sky, elevation: number, turns: number): Vec3 {
  const x = Math.floor((((0.5 + turns) % 1) + 1) % 1 * width);
  const y = Math.floor(((90 - elevation) / 180) * height);
  const i = (y * width + x) * 3;
  return [data[i]!, data[i + 1]!, data[i + 2]!];
}

const blueness = ([r, , b]: Vec3) => b / r;
const luminance = ([r, g, b]: Vec3) => 0.2126 * r + 0.7152 * g + 0.0722 * b;

describe('generateSky', () => {
  test('the noon zenith is bluer than the horizon', () => {
    const noon = sky(70);
    expect(blueness(at(noon, 85, 0.5))).toBeGreaterThan(2);
    expect(blueness(at(noon, 85, 0.5))).toBeGreaterThan(1.5 * blueness(at(noon, 2, 0.5)));
  });

  test('the sunset sun is redder and dimmer than the noon sun', () => {
    const noon = sky(70).sunRadiance;
    const sunset = sky(2).sunRadiance;
    expect(blueness(sunset)).toBeLessThan(0.3 * blueness(noon));
    expect(luminance(sunset)).toBeLessThan(0.6 * luminance(noon));
  });

  test('the sky glows around the sun', () => {
    const map = sky(30);
    expect(luminance(at(map, 30, 0.01))).toBeGreaterThan(2 * luminance(at(map, 30, 0.5)));
  });

  test('turbidity dims the sun', () => {
    expect(luminance(sky(20, 8).sunRadiance)).toBeLessThan(luminance(sky(20, 2).sunRadiance));
  });

  test.each([45, 0, -3, -20, -90, 90])('with the sun at %i degrees the map is finite and positive', (elevation) => {
    const { data, sunRadiance } = sky(elevation);
    expect(data.every((v) => Number.isFinite(v) && v >= 0)).toBe(true);
    expect(sunRadiance.every((v) => Number.isFinite(v) && v >= 0)).toBe(true);
    if (elevation < -1) expect(sunRadiance).toEqual([0, 0, 0]);
  });

  test('the ground is not black in daylight', () => {
    expect(luminance(at(sky(30), -60, 0.3))).toBeGreaterThan(0.05);
  });

  test('takes less than 100 ms', () => {
    sky(10);
    const start = performance.now();
    sky(35);
    const elapsed = performance.now() - start;
    console.log(`sky generation: ${elapsed.toFixed(1)} ms`);
    expect(elapsed).toBeLessThan(100);
  });
});

/** env_radiance along each direction. */
async function radiance(desc: Parameters<typeof createEnvironment>[1], directions: Vec3[]): Promise<Vec3[]> {
  const env = await createEnvironment(await gpuDevice(), desc);
  const code = `${shader('env')}
    @group(1) @binding(0) var<storage> dirs: array<vec4f>;
    @group(3) @binding(0) var<storage, read_write> out: array<vec4f>;
    @compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3u) {
      out[id.x] = vec4f(env_radiance(dirs[id.x].xyz), 0.0);
    }`;
  const bytes = await compute({
    code,
    outputBytes: directions.length * 16,
    workgroups: [directions.length],
    resources: {
      0: { 6: env.resources[6], 7: env.resources[7], 8: env.resources[8] },
      1: { 0: { buffer: await gpuBuffer(new Float32Array(directions.flatMap((d) => [...d, 0]))) } },
    },
  });
  env.destroy();
  const f = new Float32Array(bytes);
  return directions.map((_, n) => [f[n * 4]!, f[n * 4 + 1]!, f[n * 4 + 2]!]);
}

// Azimuth 0 is -Z, a quarter turn is +X.
const direction = (elevation: number, azimuth: number): Vec3 => [
  Math.cos(elevation) * Math.sin(azimuth),
  Math.sin(elevation),
  -Math.cos(elevation) * Math.cos(azimuth),
];

describe('sky environment', () => {
  test('the sun sits at its azimuth and elevation, the sky is symmetric around it', async () => {
    const [sunElevation, sunAzimuth] = [25 * DEGREE, 2];
    const desc = { kind: 'sky', sunElevation, sunAzimuth, turbidity: 2, intensity: 2 } as const;
    const [sun, beside, left, right] = await radiance(desc, [
      direction(sunElevation, sunAzimuth),
      direction(sunElevation + 1 * DEGREE, sunAzimuth),
      direction(0.6, sunAzimuth - 0.9),
      direction(0.6, sunAzimuth + 0.9),
    ]);
    const expected = sky(25).sunRadiance;
    expect((sun![1] - beside![1]) / (2 * expected[1])).toBeCloseTo(1, 2);
    left!.forEach((c, k) => expect(c / right![k]!).toBeCloseTo(1, 2));
  });
});

describe('hdr environment', () => {
  // 2 x 1 flat scanline: red on the left half turn, green on the right one.
  const file = Buffer.concat([
    Buffer.from('#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n'),
    Buffer.from([128, 0, 0, 129, 0, 128, 0, 129]),
  ]);
  const url = `data:application/octet-stream;base64,${file.toString('base64')}`;

  test('is fetched, rotated and scaled', async () => {
    const [ahead] = await radiance({ kind: 'hdr', url, rotation: Math.PI, intensity: 3 }, [direction(0, Math.PI / 2)]);
    // Half a turn brings the left column to the right of the camera.
    expect(ahead![0]).toBeCloseTo(3, 4);
    expect(ahead![1]).toBeCloseTo(0, 4);
  });

  test('a file that is not an HDR is rejected', async () => {
    const promise = createEnvironment(await gpuDevice(), { kind: 'hdr', url: 'data:,not%20an%20hdr', rotation: 0, intensity: 1 });
    await expect(promise).rejects.toThrow(/Radiance/);
  });
});
