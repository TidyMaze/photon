import { describe, expect, test } from 'vitest';
import { Denoiser } from '../src/post/denoiser';
import type { Vec3 } from '../src/types';
import { gpuDevice } from './gpu';
import { read, seeded, submit, texture } from './post-gpu';

const W = 96;
const H = 64;
const TAN = 0.5;

interface Surface {
  distance: number;
  normal: Vec3;
  albedo: Vec3;
  /** Exact light on the surface: radiance = albedo * irradiance. */
  irradiance: number;
  material: number;
  roughness: number;
}
/** What a ray from `origin` along `dir` (dir.z = -1) sees, null for the sky. */
type World = (origin: Vec3, dir: Vec3, x: number, y: number) => Surface | null;

const wall = (dir: Vec3, depth: number, over: Partial<Surface> = {}): Surface => ({
  distance: depth * Math.hypot(...dir),
  normal: [0, 0, 1],
  albedo: [0.5, 0.5, 0.5],
  irradiance: 1,
  material: 0,
  roughness: 0.8,
  ...over,
});
const flat: World = (_, dir) => wall(dir, 4);

// `cameraUniform`: position, lens, right, focus, up, pixel angle, forward, pad. Looks along -Z.
const camera = (position: Vec3, width = W, height = H) =>
  new Float32Array([...position, 0, (TAN * width) / height, 0, 0, 1, 0, TAN, 0, (2 * TAN) / height, 0, 0, -1, 0]);

interface Shot {
  position?: Vec3;
  previous?: Vec3;
  reset?: boolean;
  /** Seed of a multiplicative noise uniform in [0, 2], none when absent. */
  noise?: number;
  poison?: (radiance: Float32Array) => void;
}

/** Path tracer outputs for one view of a world, and the noiseless image. */
async function render(world: World, { position = [0, 0, 0], noise, poison }: Shot, width = W, height = H) {
  const n = width * height;
  const radiance = new Float32Array(n * 4);
  const exact = new Float32Array(n * 4);
  const albedo = new Float32Array(n * 4).fill(1);
  const normal = new Float32Array(n * 4);
  const depth = new Float32Array(n * 2);
  const random = seeded(noise ?? 0);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const dir: Vec3 = [(((x + 0.5) / width) * 2 - 1) * TAN * (width / height), (1 - ((y + 0.5) / height) * 2) * TAN, -1];
      const hit = world(position, dir, x, y);
      const factor = noise === undefined ? 1 : 2 * random();
      for (let c = 0; c < 3; c++) {
        exact[4 * i + c] = hit ? hit.albedo[c]! * hit.irradiance : 2;
        radiance[4 * i + c] = exact[4 * i + c]! * factor;
      }
      radiance[4 * i + 3] = 1;
      depth.set(hit ? [hit.distance, hit.material] : [-1, 0], 2 * i);
      if (!hit) continue;
      albedo.set(hit.albedo, 4 * i);
      normal.set([...hit.normal, hit.roughness], 4 * i);
    }
  }
  poison?.(radiance);
  return {
    exact,
    input: radiance,
    textures: {
      radiance: await texture(width, height, radiance),
      albedo: await texture(width, height, albedo),
      normal: await texture(width, height, normal),
      depth: await texture(width, height, depth, 'rg32float'),
    },
  };
}

async function session(world: World, width = W, height = H) {
  const denoiser = new Denoiser(await gpuDevice());
  denoiser.resize(width, height);
  return async (shot: Shot = {}, scene = world) => {
    const { textures, exact, input } = await render(scene, shot, width, height);
    const position = shot.position ?? [0, 0, 0];
    const output = await submit((encoder) =>
      denoiser.encode(encoder, {
        ...textures,
        camera: camera(position, width, height),
        previousCamera: camera(shot.previous ?? position, width, height),
        reset: shot.reset ?? false,
      }),
    );
    return { out: await read(output), exact, input };
  };
}

/** Red channel over the columns [from, to) of every row. */
function region(image: Float32Array, from = 0, to = W, channel = 0): number[] {
  return Array.from({ length: (to - from) * H }, (_, i) => image[(Math.floor(i / (to - from)) * W + from + (i % (to - from))) * 4 + channel]!);
}
const mean = (values: number[]) => values.reduce((a, b) => a + b, 0) / values.length;
const variance = (values: number[]) => {
  const middle = mean(values);
  return mean(values.map((v) => (v - middle) ** 2));
};
const rmse = (a: Float32Array, b: Float32Array, to = W) => {
  const exact = region(b, 0, to);
  return Math.sqrt(mean(region(a, 0, to).map((v, i) => (v - exact[i]!) ** 2)));
};

describe('Denoiser', () => {
  test('a constant image is unchanged', async () => {
    const frame = await session(flat);
    for (let i = 0; i < 3; i++) {
      const { out } = await frame();
      expect(Math.max(...region(out).map((v) => Math.abs(v - 0.5)))).toBeLessThan(2e-3);
    }
  });

  test('one frame of a noisy wall: ten times less variance, same mean', async () => {
    const { out, input } = await (await session(flat))({ noise: 1 });
    expect(variance(region(input)) / variance(region(out))).toBeGreaterThan(10);
    expect(mean(region(out)) / mean(region(input))).toBeCloseTo(1, 2);
  });

  const half = (x: number) => x < W / 2;
  const edges: { name: string; world: World }[] = [
    {
      name: 'albedo',
      world: (_, dir, x) => wall(dir, 4, { albedo: half(x) ? [0.9, 0.1, 0.1] : [0.1, 0.1, 0.9] }),
    },
    {
      name: 'normal',
      world: (_, dir, x) => wall(dir, 4, { normal: half(x) ? [0, 0, 1] : [0.707, 0, 0.707], irradiance: half(x) ? 1 : 0.2 }),
    },
    { name: 'depth', world: (_, dir, x) => wall(dir, half(x) ? 4 : 5, { irradiance: half(x) ? 1 : 0.2 }) },
    { name: 'material', world: (_, dir, x) => wall(dir, 4, { material: half(x) ? 0 : 1, irradiance: half(x) ? 1 : 0.2 }) },
  ];
  test.each(edges)('no light crosses a $name edge', async ({ world }) => {
    const { out, exact } = await (await session(world))({ noise: 2 });
    for (const column of [W / 2 - 1, W / 2]) {
      for (const channel of [0, 2]) {
        const expected = mean(region(exact, column, column + 1, channel));
        expect(mean(region(out, column, column + 1, channel)) / expected).toBeGreaterThan(0.85);
        expect(mean(region(out, column, column + 1, channel)) / expected).toBeLessThan(1.15);
      }
    }
  });

  test('sky pixels pass through untouched', async () => {
    const { out, input } = await (await session((_, dir, _x, y) => (y < 20 ? null : wall(dir, 4))))({ noise: 3 });
    expect(out.slice(0, 20 * W * 4).every((v, i) => i % 4 === 3 || Math.abs(v - input[i]!) < 1e-3)).toBe(true);
  });

  test('with a still camera the error falls frame after frame', async () => {
    const frame = await session(flat);
    const errors: number[] = [];
    for (let i = 0; i < 12; i++) {
      const { out, exact } = await frame({ noise: 10 + i });
      errors.push(rmse(out, exact));
    }
    expect(errors[3]!).toBeLessThan(errors[0]!);
    expect(errors[11]!).toBeLessThan(0.6 * errors[0]!);
  });

  test('history follows the surface under a moving camera', async () => {
    const textured: World = (o, dir) => wall(dir, 4, { irradiance: 1 + 0.6 * Math.sin(6 * (o[0] + 4 * dir[0])) });
    // 1.6 pixels of motion per frame. `reprojected` false lies about the previous camera, which leaves a ghost.
    const pan = async (reprojected: boolean) => {
      const frame = await session(textured);
      let last = await frame({ noise: 20 });
      for (let i = 1; i < 10; i++) {
        const position: Vec3 = [0.1 * i, 0, 0];
        last = await frame({ noise: 20 + i, position, previous: reprojected ? [0.1 * (i - 1), 0, 0] : position });
      }
      const alone = await frame({ noise: 29, position: [0.9, 0, 0], reset: true });
      return { error: rmse(last.out, last.exact), alone: rmse(alone.out, alone.exact) };
    };
    const followed = await pan(true);
    expect(followed.error).toBeLessThan(0.4 * (await pan(false)).error);
    // Bilinear history blurs a little at each sub-pixel step, but must still beat a single frame.
    expect(followed.error).toBeLessThan(0.9 * followed.alone);
  });

  test.each([
    ['another', 1],
    ['the same', 0],
  ])('disoccluded pixels restart their history, the card being of %s material', async (_, material) => {
    // A bright card in front of a dim wall: the camera moves and uncovers part of the wall.
    const scene: World = (o, dir) => {
      const x = o[0] + 2 * dir[0];
      return Math.abs(x) < 0.3 ? wall(dir, 2, { irradiance: 8, material }) : wall(dir, 4, { irradiance: 0.4 });
    };
    const frame = await session(scene);
    for (let i = 0; i < 4; i++) await frame();
    const { out, exact } = await frame({ position: [0.3, 0, 0], previous: [0, 0, 0] });
    const expected = region(exact);
    expect(Math.max(...region(out).map((v, i) => v - expected[i]!))).toBeLessThan(0.05);
  });

  test('a glossy surface does not keep a stale reflection while the camera moves', async () => {
    const lit = (roughness: number, irradiance: number): World => (_, dir) => wall(dir, 4, { roughness, irradiance });
    const after = async (roughness: number) => {
      const frame = await session(lit(roughness, 1));
      for (let i = 0; i < 6; i++) await frame();
      const { out } = await frame({ position: [0.1, 0, 0], previous: [0, 0, 0] }, lit(roughness, 3));
      return mean(region(out, 10, W - 10));
    };
    expect(await after(0.05)).toBeGreaterThan(1.4);
    expect(await after(0.8)).toBeLessThan(1);
  });

  test('reset drops the history', async () => {
    const frame = await session(flat);
    for (let i = 0; i < 4; i++) await frame();
    const bright: World = (_, dir) => wall(dir, 4, { irradiance: 3 });
    expect(mean(region((await frame({}, bright)).out))).toBeLessThan(1);
    expect(mean(region((await frame({ reset: true }, bright)).out))).toBeCloseTo(1.5, 2);
  });

  test('a NaN or infinite pixel does not spread', async () => {
    const frame = await session(flat);
    const poison = (radiance: Float32Array) => {
      radiance[(20 * W + 30) * 4] = NaN;
      radiance[(40 * W + 60) * 4 + 1] = Infinity;
    };
    for (const shot of [{ poison }, {}, {}]) {
      const { out } = await frame(shot);
      expect(out.every(Number.isFinite)).toBe(true);
      expect(Math.max(...region(out).map((v) => Math.abs(v - 0.5)))).toBeLessThan(0.02);
    }
  });

  test('a firefly is removed', async () => {
    const { out } = await (await session(flat))({ poison: (radiance) => (radiance[(20 * W + 30) * 4] = 5000) });
    expect(Math.max(...region(out))).toBeLessThan(0.6);
  });

  // A primary ray jittered over the pixel: along a silhouette the surface under a pixel changes every frame.
  const silhouettes = [
    { name: 'a jittered edge', bump: 0, limit: 0.119 },
    // A normal map or a grazing angle: no two pixels agree on their normal.
    { name: 'a jittered edge on bumpy surfaces', bump: 0.6, limit: 0.35 },
  ];
  test.each(silhouettes)('$name leaves no pixel on its single sample', async ({ bump, limit }) => {
    const EDGE = 0.03;
    const LEFT = 1;
    const RIGHT = 0.4;
    const scene = (seed: number, jittered: boolean): World => {
      const random = seeded(seed);
      return (o, dir) => {
        // A Gaussian of half a pixel; a pixel is 4 / H wide on the wall at depth 4.
        const jitter = jittered ? Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random()) * 0.5 * (4 / H) : 0;
        const left = o[0] + 4 * dir[0] + jitter < EDGE;
        const tilt = jittered ? bump * (2 * random() - 1) : 0;
        const normal: Vec3 = [Math.sin(tilt), 0, Math.cos(tilt)];
        return wall(dir, left ? 4 : 5, { normal, material: left ? 0 : 1, irradiance: left ? LEFT : RIGHT });
      };
    };
    const frame = await session(flat);
    let dark = 0;
    let black = 0;
    let squares = 0;
    let pixels = 0;
    for (let i = 0; i < 8; i++) {
      const position: Vec3 = [0.03 * i, 0, 0];
      // One path per pixel: three in four find no light.
      const sparse = seeded(100 + i);
      const poison = (radiance: Float32Array) => {
        for (let p = 0; p < W * H; p++) {
          const factor = sparse() < 0.25 ? 4 : 0;
          for (let c = 0; c < 3; c++) radiance[4 * p + c]! *= factor;
        }
      };
      const { out } = await frame({ position, previous: [0.03 * Math.max(i - 1, 0), 0, 0], poison }, scene(40 + i, true));
      const { exact } = await render(scene(0, false), { position });
      for (let y = 1; y < H - 1; y++) {
        for (let x = 1; x < W - 1; x++) {
          let darkest = Infinity;
          for (let n = 0; n < 9; n++) darkest = Math.min(darkest, exact[((y + Math.floor(n / 3) - 1) * W + x + (n % 3) - 1) * 4]!);
          const value = out[(y * W + x) * 4]!;
          // The column of the edge, seen from this position, and three pixels either side.
          const column = W / 2 + ((EDGE - position[0]) / 4 / TAN) * (H / 2);
          if (Math.abs(x + 0.5 - column) > 3) continue;
          if (value < 0.5 * darkest) dark++;
          // Next to nothing where every neighbour is lit: the pixel kept its own empty sample.
          if (value < 0.2 * darkest) black++;
          squares += (value - exact[(y * W + x) * 4]!) ** 2;
          pixels++;
        }
      }
    }
    const error = Math.sqrt(squares / pixels);
    console.log(`bump ${bump}: ${black} black and ${dark} dark pixels of ${pixels}, error along the edge ${error.toFixed(4)}`);
    expect(black).toBe(0);
    // Three paths in four find no light here: some averages of a few frames are low by chance.
    expect(dark).toBeLessThan(pixels / 100);
    // What the filter gave before the fallback for lonely pixels.
    expect(error).toBeLessThan(limit);
  });

  // The lip of a glass: a line of pixels that agree with no neighbour, mostly black samples, history long.
  test('a thin rim that nothing resembles leaves no dark pixel', async () => {
    const ROW = 32;
    const rim: World = (_, dir, x, y) => {
      const tilt = y === ROW ? (x % 2 ? 0.8 : -0.8) : 0;
      return wall(dir, 4, { normal: [Math.sin(tilt), 0, Math.cos(tilt)] });
    };
    const frame = await session(rim);
    let dark = 0;
    for (let i = 0; i < 12; i++) {
      const sparse = seeded(200 + i);
      const poison = (radiance: Float32Array) => {
        for (let p = 0; p < W * H; p++) {
          const factor = sparse() < 0.25 ? 4 : 0;
          for (let c = 0; c < 3; c++) radiance[4 * p + c]! *= factor;
        }
      };
      const { out } = await frame({ poison });
      if (i >= 6) for (let x = 0; x < W; x++) if (out[(ROW * W + x) * 4]! < 0.25) dark++;
    }
    console.log(`rim: ${dark} dark pixels of ${6 * W}`);
    expect(dark).toBe(0);
  });

  test('costs under 4 ms at 1280x720', async () => {
    const device = await gpuDevice();
    const denoiser = new Denoiser(device);
    denoiser.resize(1280, 720);
    const { textures } = await render(flat, { noise: 5 }, 1280, 720);
    const inputs = { ...textures, camera: camera([0, 0, 0], 1280, 720), previousCamera: camera([0, 0, 0], 1280, 720), reset: false };
    const querySet = device.createQuerySet({ type: 'timestamp', count: 80 });
    const resolve = device.createBuffer({ size: 640, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size: 640, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    // Sent without waiting for each other: an idle GPU lowers its clock, and the application never leaves it idle.
    const frames = Array.from({ length: 40 }, (_, i) =>
      submit((encoder) => denoiser.encode(encoder, inputs, { querySet, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 })),
    );
    await Promise.all(frames);
    await submit((encoder) => {
      encoder.resolveQuerySet(querySet, 0, 80, resolve, 0);
      encoder.copyBufferToBuffer(resolve, 0, readback, 0, 640);
    });
    await readback.mapAsync(GPUMapMode.READ);
    const stamps = new BigUint64Array(readback.getMappedRange());
    const times = frames.map((_, i) => Number(stamps[2 * i + 1]! - stamps[2 * i]!) / 1e6);
    times.sort((a, b) => a - b);
    console.log(`denoiser 1280x720: median ${times[20]!.toFixed(2)} ms, min ${times[0]!.toFixed(2)} ms`);
    expect(times[20]).toBeLessThan(4);
  });
});
