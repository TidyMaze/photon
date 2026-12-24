import type { EnvironmentDesc, Vec3 } from '../types';
import { luminance } from './emitters';
import { fromHalf, HALF_MAX, toHalf } from './half';
import { parseHdr } from './hdr';
import { generateSky } from './sky';
import { SUN_CHORD2 } from './sun';

export interface EnvironmentMap {
  width: number;
  height: number;
  /** Linear RGB, equirectangular. */
  data: Float32Array;
}

export interface Sun {
  /** Unit vector towards the sun, in world space. */
  direction: Vec3;
  radiance: Vec3;
}

export interface Environment {
  /** Group 0 bindings 6 to 9. */
  resources: { 6: GPUBufferBinding; 7: GPUTextureView; 8: GPUSampler; 9: GPUBufferBinding };
  destroy(): void;
}

const NO_SUN: Sun = { direction: [0, 1, 0], radiance: [0, 0, 0] };

/** What a renderer uploads: the CPU half of an environment, the same for every graphics API. */
export interface PreparedEnvironment {
  width: number;
  height: number;
  /** RGBA half floats. */
  texels: Uint16Array<ArrayBuffer>;
  /** Binding 9: two words per row, then per texel. */
  table: Uint32Array<ArrayBuffer>;
  /** `EnvParams` in env.wgsl. */
  params: Float32Array<ArrayBuffer>;
}

export async function createEnvironment(device: GPUDevice, desc: EnvironmentDesc): Promise<Environment> {
  return upload(device, await prepareEnvironment(desc));
}

export async function prepareEnvironment(desc: EnvironmentDesc): Promise<PreparedEnvironment> {
  switch (desc.kind) {
    case 'constant':
      return encodeEnvironment({ width: 1, height: 1, data: new Float32Array(desc.radiance) }, NO_SUN, 0, 1);
    case 'sky': {
      const { sunElevation, sunAzimuth, turbidity, intensity } = desc;
      const sky = generateSky(sunElevation, turbidity);
      const level = Math.cos(sunElevation);
      const direction: Vec3 = [level * Math.sin(sunAzimuth), Math.sin(sunElevation), -level * Math.cos(sunAzimuth)];
      return encodeEnvironment(sky, { direction, radiance: sky.sunRadiance }, sunAzimuth / (2 * Math.PI), intensity);
    }
    case 'hdr': {
      const response = await fetch(desc.url);
      if (!response.ok) throw new Error(`Environment ${desc.url}: HTTP ${response.status}`);
      const map = parseHdr(new Uint8Array(await response.arrayBuffer()));
      return encodeEnvironment(map, NO_SUN, desc.rotation / (2 * Math.PI), desc.intensity);
    }
  }
}

/** `turns` rotates the map about +Y, in full turns from -Z towards +X. */
export function uploadEnvironment(
  device: GPUDevice,
  map: EnvironmentMap,
  sun: Sun,
  turns: number,
  intensity: number,
): Environment {
  return upload(device, encodeEnvironment(map, sun, turns, intensity));
}

function encodeEnvironment(map: EnvironmentMap, sun: Sun, turns: number, intensity: number): PreparedEnvironment {
  const { width, height } = map;
  const { texels, weights, scale, power } = encodeMap(map);
  const { table, total } = buildCdf(weights, width, height);

  const sunRadiance: Vec3 = [sun.radiance[0] * intensity, sun.radiance[1] * intensity, sun.radiance[2] * intensity];
  const mapIntensity = intensity * scale;
  const sunPower = luminance(sunRadiance) * Math.PI * SUN_CHORD2;
  const mapPower = power * mapIntensity;
  // Counted three times its power: BSDF sampling finds the sky but hardly ever the sun.
  const sunProbability = sunPower > 0 ? (3 * sunPower) / (3 * sunPower + mapPower) : 0;
  // `EnvParams` in env.wgsl.
  const params = new Float32Array([
    ...sun.direction, SUN_CHORD2,
    ...sunRadiance, sunProbability,
    turns, mapIntensity, total > 0 ? 1 / total : 0, 0,
  ]);
  return { width, height, texels, table, params };
}

function upload(device: GPUDevice, { width, height, texels, table, params }: PreparedEnvironment): Environment {
  const paramsBuffer = device.createBuffer({ size: params.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(paramsBuffer, 0, params);
  const cdfBuffer = device.createBuffer({ size: table.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(cdfBuffer, 0, table);
  const texture = device.createTexture({
    size: [width, height],
    format: 'rgba16float',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  device.queue.writeTexture({ texture }, texels, { bytesPerRow: width * 8 }, [width, height]);

  return {
    resources: {
      6: { buffer: paramsBuffer },
      7: texture.createView(),
      8: device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'repeat' }),
      9: { buffer: cdfBuffer },
    },
    destroy() {
      paramsBuffer.destroy();
      cdfBuffer.destroy();
      texture.destroy();
    },
  };
}

/** Binding 9: cumulated weight of the rows, then of the texels of each row. A black map never reads them. */
function buildCdf(weights: Float32Array, width: number, height: number) {
  const table = new Uint32Array(2 * (height + width * height));
  const floats = new Float32Array(table.buffer);
  const rows = new Float64Array(height);
  let total = 0;
  for (let y = 0; y < height; y++) {
    let row = 0;
    for (let x = 0; x < width; x++) row += weights[y * width + x]!;
    let sum = 0;
    for (let x = 0; x < width; x++) {
      sum += weights[y * width + x]!;
      floats[2 * (height + y * width + x)] = row > 0 ? sum / row : (x + 1) / width;
    }
    guide(table, floats, height + y * width, width);
    total += row;
    rows[y] = total;
  }
  for (let y = 0; y < height; y++) floats[2 * y] = total > 0 ? rows[y]! / total : (y + 1) / height;
  guide(table, floats, 0, height);
  return { table, total };
}

/** Second word of entry `from + k`: the first entry of the run above (k - 1) / count. */
function guide(table: Uint32Array, floats: Float32Array, from: number, count: number) {
  let at = 0;
  for (let k = 0; k < count; k++) {
    while (at < count - 1 && floats[2 * (from + at)]! <= (k - 1) / count) at++;
    table[2 * (from + k) + 1] = at;
  }
}

/**
 * MIS compensation (Karlik et al. 2019): what is no brighter than the mean is left to BSDF sampling.
 * A map with nothing clearly above its mean keeps its weights.
 */
function compensate(texels: Uint16Array, weights: Float32Array, solidAngles: Float32Array, width: number, mean: number) {
  if (!weights.some((_, i) => fromHalf(texels[4 * i + 3]!) > 1.01 * mean)) return;
  for (let i = 0; i < weights.length; i++) {
    texels[4 * i + 3] = toHalf(Math.max(fromHalf(texels[4 * i + 3]!) - mean, 0));
    weights[i] = fromHalf(texels[4 * i + 3]!) * solidAngles[Math.floor(i / width)]!;
  }
}

/**
 * Half-float texels and the importance sampling weight of each one.
 * Maps brighter than rgba16float are stored divided by `scale`, so the sun of a photograph keeps its energy.
 * Alpha is the luminance a linear sampler averages over the texel, so light bleeding from a bright neighbour is sampled too.
 */
function encodeMap({ width, height, data }: EnvironmentMap) {
  const brightest = data.reduce((max, value) => (value > max ? value : max), 0);
  const scale = Math.max(1, brightest / HALF_MAX);
  const texels = new Uint16Array(width * height * 4);
  const brightness = new Float32Array(width * height);
  for (let i = 0; i < width * height; i++) {
    const rgb: Vec3 = [0, 0, 0];
    for (let c = 0; c < 3; c++) {
      texels[4 * i + c] = toHalf(Math.max(data[3 * i + c]! / scale, 0) || 0);
      rgb[c] = fromHalf(texels[4 * i + c]!);
    }
    brightness[i] = luminance(rgb);
  }

  const weights = new Float32Array(width * height);
  const solidAngles = new Float32Array(height);
  let power = 0;
  for (let y = 0; y < height; y++) {
    const up = Math.max(y - 1, 0) * width;
    const down = Math.min(y + 1, height - 1) * width;
    const solidAngle = ((2 * Math.PI) / width) * (Math.cos((Math.PI * y) / height) - Math.cos((Math.PI * (y + 1)) / height));
    solidAngles[y] = solidAngle;
    for (let x = 0; x < width; x++) {
      const left = (x + width - 1) % width;
      const right = (x + 1) % width;
      const across = (row: number) => 0.125 * brightness[row + left]! + 0.75 * brightness[row + x]! + 0.125 * brightness[row + right]!;
      const i = y * width + x;
      texels[4 * i + 3] = toHalf(0.125 * across(up) + 0.75 * across(y * width) + 0.125 * across(down));
      weights[i] = fromHalf(texels[4 * i + 3]!) * solidAngle;
      power += weights[i]!;
    }
  }
  compensate(texels, weights, solidAngles, width, power / (4 * Math.PI));
  return { texels, weights, scale, power };
}
