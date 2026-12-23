// Single scattering in a spherical atmosphere (Nishita), with the coefficients of Bruneton and Hillaire. Lengths in km.
import type { Vec3 } from '../types';
import type { EnvironmentMap } from './environment';
import { SUN_ANGULAR_RADIUS, SUN_CHORD2 } from './sun';

const PLANET = 6360;
const ATMOSPHERE = 6420;
const EYE = PLANET + 0.2;
const RAYLEIGH: Vec3 = [5.802e-3, 13.558e-3, 33.1e-3];
const OZONE: Vec3 = [0.65e-3, 1.881e-3, 0.085e-3];
const MIE_SCATTERING = 3.996e-3;
const MIE_EXTINCTION = 4.44e-3;
const MIE_G = 0.8;
// Above the atmosphere. Chosen so that a white surface under a high sun is near 1 at exposure 0.
const SUN_IRRADIANCE = 5;
const GROUND_ALBEDO: Vec3 = [0.25, 0.22, 0.19];
const GROUND_FADE = (8 * Math.PI) / 180;

const WIDTH = 256;
const HEIGHT = 128;
const VIEW_STEPS = 32;
const SUN_STEPS = 8;

export interface Sky extends EnvironmentMap {
  /** Radiance of the sun disk seen from the ground, black once it has set. */
  sunRadiance: Vec3;
}

/** Densities of air, haze and ozone at a height, relative to sea level (ozone: to its peak). */
function densities(height: number): Vec3 {
  return [Math.exp(-height / 8), Math.exp(-height / 1.2), Math.max(0, 1 - Math.abs(height - 25) / 15)];
}

function transmittance([air, haze, ozone]: Vec3, mieScale: number): Vec3 {
  const through = (c: 0 | 1 | 2) => Math.exp(-(RAYLEIGH[c] * air + MIE_EXTINCTION * mieScale * haze + OZONE[c] * ozone));
  return [through(0), through(1), through(2)];
}

const exitDistance = (radius: number, cos: number) => -radius * cos + Math.sqrt(radius * radius * (cos * cos - 1) + ATMOSPHERE ** 2);

/** Density integrals from a point towards the sun, or null when the planet is in the way. */
function sunDepth(radius: number, cos: number): Vec3 | null {
  if (cos < 0 && radius * radius * (1 - cos * cos) < PLANET * PLANET) return null;
  const step = exitDistance(radius, cos) / SUN_STEPS;
  const depth: Vec3 = [0, 0, 0];
  for (let i = 0; i < SUN_STEPS; i++) {
    const t = (i + 0.5) * step;
    const [air, haze, ozone] = densities(Math.sqrt(radius * radius + t * t + 2 * radius * t * cos) - PLANET);
    depth[0] += air * step;
    depth[1] += haze * step;
    depth[2] += ozone * step;
  }
  return depth;
}

/** Sky radiance along a direction above the horizon. */
function scatter(view: Vec3, sun: Vec3, mieScale: number): Vec3 {
  const cosSun = view[0] * sun[0] + view[1] * sun[1] + view[2] * sun[2];
  const rayleighPhase = (3 / (16 * Math.PI)) * (1 + cosSun * cosSun);
  const g2 = MIE_G * MIE_G;
  const miePhase =
    ((3 / (8 * Math.PI)) * (1 - g2) * (1 + cosSun * cosSun)) / ((2 + g2) * (1 + g2 - 2 * MIE_G * cosSun) ** 1.5);
  const length = exitDistance(EYE, view[1]);
  const depth: Vec3 = [0, 0, 0];
  const radiance: Vec3 = [0, 0, 0];
  for (let i = 0; i < VIEW_STEPS; i++) {
    // Steps grow with the distance: the air near the eye is the densest.
    const step = (length * (2 * i + 1)) / VIEW_STEPS ** 2;
    const t = length * (i / VIEW_STEPS) ** 2 + step / 2;
    const x = view[0] * t;
    const y = EYE + view[1] * t;
    const z = view[2] * t;
    const radius = Math.sqrt(x * x + y * y + z * z);
    const [air, haze, ozone] = densities(radius - PLANET);
    const middle: Vec3 = [depth[0] + (air * step) / 2, depth[1] + (haze * step) / 2, depth[2] + (ozone * step) / 2];
    depth[0] += air * step;
    depth[1] += haze * step;
    depth[2] += ozone * step;
    const toSun = sunDepth(radius, (x * sun[0] + y * sun[1] + z * sun[2]) / radius);
    if (!toSun) continue;
    const through = transmittance([middle[0] + toSun[0], middle[1] + toSun[1], middle[2] + toSun[2]], mieScale);
    const mie = MIE_SCATTERING * mieScale * haze * miePhase;
    for (let c = 0; c < 3; c++) {
      radiance[c]! += SUN_IRRADIANCE * through[c]! * (RAYLEIGH[c]! * air * rayleighPhase + mie) * step;
    }
  }
  return radiance;
}

/** Equirectangular clear sky without the sun disk, the sun being towards -Z at `sunElevation` radians. */
export function generateSky(sunElevation: number, turbidity: number): Sky {
  const mieScale = Math.max(turbidity - 1, 0);
  const sun: Vec3 = [0, Math.sin(sunElevation), -Math.cos(sunElevation)];
  const data = new Float32Array(WIDTH * HEIGHT * 3);
  // The sky is the same on both sides of the sun: compute one, mirror the other.
  const setPair = (x: number, y: number, colour: Vec3) => {
    data.set(colour, (y * WIDTH + x) * 3);
    data.set(colour, (y * WIDTH + WIDTH - 1 - x) * 3);
  };

  const skyIrradiance: Vec3 = [0, 0, 0];
  for (let y = 0; y < HEIGHT / 2; y++) {
    const theta = ((y + 0.5) / HEIGHT) * Math.PI;
    const solidAngle = ((2 * Math.PI) / WIDTH) * (Math.PI / HEIGHT) * Math.sin(theta);
    for (let x = 0; x < WIDTH / 2; x++) {
      const phi = ((x + 0.5) / WIDTH - 0.5) * 2 * Math.PI;
      const view: Vec3 = [Math.sin(theta) * Math.sin(phi), Math.cos(theta), -Math.sin(theta) * Math.cos(phi)];
      const colour = scatter(view, sun, mieScale);
      setPair(x, y, colour);
      for (let c = 0; c < 3; c++) skyIrradiance[c]! += 2 * colour[c]! * Math.cos(theta) * solidAngle;
    }
  }

  const depth = sunDepth(EYE, Math.sin(Math.max(sunElevation, 0)))!;
  const visible = Math.min(Math.max((sunElevation + SUN_ANGULAR_RADIUS) / (2 * SUN_ANGULAR_RADIUS), 0), 1);
  const direct = transmittance(depth, mieScale).map((through) => SUN_IRRADIANCE * through * visible) as Vec3;
  const ground = GROUND_ALBEDO.map(
    (albedo, c) => (albedo * (direct[c]! * Math.max(sun[1], 0) + skyIrradiance[c]!)) / Math.PI,
  ) as Vec3;

  const horizon = (HEIGHT / 2 - 1) * WIDTH;
  for (let y = HEIGHT / 2; y < HEIGHT; y++) {
    const below = ((y + 0.5) / HEIGHT - 0.5) * Math.PI;
    const t = Math.min(below / GROUND_FADE, 1);
    const fade = t * t * (3 - 2 * t);
    for (let x = 0; x < WIDTH / 2; x++) {
      const colour = ground.map((value, c) => data[(horizon + x) * 3 + c]! * (1 - fade) + value * fade) as Vec3;
      setPair(x, y, colour);
    }
  }

  const sunRadiance = direct.map((irradiance) => irradiance / (Math.PI * SUN_CHORD2)) as Vec3;
  return { width: WIDTH, height: HEIGHT, data, sunRadiance };
}
