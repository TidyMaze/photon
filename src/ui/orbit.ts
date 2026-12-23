import type { CameraDesc, Vec3 } from '../types';

/** A camera looking at `target`: angles in radians, azimuth 0 looks along -Z. */
export interface Pose {
  target: Vec3;
  azimuth: number;
  elevation: number;
  distance: number;
}

const MAX_ELEVATION = Math.PI / 2 - 0.02;
const MIN_DISTANCE = 0.02;
const MAX_DISTANCE = 1000;
const DAMPING = 14;
// Height of a full-frame sensor, in metres.
const SENSOR_HEIGHT = 0.024;

const clamp = (x: number, low: number, high: number) => Math.min(Math.max(x, low), high);

export function poseFrom(position: Vec3, target: Vec3): Pose {
  const [x, y, z] = [position[0] - target[0], position[1] - target[1], position[2] - target[2]];
  const distance = Math.hypot(x, y, z);
  return { target: [...target], azimuth: Math.atan2(x, z), elevation: Math.asin(clamp(y / distance, -1, 1)), distance };
}

export function positionOf({ target, azimuth, elevation, distance }: Pose): Vec3 {
  const level = distance * Math.cos(elevation);
  return [
    target[0] + level * Math.sin(azimuth),
    target[1] + distance * Math.sin(elevation),
    target[2] + level * Math.cos(azimuth),
  ];
}

export function orbit(pose: Pose, azimuth: number, elevation: number): Pose {
  return {
    ...pose,
    azimuth: pose.azimuth + azimuth,
    elevation: clamp(pose.elevation + elevation, -MAX_ELEVATION, MAX_ELEVATION),
  };
}

/** Moves the target across the view, `right` and `up` in units of the distance to it. */
export function pan(pose: Pose, right: number, up: number): Pose {
  const [sa, ca, se, ce] = [Math.sin(pose.azimuth), Math.cos(pose.azimuth), Math.sin(pose.elevation), Math.cos(pose.elevation)];
  const rightAxis: Vec3 = [ca, 0, -sa];
  const upAxis: Vec3 = [-se * sa, ce, -se * ca];
  const target = pose.target.map((x, k) => x + pose.distance * (right * rightAxis[k]! + up * upAxis[k]!)) as Vec3;
  return { ...pose, target };
}

/** Positive moves away. Multiplicative, so the eye never reaches the target. */
export function dolly(pose: Pose, amount: number): Pose {
  return { ...pose, distance: clamp(pose.distance * Math.exp(amount), MIN_DISTANCE, MAX_DISTANCE) };
}

/** One damped step towards `goal`; returns `goal` itself once there. */
export function ease(current: Pose, goal: Pose, seconds: number): Pose {
  const share = 1 - Math.exp(-DAMPING * seconds);
  const mix = (a: number, b: number) => a + (b - a) * share;
  const left = Math.max(
    Math.abs(goal.azimuth - current.azimuth),
    Math.abs(goal.elevation - current.elevation),
    Math.abs(goal.distance - current.distance) / goal.distance,
    ...goal.target.map((x, k) => Math.abs(x - current.target[k]!) / goal.distance),
  );
  if (left < 5e-4) return goal;
  return {
    target: current.target.map((x, k) => mix(x, goal.target[k]!)) as Vec3,
    azimuth: mix(current.azimuth, goal.azimuth),
    elevation: mix(current.elevation, goal.elevation),
    distance: mix(current.distance, goal.distance),
  };
}

/** A camera that sees the whole box, slightly from above. */
export function frameBounds(min: Vec3, max: Vec3, fovY: number, aspect: number): CameraDesc {
  const target = min.map((x, k) => (x + max[k]!) / 2) as Vec3;
  const radius = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2;
  const halfAngle = Math.min(fovY / 2, Math.atan(Math.tan(fovY / 2) * aspect));
  const distance = radius / Math.sin(halfAngle);
  const position = positionOf({ target, azimuth: 0, elevation: 0.3, distance });
  return { position, target, fovY, lensRadius: 0, focusDistance: distance, exposure: 0 };
}

/** Lens radius in metres for an f-number, 0 meaning closed (a pinhole). */
export function lensRadiusFor(fNumber: number, fovY: number): number {
  if (fNumber === 0) return 0;
  const focalLength = SENSOR_HEIGHT / 2 / Math.tan(fovY / 2);
  return focalLength / (2 * fNumber);
}

/** The focus plane through the point seen at (u, v) at distance `t` along its ray. */
export function planarDepth(t: number, u: number, v: number, fovY: number, aspect: number): number {
  const tangent = Math.tan(fovY / 2);
  return t / Math.hypot(1, tangent * aspect * (2 * u - 1), tangent * (1 - 2 * v));
}
