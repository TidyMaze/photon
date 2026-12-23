import type { CameraDesc, Vec3 } from '../types';

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const scaled = (a: Vec3, length: number): Vec3 => {
  const factor = length / (Math.hypot(...a) || 1);
  return [a[0] * factor, a[1] * factor, a[2] * factor];
};

/** The 16 words of the WGSL struct `Camera`. */
export function cameraUniform(desc: CameraDesc, width: number, height: number): Float32Array {
  const forward = scaled(sub(desc.target, desc.position), 1);
  // Looking straight up or down leaves no horizon to take "right" from.
  const worldUp: Vec3 = Math.abs(forward[1]) > 0.9999 ? [0, 0, -1] : [0, 1, 0];
  const right = scaled(cross(forward, worldUp), 1);
  const up = cross(right, forward);
  const tangent = Math.tan(desc.fovY / 2);
  return new Float32Array([
    ...desc.position, desc.lensRadius,
    ...scaled(right, (tangent * width) / height), desc.focusDistance,
    ...scaled(up, tangent), Math.atan((2 * tangent) / height),
    ...forward, 0,
  ]);
}
