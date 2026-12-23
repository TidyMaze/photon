import { expect, test } from 'vitest';
import { cameraUniform } from '../src/render/camera';
import { shader } from '../src/shaders/compose';
import type { CameraDesc } from '../src/types';
import { compute, gpuBuffer } from './gpu';

const CAMERA: CameraDesc = {
  position: [1, 2, 3],
  target: [4, 2, -1],
  fovY: Math.PI / 2,
  lensRadius: 0.05,
  focusDistance: 7,
  exposure: 0,
};

test('the uniform is read back by common.wgsl as the camera that was described', async () => {
  const code = `${shader('common')}
    @group(0) @binding(0) var<uniform> camera: Camera;
    @group(3) @binding(0) var<storage, read_write> out: array<vec4f>;
    @compute @workgroup_size(1) fn main() {
      // The target, then the point one tangent above and one aspect ratio right of it.
      let right = normalize(camera.right);
      let up = normalize(camera.up);
      let target_ = camera.position + 5.0 * camera.forward;
      out[0] = vec4f(camera_project(camera, target_), 0.0);
      out[1] = vec4f(camera_project(camera, target_ + 5.0 * 2.0 * right + 5.0 * up), 0.0);
      out[2] = vec4f(camera.forward, camera.lensRadius);
      out[3] = vec4f(up, camera.focusDistance);
      out[4] = vec4f(right, camera.pixelAngle);
    }`;
  const uniform = await gpuBuffer(cameraUniform(CAMERA, 200, 100), GPUBufferUsage.UNIFORM);
  const out = new Float32Array(await compute({ code, outputBytes: 80, workgroups: [1], resources: { 0: { 0: { buffer: uniform } } } }));
  const expected = [
    [0.5, 0.5, 5, 0],
    [1, 0, Math.hypot(5, 10, 5), 0],
    [0.6, 0, -0.8, 0.05],
    [0, 1, 0, 7],
    [0.8, 0, 0.6, Math.atan(2 / 100)],
  ].flat();
  expected.forEach((value, i) => expect(out[i], `word ${i}`).toBeCloseTo(value, 5));
});

test('a camera looking straight down still has a basis', () => {
  const words = cameraUniform({ ...CAMERA, position: [0, 5, 0], target: [0, 0, 0] }, 100, 100);
  expect([...words].every(Number.isFinite)).toBe(true);
  expect(Math.hypot(words[4]!, words[5]!, words[6]!)).toBeCloseTo(1);
});
