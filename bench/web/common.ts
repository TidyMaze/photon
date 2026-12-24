import type { CameraDesc } from '../../src/types';

export interface SceneMeta {
  camera: CameraDesc;
  /** Null: black surroundings. */
  environment: { url: string; rotation: number; intensity: number } | null;
}

export interface Config {
  glb: string;
  meta: SceneMeta;
  width: number;
  height: number;
  /** three-gpu-pathtracer only. */
  megakernel?: boolean;
  /** Photon only. */
  samplesPerDispatch?: number;
  /** Photon only: the image is `Accumulator.picture`, as a still camera shows it, traced one sample at a time. */
  shared?: boolean;
}

/** What both web engines offer to the runner. */
export interface Engine {
  /** From the first fetch of the scene to the first image on the GPU. */
  load: { totalMs: number; bvhMs: number };
  /** Milliseconds per sample per pixel over at least `seconds`, after a warm-up. */
  time(seconds: number): Promise<{ msPerSample: number; samples: number; ms: number }>;
  /** A fresh mean of `samples` samples per pixel. `reference` draws from another random sequence. */
  render(samples: number, reference: boolean): Promise<string>;
}

export const MAX_BOUNCES = 12;

export async function fetchBytes(url: string): Promise<Uint8Array> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return new Uint8Array(await response.arrayBuffer());
}

export function toBase64(bytes: Uint8Array): string {
  let text = '';
  for (let at = 0; at < bytes.length; at += 0x8000) text += String.fromCharCode(...bytes.subarray(at, at + 0x8000));
  return btoa(text);
}

/** Top-down RGBA floats to the base64 of its RGB floats. */
export function encodeImage(rgba: Float32Array, pixels: number): string {
  const rgb = new Float32Array(pixels * 3);
  for (let i = 0; i < pixels; i++) rgb.set(rgba.subarray(i * 4, i * 4 + 3), i * 3);
  return toBase64(new Uint8Array(rgb.buffer));
}
