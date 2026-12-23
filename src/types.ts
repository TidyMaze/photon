/** CPU-side scene, produced by the glTF loader and the procedural scenes, consumed by the renderer. */
export interface SceneData {
  /** xyz per vertex. */
  positions: Float32Array;
  /** xyz per vertex, unit length. */
  normals: Float32Array;
  /** xyz + handedness per vertex. */
  tangents: Float32Array;
  /** uv per vertex. */
  uvs: Float32Array;
  /** 3 per triangle. */
  indices: Uint32Array;
  /** 1 per triangle, index into `materials`. */
  triangleMaterials: Uint32Array;
  materials: MaterialDesc[];
  /** Index space of `MaterialDesc.baseColorTexture` and `emissiveTexture`. */
  colorImages: ImageSource[];
  /** Index space of `MaterialDesc.normalTexture` and `metallicRoughnessTexture`. */
  dataImages: ImageSource[];
  environment: EnvironmentDesc;
  camera: CameraDesc;
}

export interface RawImage {
  width: number;
  height: number;
  /** RGBA, 8 bits per channel. */
  data: Uint8Array;
}

export type ImageSource = RawImage | ImageBitmap;

export type Vec3 = [number, number, number];

/** glTF metallic-roughness parameters and the ratified KHR extensions the BSDF supports. */
export interface MaterialDesc {
  /** Also the colour of glass seen through both of its faces, or through one thin wall. */
  baseColor: Vec3;
  roughness: number;
  metallic: number;
  emissive: Vec3;
  ior: number;
  transmission: number;
  /** Colour left after light travels `attenuationDistance` metres inside the medium. */
  attenuationColor: Vec3;
  /** 0 means no absorption. */
  attenuationDistance: number;
  clearcoat: number;
  clearcoatRoughness: number;
  sheenColor: Vec3;
  sheenRoughness: number;
  /** A transmissive surface with no inside: soap film, window pane, lampshade. */
  thinWalled: boolean;
  normalScale: number;
  uvScale: [number, number];
  /** Texture indices, -1 when absent. */
  baseColorTexture: number;
  metallicRoughnessTexture: number;
  normalTexture: number;
  emissiveTexture: number;
}

export const DEFAULT_MATERIAL: MaterialDesc = {
  baseColor: [0.8, 0.8, 0.8],
  roughness: 0.5,
  metallic: 0,
  emissive: [0, 0, 0],
  ior: 1.5,
  transmission: 0,
  attenuationColor: [1, 1, 1],
  attenuationDistance: 0,
  clearcoat: 0,
  clearcoatRoughness: 0,
  sheenColor: [0, 0, 0],
  sheenRoughness: 0,
  thinWalled: false,
  normalScale: 1,
  uvScale: [1, 1],
  baseColorTexture: -1,
  metallicRoughnessTexture: -1,
  normalTexture: -1,
  emissiveTexture: -1,
};

export type EnvironmentDesc =
  | { kind: 'constant'; radiance: Vec3 }
  /** Direction towards the sun, in radians. */
  | { kind: 'sky'; sunElevation: number; sunAzimuth: number; turbidity: number; intensity: number }
  | { kind: 'hdr'; url: string; rotation: number; intensity: number };

export interface CameraDesc {
  position: Vec3;
  target: Vec3;
  /** Vertical field of view in radians. */
  fovY: number;
  /** Lens radius in metres, 0 for a pinhole. */
  lensRadius: number;
  focusDistance: number;
  /** Exposure in stops, applied before tone mapping. */
  exposure: number;
}

/** GPU buffers built by the WASM BVH builder. Layouts in CONTRACT.md, group 0 bindings 0 and 1. */
export interface Bvh {
  nodes: Uint32Array;
  triangles: Float32Array;
}
