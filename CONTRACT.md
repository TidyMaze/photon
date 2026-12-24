# Photon: shared contract

WebGPU path tracer for Chrome. Goals: maximum performance and photo-realistic images.
This file is the interface between modules.

## Conventions

- Right-handed, +Y up, metres. A camera with no rotation looks along -Z.
- Colours are linear Rec.709. Textures of colour are sRGB-encoded and decoded by the sampler.
- Directions given to the BSDF are in the local shading frame: +Z is the shading normal.
- `wo` points towards the viewer, `wi` towards the light. Both leave the surface, unit length.
- Triangle front face: counter-clockwise, geometric normal `normalize(cross(e1, e2))`.
- Emission is two-sided. A triangle whose emissive is textured is left out of the light list and only found by BSDF rays.
- Equirectangular map: `dir_to_equirect` / `equirect_to_dir` in `common.wgsl`, nothing else.

## Shader modules

`src/shaders/*.wgsl`, composed by `shader('name', ...)` from `src/shaders/compose.ts`.
A module names its dependencies with a line `//!use name`. No module redeclares another's symbol.
Prefix every private helper with the module name (`bvh_`, `bsdf_`, `env_`, `light_`, `rng_`).

| Module | Owns | Public functions |
|---|---|---|
| `common` | constants, frames, equirect, ray offset, luminance | see file |
| `rng` | sampler state | `rng_offset(sample: u32) -> vec2f` (subpixel offset of a sample, in pixels, the same everywhere), `rng_init(pixel: vec2u, sample: u32)`, `rand1() -> f32`, `rand2() -> vec2f`, `rand3() -> vec3f` |
| `bvh` | group 0 bindings 0, 1 | `trace_closest(o, d, tmin, tmax) -> Hit`, `trace_any(o, d, tmin, tmax) -> bool`, `trace_hit_triangle() -> mat3x3f` (v0, e1, e2 of the last closest hit) |
| `bsdf` | nothing | `bsdf_eval(m: Bsdf, wo, wi) -> vec4f` (rgb = f * abs(cos), a = pdf), `bsdf_sample(m: Bsdf, wo, u: vec3f) -> BsdfSample`, `bsdf_albedo(m: Bsdf, wo) -> vec3f` |
| `env` | group 0 bindings 6 to 9 | `env_radiance(d) -> vec3f`, `env_pdf(d) -> f32`, `env_sample(u: vec3f) -> EnvSample` |
| `lights` | group 0 binding 5 | `light_sample(p, u: vec3f) -> LightSample`, `light_pdf(p, hitPos, n, emissive) -> f32` (solid angle, `n` geometric normal of the emitter) |
| `pathtrace` | group 0 bindings 2, 3, 4, 10, 11, 12 and group 1 | entry point |

## Group 0: scene

| Binding | Type | Content |
|---|---|---|
| 0 | `storage array<BvhNode>` | BVH nodes, 20 words each |
| 1 | `storage array<BvhTriangle>` | BVH-ordered triangles, 12 words each: `v0.xyz, bitcast(original triangle index)`, `e1.xyz, 0`, `e2.xyz, 0`. A triangle split between leaves is there once per leaf |
| 2 | `storage array<vec4u>` | per original triangle: `i0, i1, i2, material` |
| 3 | `storage array<vec4u>` | per vertex: `octahedral normal (2x16 snorm), octahedral tangent (2x16 snorm), bitcast(u), bitcast(v)`. Tangent sign is bit 0 of the tangent word |
| 4 | `storage array<Material>` | `Material` below |
| 5 | `storage Lights` | header `count: u32, totalPower: f32, pad, pad`, then emissive triangles with their alias table |
| 6 | `uniform EnvParams` | rotation, intensity, map size, sun direction, sun cone, sun radiance |
| 7 | `texture_2d<f32>` | environment map, rgba16float |
| 8 | `sampler` | environment sampler, linear, repeat in u, clamp in v |
| 9 | `storage array<vec2u>` | environment CDF: one entry per row, then one per texel: `bitcast(cumulated weight), search start` |
| 10 | `texture_2d_array<f32>` | colour textures, rgba8unorm-srgb, mipmapped |
| 11 | `texture_2d_array<f32>` | data textures (normal, roughness, metallic), rgba8unorm, mipmapped |
| 12 | `sampler` | material sampler, trilinear, repeat |

`maxStorageBuffersPerShaderStage` is 10 on the target and must be asked for in `requestDevice` (the default is 8): 7 are used here, 2 by the path queues of group 2, 1 is left.

The subpixel offset of a sample is the same for the whole image, so that silhouettes hold together at 1 sample per pixel. The lens, the lights and the lobes draw their own numbers per pixel.

## Group 1 outputs of the path tracer, inputs of the denoiser (render resolution)

| Texture | Format | Content |
|---|---|---|
| `radiance` | rgba16float | noisy radiance of this frame (mean of its samples), a = 1 |
| `albedo` | rgba16float | `bsdf_albedo` of the first hit, all lobes together, never of the lobe drawn. 1 for the sky and for surfaces with delta lobes only |
| `normal` | rgba16float | xyz world shading normal of the first hit (0 for the sky), w roughness |
| `depth` | rg32float | x distance to the primary hit (-1 for the sky), y material index |

The three guides describe the same first hit, whatever happens to the path after it: a guide that depends on the lobe drawn is noise the denoiser puts back.

## Group 1 of the path tracer

| Binding | Type | Content |
|---|---|---|
| 0 | `uniform Frame` | camera, previous camera, size, samples already traced, samples per frame, bounces, clamp |
| 1 to 4 | `texture_storage_2d<write>` | `radiance`, `albedo`, `normal`, `depth` above |

## Frame pipeline

1. `PathTracer.encode(encoder, frame)`: n samples per pixel into the four textures.
2. `Accumulator`: unbiased running mean in rgba32float, for radiance, albedo and normal. Reset on any change of camera, scene or parameter. Given the sequence index of a one sample frame, it also builds `picture`, the mean where each sample serves every pixel its filter reaches (`share.wgsl`, offsets from `rng_offset`), with their mean squared luminance in alpha: what a still camera shows without OIDN, and what corrects OIDN's result with it. Denoisers take `radiance`, whose pixels are independent.
3. `Denoiser.encode(encoder, inputs) -> GPUTexture`: temporal reprojection + variance-guided a-trous filter, on albedo-demodulated radiance. Used while the camera moves and for the first frames after it stops: those of full size, from the third on, are also the first samples of the `Accumulator`, so they are traced with its sequence and no clamp.
4. `Oidn`: when the camera is still, denoises the accumulated mean with its accumulated albedo and normal, on the same GPUDevice. Restarted at growing sample counts, aborted by any change. `Unbias` then moves its result back towards `picture` where the two differ by more than the noise of `picture`, and again as samples come in: that mix is what is shown.
5. `Display.encode(encoder, source, target, settings)`: exposure, bloom, tone mapping (AgX), dithering, to the canvas.

## Tests

- `bun run test`: Vitest in Node. Shaders run for real on Metal through Dawn (`webgpu` package), see `test/gpu.ts`.
- `bun run e2e`: Playwright in the installed Chrome.
- TDD: the test is written first and seen red for the right reason. Statistical tests use a fixed seed.
- Expected values come from closed forms or brute force, never from the code under test.
- Chrome is checked at every milestone, not only at the end: `bunx playwright test e2e/<your>.spec.ts` (headless, installed Chrome).
  `e2e/shaders.spec.ts` already compiles every module of `src/shaders` in Chrome.

## WebGL2 renderer (`src/gl/`)

Runs where WebGPU is missing or refuses its limits: phones above all. No new library. Same scene data, same random numbers and
same estimator as the WGSL, so both give nearly the same image sample for sample: the tests compare them.

- `context.ts`: `createGl`, `createProgram`, `createTexture`, `createTarget`, `draw`. Every pass goes through `draw`.
- `shaders/*.glsl`, composed by `glsl('name', ...)`. Each is the twin of the WGSL module of the same name, with the same function names
  and comments only where it differs. A change to one is made to the other.
- Off screen, row 0 is the top of the image, pixel = `ivec2(gl_FragCoord.xy)`. Only the display turns it over.
- Storage buffers become `RGBA32UI` textures (never float ones: a small integer seen as a float is a denormal and may be flushed).
- One shader loop traces the shadow ray of a vertex and then the next segment (`bvh_trace`): a lane does not wait for the
  slowest shadow ray of its SIMD group. A path that ends still traces its last shadow ray. One loop for traversal and shading
  was slower (no subgroup operations to gather the lanes).
- GLSL ES 3.00 has no `bitCount`, `findMSB`, `findLSB`, `bitfieldReverse`, `unpackUnorm4x8`: written by hand.

| Unit | Interface |
|---|---|
| `scene.ts` | `createGlScene(context, scene: SceneData): Promise<GlScene>`; `GlScene { inputs: Record<string, Texture>; values: Record<string, number \| ArrayLike<number>>; setEnvironment(desc): Promise<void>; destroy() }`, passed as they are to `draw` |
| `tracer.ts` | `compileTracer(context): Promise<Program>`; `new GlTracer(context, program, width, height)`; `output: Target` with textures radiance, albedo, normal + roughness (`RGBA16F`), distance + material (`distanceFormat`), as the WebGPU tracer writes them; `render(scene, { camera, sample, clamp?, maxBounces? }, rows?)` one sample, radiance alpha = its squared luminance; `destroy()` |
| `accumulator.ts` | `GlAccumulator.create(context, width, height)`; `add(tracer.output)`, one sample; `samples`; `radiance` (independent pixels, for the denoisers), `picture` (shared mean: every sample serves the pixels its filter reaches, at the offset `rng_offset` of the rng module), `albedo`, `normal`, `distance: Texture`; `reset()`; `destroy()` |
| `denoiser.ts` | `GlDenoiser.create(context)`; `moving(inputs, camera, previousCamera, reset): Texture` (reprojection + a-trous on one sample); `still(accumulator): Texture` (a-trous on the mean, fading to `picture` as the mean converges, in place of OIDN); `destroy()` |
| `display.ts` | `GlDisplay.create(context)`; `draw(source: Texture, { exposure, bloom })` to the canvas; `destroy()` |
| `viewer.ts` | `GlViewer.create(canvas, callbacks)`, with every public member of `Viewer` |
