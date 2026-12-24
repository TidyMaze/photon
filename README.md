# Photon

A photorealistic path tracer that runs in the browser: on WebGPU, or on WebGL2 where WebGPU is missing.

**[Open the demo](https://tidymaze.github.io/photon/)** (a recent Chrome, Edge, Safari or Firefox, on a computer or a phone; about 40 MB of assets in all, loaded scene by scene)

![Still life: copper pot, whisky glass, lemon and vases](docs/nature-morte.jpg)

| Materials | Outdoors, low sun | Cornell box |
|---|---|---|
| ![Materials](docs/materiaux.jpg) | ![Outdoors](docs/exterieur.jpg) | ![Cornell box](docs/cornell.jpg) |

The interface is in French. Drag to turn, scroll or pinch to get closer, double-click or double-tap to focus, H to hide the panel.
Drop a `.glb`, a self-contained `.gltf` or a `.hdr` file on the page to open it.

## How it works

- **Path tracing** in WGSL compute shaders, with the surviving paths regrouped between bounces.
- **Without WebGPU**: a second renderer in WebGL2 fragment shaders. It draws the same samples from the same random
  numbers, so the tests compare both images. The page picks the engine by itself; `?moteur=webgl` forces WebGL2.
- **BVH**: 8-wide compressed nodes, built in a worker by Rust compiled to WebAssembly SIMD.
- **Materials**: GGX with visible normal sampling and energy compensation, clear coat, sheen, rough and nested glass.
- **Light**: HDR maps, a physical sky with its sun, emissive triangles, combined by multiple importance sampling. Rays aim
  at what is brighter than the rest of the map, and leave the rest to the material.
- **Sampling**: Owen-scrambled Sobol sequences. Once the camera is still, each sample serves every pixel its filter reaches,
  not only its own.
- **Denoising**: a spatio-temporal filter while the camera moves, Open Image Denoise once it is still (an edge-aware filter
  on WebGL2).
- **Display**: thin lens, bloom, AgX tone mapping.

The interfaces between modules are in [CONTRACT.md](CONTRACT.md).

## Run it

Needs [Bun](https://bun.sh), Rust and [wasm-pack](https://github.com/rustwasm/wasm-pack).

```bash
bun install
bun run wasm
bun run dev
```

`bun run test` runs the shaders for real in Node, through Dawn. `bun run e2e` drives the installed Chrome.

`bench/` compares Photon with three-gpu-pathtracer and Blender Cycles on the same scenes. No final results yet.

## Known limits

- Shadow rays treat glass as opaque, and there is no alpha cut-out.
- Out-of-focus areas stay grainy while the camera moves.
- WebGL2 is slower for each sample, starts grainier, and halves the 2K textures. It traces at most 700,000 pixels, scaled
  up to the screen, as phones do on WebGPU too.
- Developed and tested on one machine, an Apple M5: in Chrome, and in the engines of Safari and Firefox at phone size.
  No real phone and no other GPU has been tried.

## Third-party work

- Models, textures and HDR maps: [Poly Haven](https://polyhaven.com), CC0, credited in [CREDITS.md](public/assets/CREDITS.md).
- Denoising weights: [Intel Open Image Denoise](https://github.com/RenderKit/oidn-weights), Apache License 2.0.
- [oidn-web](https://github.com/pissang/oidn-web) (MIT) and [glTF Transform](https://github.com/donmccurdy/glTF-Transform) (MIT).
