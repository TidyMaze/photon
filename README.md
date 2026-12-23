# Photon

A photorealistic path tracer that runs in Chrome, on WebGPU.

**[Open the demo](https://tidymaze.github.io/photon/)** (Chrome or Edge on a computer with a recent GPU; about 40 MB of assets in all, loaded scene by scene)

![Still life: copper pot, whisky glass, lemon and vases](docs/nature-morte.jpg)

| Materials | Outdoors, low sun | Cornell box |
|---|---|---|
| ![Materials](docs/materiaux.jpg) | ![Outdoors](docs/exterieur.jpg) | ![Cornell box](docs/cornell.jpg) |

The interface is in French. Drag to turn, scroll to get closer, double-click to focus, H to hide the panel.
Drop a `.glb`, a self-contained `.gltf` or a `.hdr` file on the page to open it.

## How it works

- **Path tracing** in WGSL compute shaders, with the surviving paths regrouped between bounces.
- **BVH**: 8-wide compressed nodes, built in a worker by Rust compiled to WebAssembly SIMD.
- **Materials**: GGX with visible normal sampling and energy compensation, clear coat, sheen, rough and nested glass.
- **Light**: HDR maps, a physical sky with its sun, emissive triangles, combined by multiple importance sampling.
- **Sampling**: Owen-scrambled Sobol sequences.
- **Denoising**: a spatio-temporal filter while the camera moves, Open Image Denoise once it is still.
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
- Developed and tested on one machine, an Apple M5 with Chrome. Other GPUs and phones are untested.

## Third-party work

- Models, textures and HDR maps: [Poly Haven](https://polyhaven.com), CC0, credited in [CREDITS.md](public/assets/CREDITS.md).
- Denoising weights: [Intel Open Image Denoise](https://github.com/RenderKit/oidn-weights), Apache License 2.0.
- [oidn-web](https://github.com/pissang/oidn-web) (MIT) and [glTF Transform](https://github.com/donmccurdy/glTF-Transform) (MIT).
