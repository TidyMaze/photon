import { expect, test } from '@playwright/test';

// Kept in step with `demos` in src/scene/demos.ts, which only loads inside the page.
const IDS = ['nature-morte', 'materiaux', 'cornell', 'exterieur'];

test('the demo list is the one tested here', async ({ page }) => {
  await page.goto('/');
  const ids = await page.evaluate(async () => {
    const { demos } = (await import('/src/scene/demos.ts' as string)) as typeof import('../src/scene/demos');
    return demos.map((demo) => demo.id);
  });
  expect(ids).toEqual(IDS);
});

for (const id of IDS) {
  test(`${id} loads, packs and uploads without any error`, async ({ page }) => {
    const errors: string[] = [];
    page.on('console', (message) => {
      if (message.type() === 'error') errors.push(message.text());
    });
    page.on('pageerror', (error) => errors.push(error.message));
    await page.goto('/');
    const report = await page.evaluate(async (wanted) => {
      const { demos } = (await import('/src/scene/demos.ts' as string)) as typeof import('../src/scene/demos');
      const { packScene } = (await import('/src/scene/pack.ts' as string)) as typeof import('../src/scene/pack');
      const { uploadTextures } = (await import('/src/scene/textures.ts' as string)) as typeof import('../src/scene/textures');
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      const device = await adapter!.requestDevice();
      device.pushErrorScope('validation');
      const start = performance.now();
      const scene = await demos.find((demo) => demo.id === wanted)!.load();
      const loaded = performance.now();
      packScene(scene);
      uploadTextures(device, scene.colorImages, 'rgba8unorm-srgb');
      uploadTextures(device, scene.dataImages, 'rgba8unorm');
      await device.queue.onSubmittedWorkDone();
      return {
        validation: (await device.popErrorScope())?.message,
        triangles: scene.triangleMaterials.length,
        images: scene.colorImages.length + scene.dataImages.length,
        loadMs: Math.round(loaded - start),
        uploadMs: Math.round(performance.now() - loaded),
      };
    }, id);
    console.log(id, JSON.stringify(report));
    expect(report.validation).toBeUndefined();
    expect(errors).toEqual([]);
  });
}

test('a decoded ImageBitmap keeps its texels, orientation and sRGB bytes in the array', async ({ page }) => {
  await page.goto('/');
  const texels = await page.evaluate(async () => {
    const { uploadTextures } = (await import('/src/scene/textures.ts' as string)) as typeof import('../src/scene/textures');
    const source = new ImageData(2, 2);
    source.data.set([188, 0, 0, 255, 0, 188, 0, 255, 0, 0, 188, 255, 100, 100, 100, 255]);
    const bitmap = await createImageBitmap(source, { premultiplyAlpha: 'none', colorSpaceConversion: 'none' });
    const device = await (await navigator.gpu.requestAdapter())!.requestDevice();
    const texture = uploadTextures(device, [bitmap], 'rgba8unorm-srgb');
    const buffer = device.createBuffer({ size: 512, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: 256 }, [2, 2]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    const bytes = new Uint8Array(buffer.getMappedRange());
    return [...bytes.slice(0, 8), ...bytes.slice(256, 264)];
  });
  expect(texels).toEqual([188, 0, 0, 255, 0, 188, 0, 255, 0, 0, 188, 255, 100, 100, 100, 255]);
});
