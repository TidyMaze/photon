import { Document, WebIO } from '@gltf-transform/core';
import { expect, type Page } from '@playwright/test';
import { PNG } from 'pngjs';

export const SLOW = { timeout: 150_000 };
export const DEMOS = ['nature-morte', 'materiaux', 'cornell', 'exterieur'];

export function watchErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on('console', (message) => message.type() === 'error' && errors.push(message.text()));
  page.on('pageerror', (error) => errors.push(error.message));
  return errors;
}

export const samples = async (page: Page) => Number(await page.locator('#samples').textContent());
export const waitForSamples = (page: Page, atLeast: number) =>
  expect.poll(() => samples(page), SLOW).toBeGreaterThanOrEqual(atLeast);

export async function open(page: Page, scene = 'cornell', more = ''): Promise<void> {
  await page.goto(`/?scene=${scene}${more}`);
  await expect(page.locator('#message')).toBeHidden(SLOW);
  await waitForSamples(page, 1);
}

/** The picture without the panel, once it has `atLeast` samples. */
export async function picture(page: Page, atLeast = 48): Promise<PNG> {
  await waitForSamples(page, atLeast);
  await page.locator('#panel, #toggle').evaluateAll((all) => all.forEach((one) => (one.style.opacity = '0')));
  const shot = PNG.sync.read(await page.screenshot());
  await page.locator('#panel, #toggle').evaluateAll((all) => all.forEach((one) => (one.style.opacity = '')));
  return shot;
}

/** Mean absolute difference of the colour channels, in 8-bit steps. */
export function difference(a: PNG, b: PNG): number {
  expect([b.width, b.height]).toEqual([a.width, a.height]);
  let sum = 0;
  for (let i = 0; i < a.data.length; i++) if (i % 4 !== 3) sum += Math.abs(a.data[i]! - b.data[i]!);
  return sum / (a.width * a.height * 3);
}

export const brightness = (shot: PNG) => shot.data.reduce((sum, value, i) => (i % 4 === 3 ? sum : sum + value), 0) / (shot.width * shot.height * 3);

export async function slide(page: Page, id: string, value: number): Promise<void> {
  await page.locator(`#${id}`).fill(String(value));
}

export async function drop(page: Page, name: string, bytes: Uint8Array): Promise<void> {
  const transfer = await page.evaluateHandle(
    ([fileName, content]) => {
      const data = new DataTransfer();
      data.items.add(new File([Uint8Array.from(atob(content), (c) => c.charCodeAt(0))], fileName));
      return data;
    },
    [name, Buffer.from(bytes).toString('base64')] as const,
  );
  await page.dispatchEvent('body', 'drop', { dataTransfer: transfer });
}

/** A red tetrahedron: 4 triangles. */
export async function tetrahedron(): Promise<Uint8Array> {
  const document = new Document();
  const buffer = document.createBuffer();
  const attribute = (type: 'VEC3' | 'SCALAR', array: Float32Array<ArrayBuffer> | Uint16Array<ArrayBuffer>) =>
    document.createAccessor().setType(type).setArray(array).setBuffer(buffer);
  const primitive = document
    .createPrimitive()
    .setAttribute('POSITION', attribute('VEC3', new Float32Array([1, 1, 1, -1, -1, 1, -1, 1, -1, 1, -1, -1])))
    .setIndices(attribute('SCALAR', new Uint16Array([0, 1, 3, 0, 2, 1, 0, 3, 2, 1, 2, 3])))
    .setMaterial(document.createMaterial().setBaseColorFactor([0.8, 0.05, 0.05, 1]).setMetallicFactor(0));
  const node = document.createNode().setMesh(document.createMesh().addPrimitive(primitive));
  document.createScene().addChild(node);
  return new WebIO().writeBinary(document);
}

/** A uniform blue sky, with flat scanlines. */
export function blueSky(): Uint8Array {
  const [width, height] = [16, 8];
  const header = Buffer.from(`#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y ${height} +X ${width}\n`);
  return Buffer.concat([header, Buffer.from(Array.from({ length: width * height }, () => [20, 40, 220, 129]).flat())]);
}
