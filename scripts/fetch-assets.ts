// Run once by hand: bun scripts/fetch-assets.ts. Downloads the CC0 assets of the demos from Poly Haven.
import { createHash } from 'node:crypto';
import { mkdir, stat, writeFile } from 'node:fs/promises';
import { dirname, join, normalize } from 'node:path';

const BUDGET = 100e6;
const ROOT = new URL('../public/assets/', import.meta.url).pathname;
// A redirect could leave the allowed hosts, so it is an error.
const REQUEST: RequestInit = { headers: { 'User-Agent': 'photon-demo' }, redirect: 'error' };

const HDRIS = ['lythwood_room', 'studio_small_08'];
const TEXTURES: [string, string][] = [['wood_table_001', '2k'], ['marble_01', '2k'], ['rocky_terrain_02', '1k']];
const TEXTURE_MAPS = { Diffuse: 'diff.jpg', nor_gl: 'nor.jpg', arm: 'arm.jpg' };
const MODELS = [
  'ceramic_vase_01', 'brass_pot_01', 'lemon', 'food_apple_01', 'wooden_bowl_01', 'boulder_01', 'tree_stump_01',
];

interface RemoteFile {
  url: string;
  size: number;
  md5: string;
  include?: Record<string, RemoteFile>;
}

interface Planned {
  asset: string;
  path: string;
  file: RemoteFile;
}

async function api(route: string): Promise<any> {
  const response = await fetch(`https://api.polyhaven.com/${route}`, REQUEST);
  if (!response.ok) throw new Error(`${route}: HTTP ${response.status}`);
  return response.json();
}

async function plan(): Promise<Planned[]> {
  const planned: Planned[] = [];
  for (const asset of HDRIS) {
    const files = await api(`files/${asset}`);
    planned.push({ asset, path: `hdri/${asset}.hdr`, file: files.hdri['2k'].hdr });
  }
  for (const [asset, resolution] of TEXTURES) {
    const files = await api(`files/${asset}`);
    for (const [map, name] of Object.entries(TEXTURE_MAPS)) {
      planned.push({ asset, path: `textures/${asset}/${name}`, file: files[map][resolution].jpg });
    }
  }
  for (const asset of MODELS) {
    const gltf: RemoteFile = (await api(`files/${asset}`)).gltf['1k'].gltf;
    planned.push({ asset, path: `models/${asset}/${asset}.gltf`, file: gltf });
    for (const [relative, file] of Object.entries(gltf.include ?? {})) {
      planned.push({ asset, path: `models/${asset}/${relative}`, file });
    }
  }
  return planned;
}

/** The API names the paths and the URLs: both are checked before anything is written. */
function check({ path, file }: Planned): void {
  if (normalize(path) !== path || path.startsWith('..')) throw new Error(`Unsafe path ${path}`);
  const url = new URL(file.url);
  if (url.protocol !== 'https:' || url.hostname !== 'dl.polyhaven.org') throw new Error(`Unexpected URL ${file.url}`);
}

async function download({ path, file }: Planned): Promise<void> {
  const target = join(ROOT, path);
  if ((await stat(target).catch(() => undefined))?.size === file.size) return;
  const response = await fetch(file.url, REQUEST);
  if (!response.ok) throw new Error(`${path}: HTTP ${response.status}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (createHash('md5').update(bytes).digest('hex') !== file.md5) throw new Error(`${path}: checksum mismatch`);
  await mkdir(dirname(target), { recursive: true });
  await writeFile(target, bytes);
}

async function credits(planned: Planned[]): Promise<string> {
  const lines = ['# Assets', '', 'All from [Poly Haven](https://polyhaven.com), CC0.', '', '| Asset | Author | Link | Size |', '|---|---|---|---|'];
  for (const asset of new Set(planned.map((p) => p.asset))) {
    const info = await api(`info/${asset}`);
    const size = planned.filter((p) => p.asset === asset).reduce((sum, p) => sum + p.file.size, 0);
    lines.push(`| ${info.name} | ${Object.keys(info.authors).join(', ')} | https://polyhaven.com/a/${asset} | ${(size / 1e6).toFixed(2)} MB |`);
  }
  return `${lines.join('\n')}\n`;
}

const planned = await plan();
planned.forEach(check);
const total = planned.reduce((sum, p) => sum + p.file.size, 0);
console.log(`${planned.length} files, ${(total / 1e6).toFixed(1)} MB planned`);
if (total > BUDGET) throw new Error('Over the 100 MB budget, nothing downloaded');

let done = 0;
for (const item of planned) {
  await download(item);
  done += item.file.size;
  console.log(`${(done / 1e6).toFixed(1)} MB  ${item.path}`);
}
await writeFile(join(ROOT, 'CREDITS.md'), await credits(planned));
