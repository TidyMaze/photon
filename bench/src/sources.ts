import { createHash } from 'node:crypto';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';

/** One hash of every file under the directories: what Photon was when something was measured or exported. */
export function sourceHash(directories: string[]): string {
  const hash = createHash('sha256');
  for (const directory of directories) {
    for (const name of (readdirSync(directory, { recursive: true }) as string[]).sort()) {
      const path = join(directory, name);
      if (!statSync(path).isFile()) continue;
      const content = readFileSync(path);
      hash.update(`${relative(directory, path)}\0${content.length}\0`).update(content);
    }
  }
  return hash.digest('hex').slice(0, 16);
}

export function assertSameSources(records: { key: string; sources?: string }[], current: string): void {
  const other = records.find((record) => record.sources !== current);
  if (other) {
    throw new Error(`"${other.key}" was measured with sources ${other.sources}, they are now ${current}: move the log away to start over`);
  }
}
