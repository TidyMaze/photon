import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { assertSameSources, sourceHash } from '../src/sources';

const root = mkdtempSync(join(tmpdir(), 'bench-sources-'));
mkdirSync(join(root, 'scene'));
writeFileSync(join(root, 'scene/mesh.ts'), 'a');
afterAll(() => rmSync(root, { recursive: true }));

describe('sourceHash', () => {
  it('follows the content and the names of the files', () => {
    const before = sourceHash([root]);
    expect(sourceHash([root])).toBe(before);
    writeFileSync(join(root, 'scene/mesh.ts'), 'b');
    const changed = sourceHash([root]);
    expect(changed).not.toBe(before);
    writeFileSync(join(root, 'scene/other.ts'), '');
    expect(sourceHash([root])).not.toBe(changed);
  });
});

describe('assertSameSources', () => {
  it('lets a log of the same sources resume', () => {
    expect(() => assertSameSources([{ key: 'a', sources: 'x' }], 'x')).not.toThrow();
    expect(() => assertSameSources([], 'x')).not.toThrow();
  });
  it('refuses a log written with other sources, or with none recorded', () => {
    expect(() => assertSameSources([{ key: 'a', sources: 'y' }], 'x')).toThrow(/a/);
    expect(() => assertSameSources([{ key: 'b' }], 'x')).toThrow(/b/);
  });
});
