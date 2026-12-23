import { describe, expect, test } from 'vitest';
import { buildAliasTable } from '../src/light/alias';

function implied(table: Uint32Array): number[] {
  const count = table.length / 2;
  const probability = new Float32Array(table.buffer);
  const result = new Array<number>(count).fill(0);
  for (let i = 0; i < count; i++) {
    const keep = probability[2 * i]!;
    const alias = table[2 * i + 1]!;
    expect(alias).toBeLessThan(count);
    result[i]! += keep / count;
    result[alias]! += (1 - keep) / count;
  }
  return result;
}

describe('buildAliasTable', () => {
  test('implied probabilities are the normalised weights', () => {
    const weights = Float32Array.from({ length: 1000 }, (_, i) => (i % 7 === 0 ? 0 : ((i * 7919) % 101) ** 2));
    const sum = weights.reduce((a, b) => a + b, 0);
    const { table, total } = buildAliasTable(weights);
    expect(total).toBeCloseTo(sum, 0);
    implied(table).forEach((p, i) => expect(p).toBeCloseTo(weights[i]! / sum, 8));
  });

  test('a zero weight is never returned', () => {
    const { table } = buildAliasTable(new Float32Array([0, 3, 0, 1e-3, 0]));
    implied(table).forEach((p, i) => i % 2 === 0 && expect(p).toBe(0));
  });

  test('all zero weights give a uniform table', () => {
    const { table, total } = buildAliasTable(new Float32Array(4));
    expect(total).toBe(0);
    expect(implied(table)).toEqual([0.25, 0.25, 0.25, 0.25]);
  });
});
