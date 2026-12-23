/** Vose's method. `table` is the content of binding 9: bitcast(probability), alias index. */
export function buildAliasTable(weights: Float32Array): { table: Uint32Array<ArrayBuffer>; total: number } {
  const count = weights.length;
  const total = weights.reduce((sum, weight) => sum + weight, 0);
  const scaled = Float64Array.from(weights, (weight) => (total > 0 ? (weight * count) / total : 1));
  const table = new Uint32Array(count * 2);
  const probability = new Float32Array(table.buffer);

  const small: number[] = [];
  const large: number[] = [];
  scaled.forEach((value, i) => (value < 1 ? small : large).push(i));
  while (small.length > 0 && large.length > 0) {
    const low = small.pop()!;
    const high = large[large.length - 1]!;
    probability[2 * low] = scaled[low]!;
    table[2 * low + 1] = high;
    scaled[high]! -= 1 - scaled[low]!;
    if (scaled[high]! < 1) small.push(large.pop()!);
  }
  // What is left is 1 up to rounding.
  for (const i of small.concat(large)) {
    probability[2 * i] = 1;
    table[2 * i + 1] = i;
  }
  return { table, total };
}
