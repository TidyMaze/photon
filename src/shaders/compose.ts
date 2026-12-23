const sources = import.meta.glob<string>('./*.wgsl', { query: '?raw', import: 'default', eager: true });

/** Joins shader modules with everything they `//!use`, dependencies first, each module once. */
export function shader(...names: string[]): string {
  const visited = new Set<string>();
  const parts: string[] = [];
  names.forEach((name) => visit(name, visited, parts));
  return parts.join('\n');
}

function visit(name: string, visited: Set<string>, parts: string[]): void {
  if (visited.has(name)) return;
  visited.add(name);
  const source = sources[`./${name}.wgsl`];
  if (source === undefined) throw new Error(`Unknown shader module "${name}"`);
  for (const [, dependency] of source.matchAll(/^\/\/!use (\w+)$/gm)) visit(dependency!, visited, parts);
  parts.push(source);
}
