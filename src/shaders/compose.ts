/** Joins shader modules with everything they `//!use`, dependencies first, each module once. `sources` is by file name. */
export function composer(sources: Record<string, string>): (...names: string[]) => string {
  const byName = new Map(Object.entries(sources).map(([path, source]) => [path.replace(/^.*\/|\.\w+$/g, ''), source]));
  return (...names) => {
    const visited = new Set<string>();
    const parts: string[] = [];
    names.forEach((name) => visit(byName, name, visited, parts));
    return parts.join('\n');
  };
}

export const shader = composer(import.meta.glob<string>('./*.wgsl', { query: '?raw', import: 'default', eager: true }));

function visit(byName: Map<string, string>, name: string, visited: Set<string>, parts: string[]): void {
  if (visited.has(name)) return;
  visited.add(name);
  const source = byName.get(name);
  if (source === undefined) throw new Error(`Unknown shader module "${name}"`);
  for (const [, dependency] of source.matchAll(/^\/\/!use (\w+)$/gm)) visit(byName, dependency!, visited, parts);
  parts.push(source);
}
