// Place graph nodes in columns: callers to the left of what they call. A node's column is the
// longest chain of edges leading to it, ignoring the edges that would close a cycle.

export type Position = { x: number; y: number };
export const COLUMN = 300;
export const ROW = 84;

export function layout(
  ids: readonly string[],
  edges: readonly { source: string; target: string }[],
): Map<string, Position> {
  const known = new Set(ids);
  const next = new Map<string, string[]>(ids.map((id) => [id, []]));
  for (const { source, target } of edges) {
    if (known.has(source) && known.has(target) && source !== target) next.get(source)!.push(target);
  }
  // depth-first, in a stable order: an edge back to a node being visited closes a cycle
  const order: string[] = [];
  const state = new Map<string, "open" | "done">();
  const forward: [string, string][] = [];
  const visit = (id: string) => {
    state.set(id, "open");
    for (const other of [...next.get(id)!].sort()) {
      if (state.get(other) === "open") continue;
      forward.push([id, other]);
      if (!state.has(other)) visit(other);
    }
    state.set(id, "done");
    order.unshift(id);
  };
  const targets = new Set(edges.map((e) => e.target));
  const roots = [...ids].sort((a, b) => Number(targets.has(a)) - Number(targets.has(b)));
  for (const id of roots) if (!state.has(id)) visit(id);

  const column = new Map<string, number>(ids.map((id) => [id, 0]));
  for (const id of order) {
    for (const [source, target] of forward) {
      if (source === id) column.set(target, Math.max(column.get(target)!, column.get(id)! + 1));
    }
  }
  const used = new Map<number, number>();
  const positions = new Map<string, Position>();
  for (const id of ids) {
    const x = column.get(id)!;
    const y = used.get(x) ?? 0;
    used.set(x, y + 1);
    positions.set(id, { x: x * COLUMN, y: y * ROW });
  }
  return positions;
}
