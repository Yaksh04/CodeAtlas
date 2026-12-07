// What the tour page works out for itself.

import { COLUMN, ROW } from "./layout.ts";
import type { Position } from "./layout.ts";
import type { ClusterLink, TourStep } from "./types.ts";

export const LEVEL = 110;
export const BESIDE = 230;

/**
 * Turn a left-to-right `layout` into a top-to-bottom one, which keeps a long chain readable in
 * a narrow column. Every other level is shifted so that a line skipping a level stays visible.
 */
export function downwards(places: ReadonlyMap<string, Position>): Map<string, Position> {
  return new Map(
    [...places].map(([id, { x, y }]) => {
      const level = x / COLUMN;
      return [id, { x: (y / ROW) * BESIDE + (level % 2) * (BESIDE / 2), y: level * LEVEL }];
    }),
  );
}

/** How deep each step sits under the first: a step is indented below the one that calls it. */
export function depths(steps: readonly Pick<TourStep, "number" | "parent">[]): Map<number, number> {
  const found = new Map<number, number>();
  for (const { number, parent } of steps) {
    found.set(number, parent === null ? 0 : (found.get(parent) ?? 0) + 1);
  }
  return found;
}

/**
 * One line per pair of groups, pointing the way with more uses (the lower id on a tie), so the
 * map stays readable. `weight` counts that direction only.
 */
export function mainLinks(links: readonly ClusterLink[]): ClusterLink[] {
  const best = new Map<string, ClusterLink>();
  for (const link of links) {
    const pair = [link.source, link.target].sort((a, b) => a - b).join("-");
    const old = best.get(pair);
    const better =
      !old || link.weight > old.weight || (link.weight === old.weight && link.source < old.source);
    if (better) best.set(pair, link);
  }
  return [...best.values()].sort((a, b) => a.source - b.source || a.target - b.target);
}
