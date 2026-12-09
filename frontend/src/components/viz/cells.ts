import { useEffect, useEffectEvent } from "react";
import type { SchemaCell as Cell } from "../../schema";

// Moving along a stage's units: the one before and after the selected, every unit of the line,
// an arrow's click or ← and → away.

/** The cells before and after `key` along the line. */
export function neighbours(cells: Cell[], key: string | null): { before: Cell | null; after: Cell | null } {
  // Every position along the line, whatever its state; records without a shot (a passive line)
  // in their order.
  const placed = cells.some((cell) => cell.x_m !== null)
    ? cells.filter((cell) => cell.x_m !== null).sort((a, b) => (a.x_m ?? 0) - (b.x_m ?? 0))
    : cells;
  const index = placed.findIndex((cell) => cell.key === key);
  if (index < 0) return { before: null, after: placed[0] ?? null };
  return { before: placed[index - 1] ?? null, after: placed[index + 1] ?? null };
}

/** ← and → call `step` with -1 and 1, but in a form's fields or with a modifier held. */
export function useArrowKeys(step: (direction: -1 | 1) => void) {
  const onStep = useEffectEvent(step);
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      const target = event.target as HTMLElement | null;
      if (target?.closest("input, select, textarea, [contenteditable='true']")) return;
      event.preventDefault();
      onStep(event.key === "ArrowLeft" ? -1 : 1);
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
}

/** The cell a click on a line's plot at `position` selects: the nearest holding a result (a
 * smoothed section's columns fall between windows), the nearest of all when none does. */
export function nearestCell(cells: Cell[], positionM: number): Cell | null {
  const placed = cells.filter((cell): cell is Cell & { x_m: number } => cell.x_m !== null);
  const done = placed.filter((cell) => cell.status !== "none");
  let best: (Cell & { x_m: number }) | null = null;
  for (const cell of done.length ? done : placed) {
    if (best === null || Math.abs(cell.x_m - positionM) < Math.abs(best.x_m - positionM)) best = cell;
  }
  return best;
}
