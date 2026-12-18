// The inversion's sampling, as the seismic inversion page's fields bound it.

/** The fewest iterations a chain may run: `perKeptCount` (a kept model's) after its burn-in, the
 * one given or, left empty (null), a quarter of the iterations as sigpipe takes it (one at
 * least). */
export function fewestIterations(burnInCount: number | null, perKeptCount: number): number {
  if (burnInCount !== null) return burnInCount + perKeptCount;
  let count = perKeptCount + 1;
  while (count - Math.max(1, Math.floor(count / 4)) < perKeptCount) count += 1;
  return count;
}
