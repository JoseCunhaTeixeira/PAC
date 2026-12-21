// How far a record's traces stray from their positions in every wiggle plot (ProfileGather's): each
// within its lane, half the tightest spacing between traces on either side, so that no two touch;
// Ctrl and the wheel scale it within, a sample past the lane's edge clipped there.

// A trace's peak at its scale's start, px at most, where its lane is wider.
export const WIGGLE_MAX_PX = 40;

/** A trace's lane's half-width on screen, px: half the tightest spacing between traces
 * (`gapPx`). */
export const laneHalfWidthPx = (gapPx: number) => gapPx / 2;

/** How far a sample (`value`, its trace scaled to ±1) strays from its trace, px: `gain` times its
 * lane's half-width (`halfWidthPx`; WIGGLE_MAX_PX at most), clipped at the lane's edges. */
export function wiggleOffsetPx(value: number, halfWidthPx: number, gain: number): number {
  const offsetPx = value * Math.min(WIGGLE_MAX_PX, halfWidthPx) * gain;
  return Math.max(-halfWidthPx, Math.min(halfWidthPx, offsetPx));
}
