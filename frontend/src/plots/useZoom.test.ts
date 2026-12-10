import { describe, expect, it } from "vitest";
import { niceTicks, rescaled, SCALE_MARGIN_FRACTION, TICK_MARGIN_IN_STEPS } from "./useZoom";

describe("an axis's round ticks", () => {
  it("start on the range's first end where it is on a step to a float's rounding, past it beyond a margin", () => {
    // From 0.1 + 0.2, a float's rounding past 0.3: as from 0.3, a tick a tenth.
    expect(niceTicks(0.3, 1, 7)).toEqual([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]);
    expect(niceTicks(0.1 + 0.2, 1, 7)).toEqual(niceTicks(0.3, 1, 7));
    // A margin and more past 0.3: from 0.4.
    expect(niceTicks(0.3 + 2 * TICK_MARGIN_IN_STEPS * 0.1, 1, 7)[0]).toBe(0.4);
  });
});

describe("a scale Ctrl and the wheel gave", () => {
  it("is the plot's own where it is 1 to a float's rounding, rescaled a margin and more off it", () => {
    expect(rescaled(1)).toBe(false);
    // The wheel's ups and downs a float's rounding off 1 (as (0.1 + 0.2) / 0.3 is).
    expect(rescaled((0.1 + 0.2) / 0.3)).toBe(false);
    expect(rescaled(1 + 2 * SCALE_MARGIN_FRACTION)).toBe(true);
    expect(rescaled(1 - 2 * SCALE_MARGIN_FRACTION)).toBe(true);
  });
});
