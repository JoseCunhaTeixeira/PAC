import { describe, expect, it } from "vitest";
import { niceTicks, rescaled, SCALE_MARGIN_FRACTION, TICK_MARGIN_IN_STEPS, trueScaleExtent, trueScaleView, verticalExaggeration } from "./useZoom";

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

describe("an x–z section at true scale", () => {
  // A plot 400 px across and 100 px down.
  const plot = { left: 0, top: 0, width: 400, height: 100 };

  it("shows its whole as many px a metre down as across, as large as it fits, from its top left", () => {
    // 80 m along, 40 m down: 5 px a metre across, 2.5 down; at 2.5 both ways, 160 m across.
    expect(trueScaleExtent({ x: [10, 90], y: [-40, 0] }, plot, false)).toEqual({ x: [10, 170], y: [-40, 0] });
    // 800 m along, 20 m down: 0.5 px a metre across; at 0.5 both ways, 200 m down from the top.
    expect(trueScaleExtent({ x: [0, 800], y: [-20, 0] }, plot, false)).toEqual({ x: [0, 800], y: [-200, 0] });
    // Down growing downward (a depth): from the top as well.
    expect(trueScaleExtent({ x: [0, 800], y: [0, 20] }, plot, true)).toEqual({ x: [0, 800], y: [0, 200] });
  });

  it("zooms to a box showing all of it, about its middle, as much across as down", () => {
    const whole = { x: [0, 160], y: [-40, 0] } as const;
    // A box 20 m across and 10 m down: 20 px a metre across, 10 down; at 10, 40 m across.
    expect(trueScaleView({ x: [50, 70], y: [-30, -20] }, "xy", whole, plot)).toEqual({ x: [40, 80], y: [-30, -20] });
  });

  it("zooms along one axis's strip the other axis as much, about its middle", () => {
    const whole = { x: [0, 160], y: [-40, 0] } as const;
    // The positions' strip asks 40 m across (of 160): 10 m down (of 40), about the middle of the 40 m shown.
    expect(trueScaleView({ x: [60, 100], y: [-40, 0] }, "x", whole, plot)).toEqual({ x: [60, 100], y: [-25, -15] });
    // The elevations' strip asks 20 m down: 80 m across, about the middle of the 160 m shown.
    expect(trueScaleView({ x: [0, 160], y: [-30, -10] }, "y", whole, plot)).toEqual({ x: [40, 120], y: [-30, -10] });
  });

  it("moves a view past the whole's edges back within it, at its scale", () => {
    const whole = { x: [0, 160], y: [-40, 0] } as const;
    expect(trueScaleView({ x: [140, 180], y: [-5, 5] }, "xy", whole, plot)).toEqual({ x: [120, 160], y: [-10, 0] });
  });

  it("is the whole (null) once a view takes it all in", () => {
    const whole = { x: [0, 160], y: [-40, 0] } as const;
    expect(trueScaleView({ x: [-20, 180], y: [-45, 5] }, "xy", whole, plot)).toBeNull();
  });

  it("draws a metre down as long as one across: its exaggeration 1, the plot's own shape off it", () => {
    expect(verticalExaggeration({ x: [0, 160], y: [-40, 0] }, plot)).toBe(1);
    // 80 m across and 40 m down in 400 by 100 px: 5 px a metre across, 2.5 down.
    expect(verticalExaggeration({ x: [10, 90], y: [-40, 0] }, plot)).toBe(0.5);
  });
});
