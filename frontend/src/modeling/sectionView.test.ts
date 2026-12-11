import { describe, expect, it } from "vitest";
import { clampedView, exaggerated, takenSpanM, TRUE_SCALE_MARGIN_FRACTION } from "./sectionView";

// A section 100 m along the line and 40 m deep, fitted to a plot 1 000 px across and 400 px down.
const SPAN_M = [0, 100] as const;
const DEPTH_M = 40;
const PLOT_PX = [1_000, 400] as const;
const WHOLE = { x0M: 0, z0M: 0, xPxPerM: 10, zPxPerM: 10 };

describe("a section's view, as a wheel or a drag leaves it", () => {
  it("zooms out no further than the whole section", () => {
    expect(clampedView({ x0M: -50, z0M: -20, xPxPerM: 5, zPxPerM: 5 }, WHOLE, SPAN_M, DEPTH_M, PLOT_PX)).toEqual(WHOLE);
  });

  it("pans no further than the section's edges, zoomed in", () => {
    const zoomed = { xPxPerM: 20, zPxPerM: 20 };
    expect(clampedView({ ...zoomed, x0M: -30, z0M: 5 }, WHOLE, SPAN_M, DEPTH_M, PLOT_PX)).toEqual({ ...zoomed, x0M: 0, z0M: 5 });
    expect(clampedView({ ...zoomed, x0M: 80, z0M: 30 }, WHOLE, SPAN_M, DEPTH_M, PLOT_PX)).toEqual({ ...zoomed, x0M: 50, z0M: 20 });
  });
});

describe("a section's scale", () => {
  it("is true where down and across are one within a margin, exaggerated beyond it", () => {
    // Down a float's rounding past across (as 0.1 + 0.2 is past 0.3): true.
    expect(exaggerated({ ...WHOLE, zPxPerM: (10 * (0.1 + 0.2)) / 0.3 })).toBe(false);
    expect(exaggerated({ ...WHOLE, zPxPerM: 10 * (1 + TRUE_SCALE_MARGIN_FRACTION / 2) })).toBe(false);
    expect(exaggerated({ ...WHOLE, zPxPerM: 10 * (1 + 2 * TRUE_SCALE_MARGIN_FRACTION) })).toBe(true);
  });
});

describe("the first view", () => {
  it("takes in every receiver and shot: the model's span, widened past any of them a fiftieth of it", () => {
    // The model 0 to 100 m: the end shots half a spacing past a line from 0 to 46 m.
    expect(takenSpanM([0, 100], [-0.5, 0, 46, 46.5])).toEqual([-2.5, 100]);
    expect(takenSpanM([0, 100], [-30, 150])).toEqual([-32, 152]);
    // All well inside it, or none placed: the model's span.
    expect(takenSpanM([0, 100], [10, 50])).toEqual([0, 100]);
    expect(takenSpanM([0, 100], [])).toEqual([0, 100]);
  });
});
