import { describe, expect, it } from "vitest";
import {
  boxedView,
  clampedView,
  DRAG_PX,
  exaggerated,
  MARGIN_LEFT_PX,
  MARGIN_TOP_PX,
  placeText,
  reframedView,
  sectionGrid,
  takenSpanM,
  TRUE_SCALE_MARGIN_FRACTION,
} from "./sectionView";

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

describe("a section's view, as its frame's size changes", () => {
  // The frame grown 60 px down (a problem said under the section gone): its plot 1 000 px by
  // 460 px, the whole section in it 10 px a metre across and 11.5 down.
  const GROWN_PX = [1_000, 460] as const;
  const GROWN_WHOLE = { x0M: 0, z0M: 0, xPxPerM: 10, zPxPerM: 11.5 };

  it("keeps a zoomed view as it was: its scale and its top left", () => {
    const zoomed = { x0M: 30, z0M: 5, xPxPerM: 20, zPxPerM: 20 };
    expect(reframedView(zoomed, WHOLE, GROWN_WHOLE, SPAN_M, DEPTH_M, GROWN_PX)).toEqual(zoomed);
  });

  it("holds a zoomed view to the section's edges in the new frame", () => {
    // At the section's foot, where the taller frame would show below it.
    const zoomed = { x0M: 30, z0M: 20, xPxPerM: 20, zPxPerM: 20 };
    expect(reframedView(zoomed, WHOLE, GROWN_WHOLE, SPAN_M, DEPTH_M, GROWN_PX)).toEqual({ ...zoomed, z0M: 17 });
  });

  it("fits the whole section to the new frame where the view showed it whole", () => {
    expect(reframedView(WHOLE, WHOLE, GROWN_WHOLE, SPAN_M, DEPTH_M, GROWN_PX)).toEqual(GROWN_WHOLE);
  });
});

describe("a zoom's box", () => {
  // The plot's point `xM` along the line and `depthM` down, in the whole view (px of the svg).
  const at = (xM: number, depthM: number) => [MARGIN_LEFT_PX + 10 * xM, MARGIN_TOP_PX + 10 * depthM] as const;

  it("fills the plot, either corner first", () => {
    // 20 m along and 10 m down: 50 px a metre across, 40 down, its middle (40 m, 15 m) the plot's.
    const zoomed = { xPxPerM: 50, zPxPerM: 40, x0M: 30, z0M: 10 };
    expect(boxedView(WHOLE, at(30, 10), at(50, 20), PLOT_PX, false)).toEqual(zoomed);
    expect(boxedView(WHOLE, at(50, 20), at(30, 10), PLOT_PX, false)).toEqual(zoomed);
  });

  it("keeps the true scale, as much across as down, its middle the plot's", () => {
    // 20 m along and 5 m down: the length fills the plot (50 px a metre), the depth does not.
    expect(boxedView(WHOLE, at(30, 10), at(50, 15), PLOT_PX, true)).toEqual({ xPxPerM: 50, zPxPerM: 50, x0M: 30, z0M: 8.5 });
  });

  it("too small to see, is no zoom", () => {
    const [leftPx, topPx] = at(30, 10);
    expect(boxedView(WHOLE, [leftPx, topPx], [leftPx + DRAG_PX, topPx + 100], PLOT_PX, false)).toBeNull();
    expect(boxedView(WHOLE, [leftPx, topPx], [leftPx + 100, topPx + DRAG_PX], PLOT_PX, false)).toBeNull();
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

describe("the place under the pointer, said", () => {
  it("is a position along the line and an elevation", () => {
    expect(placeText([12.5, 3.25])).toBe("Position 12.5 m; elevation -3.25 m");
  });
});

describe("the section's grid, its lines at the axes' ticks", () => {
  it("is 1, 2 or 5 times a power of ten apart, about 80 px across and 44 px down: finer zoomed in", () => {
    expect(sectionGrid(WHOLE, ...PLOT_PX).stepsM).toEqual([10, 5]);
    expect(sectionGrid({ ...WHOLE, xPxPerM: 40, zPxPerM: 40 }, ...PLOT_PX).stepsM).toEqual([2, 1]);
  });

  it("has no steps on a plot with no room", () => {
    expect(sectionGrid(WHOLE, 0, PLOT_PX[1]).stepsM).toBeNull();
  });
});
