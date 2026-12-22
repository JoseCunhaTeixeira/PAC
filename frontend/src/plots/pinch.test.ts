import { describe, expect, it } from "vitest";
import { pinchOf } from "./pinch";
import { pinchedView, type PlotRect, type View } from "./useZoom";

const view: View = { x: [0, 100], y: [0, 100] };
const plot: PlotRect = { left: 0, top: 0, width: 100, height: 100 };

describe("pinchOf", () => {
  it("two fingers twice as far apart, about the same middle: a factor of 2", () => {
    expect(
      pinchOf(
        [
          [40, 50],
          [60, 50],
        ],
        [
          [30, 50],
          [70, 50],
        ],
      ),
    ).toEqual({ factor: 2, fromMid: [50, 50], toMid: [50, 50] });
  });
});

describe("pinchedView", () => {
  it("spread twice as far: the view halved about the fingers' middle", () => {
    expect(pinchedView(view, plot, "plot", false, { x: 50, y: 50 }, { x: 50, y: 50 }, 2)).toEqual({ x: [25, 75], y: [25, 75] });
  });

  it("moved without spreading: the point under the fingers follows them", () => {
    expect(pinchedView(view, plot, "plot", false, { x: 50, y: 50 }, { x: 60, y: 50 }, 1)).toEqual({ x: [-10, 90], y: [0, 100] });
  });

  it("over the x axis's strip, x alone", () => {
    expect(pinchedView(view, plot, "x", false, { x: 50, y: 50 }, { x: 50, y: 50 }, 2)).toEqual({ x: [25, 75], y: [0, 100] });
  });

  it("y downward: the value under the middle stays under it", () => {
    const next = pinchedView(view, plot, "plot", true, { x: 50, y: 20 }, { x: 50, y: 20 }, 2);
    expect(next.y[0]).toBeCloseTo(10);
    expect(next.y[1]).toBeCloseTo(60);
  });
});
