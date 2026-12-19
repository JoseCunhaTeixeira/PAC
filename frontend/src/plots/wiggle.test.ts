import { describe, expect, it } from "vitest";
import { laneHalfWidthPx, WIGGLE_MAX_PX, wiggleOffsetPx } from "./wiggle";

describe("a wiggle's lane", () => {
  it("is half the tightest spacing between traces on either side", () => {
    expect(laneHalfWidthPx(20)).toBe(10);
  });

  it("holds a trace's peak at its edge at the scale's start, WIGGLE_MAX_PX at most", () => {
    expect(wiggleOffsetPx(1, 10, 1)).toBe(10);
    expect(wiggleOffsetPx(-0.5, 10, 1)).toBe(-5);
    expect(wiggleOffsetPx(1, 100, 1)).toBe(WIGGLE_MAX_PX);
  });

  it("scales a trace within it as Ctrl and the wheel ask, clipped at its edges", () => {
    expect(wiggleOffsetPx(0.2, 10, 3)).toBeCloseTo(6);
    expect(wiggleOffsetPx(0.5, 10, 3)).toBe(10);
    expect(wiggleOffsetPx(-0.5, 10, 3)).toBe(-10);
    expect(wiggleOffsetPx(1, 10, 0.5)).toBe(5);
    expect(wiggleOffsetPx(1, 100, 5)).toBe(100);
  });
});
