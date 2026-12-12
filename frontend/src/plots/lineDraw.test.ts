import { describe, expect, it } from "vitest";
import { nearestOnScreen } from "./lineDraw";

describe("the position drawn nearest a point of a line plot", () => {
  // Each metre 10 px along.
  const xOf = (positionM: number) => 10 * positionM;

  it("is the nearest within the tolerance", () => {
    expect(nearestOnScreen([0, 1, 2], xOf, 12, 5)).toBe(1);
    expect(nearestOnScreen([2, 0, 1], xOf, 18, 5)).toBe(0);
  });

  it("is none beyond the tolerance", () => {
    expect(nearestOnScreen([0, 1, 2], xOf, 35, 4)).toBe(-1);
    expect(nearestOnScreen([], xOf, 0, 4)).toBe(-1);
  });

  it("is the last of those drawn as near", () => {
    expect(nearestOnScreen([0, 2], xOf, 10, 10)).toBe(1);
    expect(nearestOnScreen([1, 1], xOf, 10, 2)).toBe(1);
  });
});
