import { describe, expect, it } from "vitest";
import { drawLineAxis, LANE, nearestOnScreen } from "./lineDraw";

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

/** A canvas's 2D context recording the text written on it, each character 6 px wide. */
function recordingContext() {
  const written: { text: string; x: number; align: CanvasTextAlign }[] = [];
  const context = {
    font: "",
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    textAlign: "start" as CanvasTextAlign,
    textBaseline: "alphabetic" as CanvasTextBaseline,
    beginPath() {},
    moveTo() {},
    lineTo() {},
    stroke() {},
    measureText: (text: string) => ({ width: text.length * 6 }),
    fillText(text: string, x: number) {
      written.push({ text, x, align: context.textAlign });
    },
  };
  return { context: context as unknown as CanvasRenderingContext2D, written };
}

describe("the line's position axis", () => {
  const colors = { axis: "#000", tick: "#000", title: "#000" };
  const nameEndX = LANE.left - 12;

  it("leaves out a value that would run into its name, the first written with its unit", () => {
    // The view starting on a tick: its value centred on the lanes' left edge, under the name.
    const { context, written } = recordingContext();
    drawLineAxis(context, [-20, 80], 500, colors);
    expect(written.filter(({ text }) => text === "Position").map(({ x }) => x)).toEqual([nameEndX]);
    const values = written.filter(({ align }) => align === "center");
    expect(values.map(({ text }) => text)).not.toContain("-20 m");
    expect(values.map(({ text }) => text)).not.toContain("-20");
    for (const { text, x } of values) expect(x - (text.length * 6) / 2).toBeGreaterThanOrEqual(nameEndX + 4);
    expect(values[0].text.endsWith(" m")).toBe(true);
    expect(values.filter(({ text }) => text.endsWith(" m"))).toHaveLength(1);
  });

  it("writes the first value where the name leaves it room", () => {
    const { context, written } = recordingContext();
    drawLineAxis(context, [-25, 75], 500, colors);
    expect(written.filter(({ align }) => align === "center")[0].text).toBe("-20 m");
  });
});
