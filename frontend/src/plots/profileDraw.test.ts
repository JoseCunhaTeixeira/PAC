import { describe, expect, it } from "vitest";
import { drawProfileAxis, LANE, nearestOnScreen } from "./profileDraw";

describe("the position drawn nearest a point of a profile plot", () => {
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

describe("the profile's position axis", () => {
  const colors = { axis: "#000", tick: "#000", title: "#000" };
  const nameEndX = LANE.left - 12;
  const values = (written: { text: string; x: number; align: CanvasTextAlign }[]) =>
    written.filter(({ align }) => align === "center");
  const leftOf = ({ text, x }: { text: string; x: number }) => x - (text.length * 6) / 2;

  it("writes a value that would run into its name clear of it, the first with its unit", () => {
    // The view starting on a tick: its value under the name, centred; moved right just clear of it.
    const { context, written } = recordingContext();
    drawProfileAxis(context, [-20, 80], 500, colors);
    expect(written.filter(({ text }) => text === "Position").map(({ x }) => x)).toEqual([nameEndX]);
    const [first, ...others] = values(written);
    expect(first.text).toBe("-20 m");
    expect(leftOf(first)).toBe(nameEndX + 6);
    for (const value of others) expect(leftOf(value)).toBeGreaterThan(nameEndX + 6);
    expect(others.every(({ text }) => !text.endsWith(" m"))).toBe(true);
  });

  it("writes a value centred on its tick where the name leaves it room", () => {
    const { context, written } = recordingContext();
    drawProfileAxis(context, [-25, 75], 500, colors);
    expect(values(written)[0]).toEqual({ text: "-20 m", x: LANE.left + 0.05 * 500, align: "center" });
  });

  it("keeps the last value within the canvas", () => {
    // The view ending on a tick whose value is wider than the room right of the lanes.
    const { context, written } = recordingContext();
    drawProfileAxis(context, [0, 10_000], 500, colors);
    const last = values(written).at(-1)!;
    expect(last.text).toBe("10\u202f000"); // grouped by a narrow space
    expect(last.x + (last.text.length * 6) / 2).toBe(LANE.left + 500 + LANE.right);
  });
});
