import { describe, expect, it } from "vitest";
import { INVERTED_TONES, invertedCell, railItems } from "./railStates";
import type { RailTone } from "./PositionRail";
import type { SchemaCell as Cell } from "../schema";

// A window's cell on an inversion page's rail: inverted, said as Visualization says it, whatever
// its checks; not inverted yet, the page's lines; not to be inverted, why.

const cell = (status: Cell["status"]): Cell => ({
  key: "xmid_2.5",
  x_m: 2.5,
  status,
  hover: ["xmid 2.5 m", "Inverted: within limits"],
  parts: [],
  modes: [0],
});

describe("a window's cell on an inversion's rail", () => {
  it("is off where it cannot be inverted, saying why", () => {
    expect(invertedCell(2.5, cell("pass"), "No fundamental mode picked", ["Not inverted"])).toEqual({
      xmidM: 2.5,
      tone: "off",
      title: "xmid 2.5 m\nNo fundamental mode picked",
    });
  });

  it("is inverted whatever its measures, in Visualization's words", () => {
    for (const status of ["pass", "beyond"] as const)
      expect(invertedCell(2.5, cell(status), null, ["Not inverted"])).toEqual({
        xmidM: 2.5,
        tone: "inverted",
        title: "xmid 2.5 m\nInverted: within limits",
        modes: [],
      });
  });

  it("is refused where a check refused its model, in Visualization's words", () => {
    expect(invertedCell(2.5, cell("refused"), null, ["Not inverted"])).toEqual({
      xmidM: 2.5,
      tone: "refused",
      title: "xmid 2.5 m\nInverted: within limits",
      modes: [],
    });
  });

  it("is not inverted where its inversion failed, its hover Visualization's", () => {
    const failed = { ...cell("failed"), hover: ["xmid 2.5 m", "Failed", "Failed to invert: no mode 0"] };
    expect(invertedCell(2.5, failed, null, ["Not inverted"])).toEqual({
      xmidM: 2.5,
      tone: "none",
      title: "xmid 2.5 m\nFailed\nFailed to invert: no mode 0",
      modes: [],
    });
  });

  it("lists in its legend the states present, refused and left out among them", () => {
    expect(railItems(INVERTED_TONES, new Set<RailTone>(["left", "refused", "inverted"]))).toEqual([
      ["inverted", "inverted"],
      ["refused", "refused"],
      ["left", "left out"],
    ]);
  });

  it("is none, not inverted yet, in the page's lines", () => {
    for (const state of [undefined, cell("none")])
      expect(invertedCell(2.5, state, null, ["rayleigh_0", "Not inverted"])).toEqual({
        xmidM: 2.5,
        tone: "none",
        title: "xmid 2.5 m\nrayleigh_0\nNot inverted",
        modes: [],
      });
  });

  it("is left out where the user left it out at the assistant's picks, until it is inverted", () => {
    for (const state of [undefined, cell("none")])
      expect(invertedCell(2.5, state, null, ["rayleigh_0", "Not inverted"], [], true)).toEqual({
        xmidM: 2.5,
        tone: "left",
        title: "xmid 2.5 m\nrayleigh_0\nNot inverted\nLeft out at the assistant's picks",
        modes: [],
      });
    expect(invertedCell(2.5, cell("pass"), null, ["Not inverted"], [], true).tone).toBe("inverted");
  });

  it("holds the modes of its curves to invert, as the picking page's cell its picked ones; none where it cannot be inverted", () => {
    for (const state of [undefined, cell("pass")])
      expect(invertedCell(2.5, state, null, ["Not inverted"], [0, 1]).modes).toEqual([0, 1]);
    expect(invertedCell(2.5, cell("pass"), "No curve for the chosen modes", ["Not inverted"], [0, 1]).modes).toBeUndefined();
  });
});
