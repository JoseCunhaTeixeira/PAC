import { describe, expect, it } from "vitest";
import { answered, digits, type LoadedWindow, nextMode, pickingCell, sameWindow, xmidIndex } from "./picking";
import type {
  SchemaCell as Cell,
  SchemaDispersionImage as DispersionImage,
  SchemaWindowPicks as WindowPicks,
} from "../schema";

// Where the image's traces were recorded (sigpipe's Acquisition): a shot and two receivers; and
// where the image is (its position, between them).
const POSITION: DispersionImage["position"] = { x_m: 1.5, y_m: 0, z_m: 0 };
const ACQUISITION: DispersionImage["acquisition"] = {
  kind: "any",
  source: { x_m: 0, y_m: 0, z_m: 0 },
  receivers: [
    { x_m: 1, y_m: 0, z_m: 0 },
    { x_m: 2, y_m: 0, z_m: 0 },
  ],
};
const IMAGE: DispersionImage = {
  energies: [
    [0, 1],
    [1, 0],
  ],
  frequencies_hz: [5, 10],
  velocities_m_per_s: [100, 200],
  wave_type: "rayleigh",
  velocity_type: "phase",
  acquisition: ACQUISITION,
  position: POSITION,
};
const picksOf = (modes: number[]): WindowPicks => ({
  curves: modes.map((mode) => ({
    wave_type: "rayleigh",
    velocity_type: "phase",
    mode,
    frequencies_hz: [5, 10],
    velocities_m_per_s: [150, 140],
    velocity_stds_m_per_s: null,
    acquisition: ACQUISITION,
    position: POSITION,
  })),
  picked_by: Object.fromEntries(modes.map((mode) => [mode, "hand"])),
  min_wavelength_m: 2,
  max_wavelength_m: 15,
  max_wavelength_in_window_lengths: 3,
});
const FIRST: LoadedWindow = { folder: "line/run_1", xmidM: 2.5, image: IMAGE, picks: picksOf([]) };

describe("a window on the picking page", () => {
  it("is the one named by its run and its middle", () => {
    expect(sameWindow(FIRST, { folder: "line/run_1", xmidM: 2.5 })).toBe(true);
    expect(sameWindow(FIRST, { folder: "line/run_1", xmidM: 5.5 })).toBe(false);
    expect(sameWindow(FIRST, { folder: "line/run_2", xmidM: 2.5 })).toBe(false);
    expect(sameWindow(FIRST, null)).toBe(false);
  });

  it("is named by its middle within a margin, as the backend matches it, never by an exact float", () => {
    // 2.5 m written back through a sum: 2.5000000000000004.
    expect(sameWindow(FIRST, { folder: "line/run_1", xmidM: 0.1 * 3 + 2.2 })).toBe(true);
    expect(sameWindow(FIRST, { folder: "line/run_1", xmidM: 2.51 })).toBe(false);
    expect(xmidIndex([2.5, 5.5, 8.5], 5.5 + 1e-9)).toBe(1);
    expect(xmidIndex([2.5, 5.5, 8.5], 6)).toBe(-1);
  });

  it("takes a pick's answer for itself", () => {
    const picks = picksOf([0]);
    expect(answered(FIRST, { folder: "line/run_1", xmidM: 2.5 }, picks)).toEqual({ ...FIRST, picks });
  });

  it("keeps its own picks when the answer is another window's, come late", () => {
    expect(answered(FIRST, { folder: "line/run_1", xmidM: 5.5 }, picksOf([0]))).toBe(FIRST);
    expect(answered(null, { folder: "line/run_1", xmidM: 5.5 }, picksOf([0]))).toBeNull();
  });
});

describe("the lasso's mode", () => {
  it("is typed as its number's digits alone", () => {
    expect(digits("rayleigh_12x")).toBe("12");
    expect(digits("123")).toBe("12");
  });

  it("is the lowest the window has no curve of", () => {
    expect(nextMode([])).toBe("0");
    expect(nextMode([{ mode: 0 }, { mode: 2 }])).toBe("1");
  });
});

const cellOf = (changes: Partial<Cell>): Cell => ({
  key: "xmid_2.50",
  x_m: 2.5,
  status: "pass",
  hover: ["xmid 2.5 m", "Image: within limits", "Curve: within limits", "rayleigh_0: 40 points", "Also picked: rayleigh_1"],
  value: 12,
  total: null,
  parts: ["pass", "pass"],
  modes: [0, 1],
  ...changes,
});

describe("a window's cell on the picking page's rail", () => {
  it("says what Visualization's says where its overview holds the picks as they are, each mode once", () => {
    const cell = pickingCell({ xmid_m: 2.5, modes: [0, 1], picked_by: "auto" }, cellOf({}));
    expect(cell.title).toBe(cellOf({}).hover.join("\n"));
    expect(cell.title.split("\n").filter((line) => line.includes("rayleigh_1"))).toHaveLength(1);
    expect([cell.tone, cell.parts, cell.modes]).toEqual(["pass", ["pass", "pass"], [0, 1]]);
  });

  it("says the picks as they are now where its overview is behind them, from their parts", () => {
    // Picked by hand since the overview was read: its curve the user's.
    const cell = pickingCell(
      { xmid_m: 2.5, modes: [0, 2], picked_by: "hand" },
      cellOf({ parts: ["note", "none"], modes: [], hover: ["xmid 2.5 m", "Image: beyond limits", "Curve: not picked"] }),
    );
    expect(cell.title).toBe("xmid 2.5 m\nCurve: picked by hand\nPicked: rayleigh_0, rayleigh_2");
    expect([cell.tone, cell.parts]).toEqual(["hand", ["note", "hand"]]);
  });

  it("says a window without its overview's cell by its picks alone", () => {
    expect(pickingCell({ xmid_m: 8.5, modes: [] }, undefined)).toEqual({
      xmidM: 8.5,
      tone: "none",
      title: "xmid 8.5 m\nCurve: not picked",
      parts: undefined,
      modes: [],
    });
    expect(pickingCell({ xmid_m: 8.5, modes: [0], picked_by: "auto" }, undefined).title).toBe(
      "xmid 8.5 m\nCurve: picked automatically\nPicked: rayleigh_0",
    );
  });
});
