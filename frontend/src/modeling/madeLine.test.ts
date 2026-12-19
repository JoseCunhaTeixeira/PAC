import { expect, it } from "vitest";
import { COLOR_MAPS } from "../plots/colormaps";
import { drawingView, drawingViews, erasedNote, shownReadout, valueAt } from "./madeLine";

// Two columns 5 m across, two rows 2.5 m down; the lower left cell holding nothing.
const PICTURE = {
  start_m: 0,
  end_m: 10,
  depth_m: 5,
  shear_velocities_m_per_s: [
    [100, 200],
    [null, 300],
  ],
  min_shear_velocity_m_per_s: 100,
  max_shear_velocity_m_per_s: 300,
};

it("reads the value of the cell under a point, none where the cell holds none or off the grid", () => {
  const values = PICTURE.shear_velocities_m_per_s;
  expect(valueAt(PICTURE, values, [2, 1])).toBe(100);
  expect(valueAt(PICTURE, values, [7, 1])).toBe(200);
  expect(valueAt(PICTURE, values, [7, 4])).toBe(300);
  expect(valueAt(PICTURE, values, [2, 4])).toBeNull();
  expect(valueAt(PICTURE, values, [-1, 1])).toBeNull();
  expect(valueAt(PICTURE, values, [11, 1])).toBeNull();
  expect(valueAt(PICTURE, values, [2, 6])).toBeNull();
  expect(valueAt(PICTURE, values, [2, -1])).toBeNull();
});

it("reads the value shown under the pointer, with its name and unit; nothing off the grid or in an empty cell", () => {
  const values = PICTURE.shear_velocities_m_per_s;
  const shown = { picture: PICTURE, values, color: COLOR_MAPS.compressional_velocity, bar: null, name: "Vp", unit: "m/s" };
  expect(shownReadout(shown, [2, 1])).toEqual(["Vp 100 m/s"]);
  expect(shownReadout(shown, [2, 4])).toEqual([]);
  expect(shownReadout(shown, [-1, 1])).toEqual([]);
  expect(shownReadout(null, [2, 1])).toEqual([]);
  expect(shownReadout(shown, null)).toEqual([]);
});

it("offers a drawing Vs, Vp and the density, its soils where it has some, and begins on its first view", () => {
  expect(drawingViews(false).map((view) => view.label)).toEqual(["Vs", "Vp", "Density"]);
  expect(drawingViews(true).map((view) => view.label)).toEqual(["Vs", "Vp", "Density", "Soils"]);
  expect(drawingView(true, null)).toBe("soils");
  expect(drawingView(false, null)).toBe("shear_velocity");
  expect(drawingView(false, "soils")).toBe("shear_velocity");
  expect(drawingView(false, "stray")).toBe("shear_velocity");
  expect(drawingView(true, "density")).toBe("density");
});

it("the erase note says the whole folder may go while the line's drawing is not known", () => {
  expect(erasedNote(false)).toContain("whole folder");
  expect(erasedNote(null)).toContain("whole folder");
  expect(erasedNote(true)).not.toContain("whole folder");
});
