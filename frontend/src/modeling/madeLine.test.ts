import { expect, it } from "vitest";
import { erasedNote, valueAt } from "./madeLine";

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

it("the erase note says the whole folder may go while the line's drawing is not known", () => {
  expect(erasedNote(false)).toContain("whole folder");
  expect(erasedNote(null)).toContain("whole folder");
  expect(erasedNote(true)).not.toContain("whole folder");
});
