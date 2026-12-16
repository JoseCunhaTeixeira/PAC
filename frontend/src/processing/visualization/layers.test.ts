import { describe, expect, it } from "vitest";
import { areaAt, WATER_TABLE_COLOUR } from "../../plots/plotDraw";
import type { SchemaSoilColumn as SoilColumn } from "../../schema";
import { soilColumnMarks, steps } from "./layers";

// Sand 2 m thick over clay 3 m thick, the water table 1.5 m down.
const COLUMN: SoilColumn = {
  soils: ["sand", "clay"],
  soil_colors: { sand: "#e0c080", clay: "#a07050" },
  thicknesses_m: [2, 3],
  coordination_numbers: [9, 6],
  water_table_depth_m: 1.5,
};

describe("a layered column's steps", () => {
  it("hold each layer's value from its top to the next's, the last down to the bottom", () => {
    expect(steps([0, 2], [9, 6], 5)).toEqual([
      [9, 0],
      [9, 2],
      [6, 2],
      [6, 5],
    ]);
  });
});

describe("a soil column's marks", () => {
  const marks = soilColumnMarks(COLUMN);

  it("are each layer a band in its soil's colour, its soil, thickness and N written in it, top down", () => {
    expect(marks.areas.map((area) => [area.label, area.color, area.written])).toEqual([
      ["sand · 2 m · N 9", "#e0c080", true],
      ["clay · 3 m · N 6", "#a07050", true],
    ]);
    const depthsM = marks.areas.map((area) => area.polygon.map(([, depthM]) => depthM));
    expect(depthsM.map((one) => [Math.min(...one), Math.max(...one)])).toEqual([
      [0, 2],
      [2, 5],
    ]);
  });

  it("have no axis across: the column's bands, its interfaces and its water table alone", () => {
    expect(Object.keys(marks).sort()).toEqual(["areas", "depthRangeM", "refs"]);
  });

  it("mark the water table at its depth, as every plot draws it, and each interface", () => {
    expect(marks.refs.filter((ref) => ref.waterTable)).toEqual([
      { axis: "y", at: 1.5, label: "", color: WATER_TABLE_COLOUR, waterTable: true },
    ]);
    expect(marks.refs.filter((ref) => !ref.waterTable).map((ref) => ref.at)).toEqual([2]);
  });

  it("reach down to the column's bottom, or to the water table below it", () => {
    const [top, bottom] = marks.depthRangeM;
    expect(top).toBe(0);
    expect(bottom).toBeCloseTo(5 * 1.04);
    expect(soilColumnMarks({ ...COLUMN, water_table_depth_m: 8 }).depthRangeM[1]).toBeCloseTo(8 * 1.04);
  });
});

describe("the area under the pointer", () => {
  const { areas } = soilColumnMarks(COLUMN);

  it("is the named one holding it", () => {
    expect(areaAt(areas, 7, 1)?.label).toBe("sand · 2 m · N 9");
    expect(areaAt(areas, 7, 4)?.label).toBe("clay · 3 m · N 6");
    expect(areaAt(areas, 7, 6)).toBeNull();
  });

  it("is the last drawn where named ones overlap, and none where the one holding it is unnamed", () => {
    const over = { label: "over", color: "red", polygon: areas[0].polygon };
    expect(areaAt([...areas, over], 7, 1)?.label).toBe("over");
    expect(areaAt([{ color: "red", polygon: areas[0].polygon }], 7, 1)).toBeNull();
  });
});
