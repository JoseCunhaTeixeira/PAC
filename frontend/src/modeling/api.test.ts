import { expect, it } from "vitest";
import { Refused } from "../api";
import { refusedAt, said } from "./api";

it("says a region's refusals at its name, its material's kind dropped, its own at material, and the drawing's bare", () => {
  const refusal = new Refused(422, [
    {
      loc: ["body", "shapes", "regions", 1, "circle", "material", "elastic", "shear_velocity_m_per_s"],
      msg: "Input should be greater than 0",
    },
    {
      loc: ["body", "shapes", "regions", 1, "circle", "material", "elastic"],
      msg: "Value error, compressional_velocity_m_per_s must be above shear_velocity_m_per_s * sqrt(2), got 140 and 100",
    },
    {
      loc: ["body", "shapes", "regions", 0, "layer", "material", "soil", "coordination_number"],
      msg: "Input should be greater than or equal to 1",
    },
    { loc: ["body", "shapes"], msg: "Value error, Soils take their velocities from the water table: draw one" },
  ]);
  expect(said(refusal, ["ground", "lens"])).toEqual([
    "lens, shear_velocity_m_per_s: Input should be greater than 0",
    "lens, material: compressional_velocity_m_per_s must be above shear_velocity_m_per_s * sqrt(2), got 140 and 100",
    "ground, coordination_number: Input should be greater than or equal to 1",
    "Soils take their velocities from the water table: draw one",
  ]);
});

it("finds the refusals said at a place, the place dropped", () => {
  const errors = [
    "line, specfem2d: par_file_entries: DT is written from the settings' time_step_s",
    "line, specfem2d: par_file_entries: time_stepping_scheme is given twice",
    "line, specfem2d, pml_element_count: Input should be greater than or equal to 1",
    "lens, shear_velocity_m_per_s: Input should be greater than 0",
  ];
  expect(refusedAt(errors, ["line", "specfem2d", "pml_element_count"])).toEqual([
    "Input should be greater than or equal to 1",
  ]);
  expect(refusedAt(errors, ["line", "specfem2d"])).toEqual([
    "par_file_entries: DT is written from the settings' time_step_s",
    "par_file_entries: time_stepping_scheme is given twice",
    "pml_element_count: Input should be greater than or equal to 1",
  ]);
  expect(refusedAt(errors, ["lens"])).toEqual(["shear_velocity_m_per_s: Input should be greater than 0"]);
  expect(refusedAt(errors, ["line", "source"])).toEqual([]);
});
