import { expect, it } from "vitest";
import { Refused } from "../api";
import { refusalsOf, refusedAt, said, within } from "./api";

const REFUSAL = new Refused(422, [
  {
    loc: ["body", "drawing", "regions", 1, "circle", "material", "elastic", "shear_velocity_m_per_s"],
    msg: "Input should be greater than 0",
  },
  {
    loc: ["body", "drawing", "regions", 1, "circle", "material", "elastic"],
    msg: "Value error, compressional_velocity_m_per_s must be above shear_velocity_m_per_s * sqrt(2), got 140 and 100",
  },
  {
    loc: ["body", "drawing", "regions", 0, "layer", "material", "soil", "coordination_number"],
    msg: "Input should be greater than or equal to 1",
  },
  { loc: ["body", "drawing"], msg: "Value error, Soils take their velocities from the water table: draw one" },
]);

it("keeps a refusal's reasons at their places: a region's by its index, past its kind and its material's", () => {
  expect(refusalsOf(REFUSAL)).toEqual([
    { place: ["drawing", "regions", 1, "shear_velocity_m_per_s"], reason: "Input should be greater than 0" },
    {
      place: ["drawing", "regions", 1, "material"],
      reason: "compressional_velocity_m_per_s must be above shear_velocity_m_per_s * sqrt(2), got 140 and 100",
    },
    { place: ["drawing", "regions", 0, "coordination_number"], reason: "Input should be greater than or equal to 1" },
    { place: ["drawing"], reason: "Soils take their velocities from the water table: draw one" },
  ]);
  expect(refusalsOf(new Refused(404, "No drawing named a"))).toEqual([{ place: [], reason: "No drawing named a" }]);
  expect(refusalsOf(new Error("Failed to fetch"))).toEqual([{ place: [], reason: "Failed to fetch" }]);
});

it("says a refusal's reasons after where they are: a region's at its name, the drawing's own bare", () => {
  expect(said(REFUSAL, ["ground", "lens"])).toEqual([
    "lens, shear_velocity_m_per_s: Input should be greater than 0",
    "lens, material: compressional_velocity_m_per_s must be above shear_velocity_m_per_s * sqrt(2), got 140 and 100",
    "ground, coordination_number: Input should be greater than or equal to 1",
    "Soils take their velocities from the water table: draw one",
  ]);
});

it("finds the reasons at a place by its path: a region's by its index, whatever the regions are named", () => {
  // Two regions of one name, the line's own name: each place its own reasons.
  const refusals = refusalsOf(
    new Refused(422, [
      { loc: ["body", "drawing", "regions", 0, "layer", "material", "elastic", "density_kg_per_m3"], msg: "Input should be greater than 0" },
      { loc: ["body", "drawing", "regions", 1, "body", "material", "elastic"], msg: "Value error, Vp must be above Vs * sqrt(2)" },
      { loc: ["body", "line", "specfem2d"], msg: "Value error, par_file_entries: DT is written from the settings' time_step_s" },
      { loc: ["body", "line", "specfem2d", "pml_element_count"], msg: "Input should be greater than or equal to 1" },
      { loc: ["body", "line", "receivers", "depths_m", 10], msg: "Input should be greater than or equal to 0" },
    ]),
  );
  expect(refusedAt(refusals, ["drawing", "regions", 0])).toEqual(["density_kg_per_m3: Input should be greater than 0"]);
  expect(refusedAt(refusals, ["drawing", "regions", 1])).toEqual(["material: Vp must be above Vs * sqrt(2)"]);
  expect(refusedAt(refusals, ["line", "specfem2d", "pml_element_count"])).toEqual([
    "Input should be greater than or equal to 1",
  ]);
  expect(refusedAt(refusals, ["line", "specfem2d"])).toEqual([
    "par_file_entries: DT is written from the settings' time_step_s",
    "pml_element_count: Input should be greater than or equal to 1",
  ]);
  expect(refusedAt(refusals, ["line", "source"])).toEqual([]);
  // A row's reasons by its index: the 10th's, not the 1st's.
  const depths = within(refusals, ["line", "receivers", "depths_m"]);
  expect(refusedAt(depths, [1])).toEqual([]);
  expect(refusedAt(depths, [10])).toEqual(["Input should be greater than or equal to 0"]);
});
