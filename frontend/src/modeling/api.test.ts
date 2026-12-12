import { expect, it } from "vitest";
import { Refused } from "../api";
import { refusalsOf, refusedAt, rowWorded, said, within } from "./api";

const REFUSAL = new Refused(422, [
  {
    loc: ["body", "drawing", "shapes", 1, "circle", "material", "elastic", "shear_velocity_m_per_s"],
    msg: "Input should be greater than 0",
  },
  {
    loc: ["body", "drawing", "shapes", 1, "circle", "material", "elastic"],
    msg: "Value error, compressional_velocity_m_per_s must be above shear_velocity_m_per_s * sqrt(2), got 140 and 100",
  },
  {
    loc: ["body", "drawing", "layers", 0, "material", "soil", "coordination_number"],
    msg: "Input should be greater than or equal to 1",
  },
  { loc: ["body", "drawing", "interfaces", 1, "points_m", 0, 1], msg: "Input should be a finite number" },
  { loc: ["body", "drawing"], msg: "Value error, Soils take their velocities from the water table: draw one" },
]);
// The drawing refused: its layers' and shapes' names.
const NAMED = { layers: [{ name: "ground" }], shapes: [{ name: "block" }, { name: "lens" }] };

it("keeps a refusal's reasons at their places: a layer's, a shape's, an interface's by its index, past the kinds", () => {
  expect(refusalsOf(REFUSAL)).toEqual([
    { place: ["drawing", "shapes", 1, "shear_velocity_m_per_s"], reason: "Input should be greater than 0" },
    {
      place: ["drawing", "shapes", 1, "material"],
      reason: "compressional_velocity_m_per_s must be above shear_velocity_m_per_s * sqrt(2), got 140 and 100",
    },
    { place: ["drawing", "layers", 0, "coordination_number"], reason: "Input should be greater than or equal to 1" },
    { place: ["drawing", "interfaces", 1, "points_m", 0, 1], reason: "Input should be a finite number" },
    { place: ["drawing"], reason: "Soils take their velocities from the water table: draw one" },
  ]);
  expect(refusalsOf(new Refused(404, "No drawing named a"))).toEqual([{ place: [], reason: "No drawing named a" }]);
  expect(refusalsOf(new Error("Failed to fetch"))).toEqual([{ place: [], reason: "Failed to fetch" }]);
});

it("says a refusal's reasons after where they are: a layer or a shape at its name, an interface by its number", () => {
  expect(said(REFUSAL, NAMED)).toEqual([
    "lens, shear_velocity_m_per_s: Input should be greater than 0",
    "lens, material: compressional_velocity_m_per_s must be above shear_velocity_m_per_s * sqrt(2), got 140 and 100",
    "ground, coordination_number: Input should be greater than or equal to 1",
    "interface 2, points_m, 0, 1: Input should be a finite number",
    "Soils take their velocities from the water table: draw one",
  ]);
});

it("finds the reasons at a place by its path: a layer's or a shape's by its index, whatever it is named", () => {
  const refusals = refusalsOf(
    new Refused(422, [
      { loc: ["body", "drawing", "layers", 0, "material", "elastic", "density_kg_per_m3"], msg: "Input should be greater than 0" },
      { loc: ["body", "drawing", "shapes", 0, "outline", "material", "elastic"], msg: "Value error, Vp must be above Vs * sqrt(2)" },
      { loc: ["body", "line", "specfem2d"], msg: "Value error, par_file_entries: DT is written from the settings' time_step_s" },
      { loc: ["body", "line", "specfem2d", "pml_element_count"], msg: "Input should be greater than or equal to 1" },
      { loc: ["body", "line", "receivers", "depths_m", 10], msg: "Input should be greater than or equal to 0" },
    ]),
  );
  expect(refusedAt(refusals, ["drawing", "layers", 0])).toEqual(["density_kg_per_m3: Input should be greater than 0"]);
  expect(refusedAt(refusals, ["drawing", "shapes", 0])).toEqual(["material: Vp must be above Vs * sqrt(2)"]);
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

it("words a part's refusal by its row's names for its values, its material's bare", () => {
  expect(rowWorded({ place: ["material", "density_kg_per_m3"], reason: "must be positive" })).toBe("ρ: must be positive");
  expect(rowWorded({ place: ["material", "shear_velocity_m_per_s"], reason: "must be positive" })).toBe("Vs: must be positive");
  expect(rowWorded({ place: ["material", "non_slipping_fraction"], reason: "must lie within 0 and 1" })).toBe(
    "Non-slipping fraction: must lie within 0 and 1",
  );
  expect(rowWorded({ place: ["material"], reason: "Vp must be above Vs·√2" })).toBe("Vp must be above Vs·√2");
  expect(rowWorded({ place: ["points_m", 2], reason: "lies outside the model" })).toBe("points_m, 2: lies outside the model");
});
