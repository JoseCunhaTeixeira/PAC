import { expect, it } from "vitest";
import { Refused } from "../api";
import { drawingRefusalsOf, refusedAt, rowWorded, said, shownIn, standingRefusals, within } from "./api";

const REFUSAL = new Refused(422, [
  {
    loc: ["body", "drawing", "shapes", 1, "circle", "material", "elastic", "shear_velocity_m_per_s"],
    msg: "Input should be greater than 0",
  },
  {
    loc: ["body", "drawing", "shapes", 1, "circle", "material", "elastic"],
    msg: "Value error, Vp/Vs must be above √2. Got Vp 140 and Vs 100 m/s.",
  },
  {
    loc: ["body", "drawing", "layers", 0, "material", "soil", "coordination_number"],
    msg: "Input should be greater than or equal to 1",
  },
  { loc: ["body", "drawing", "interfaces", 1, "points_m", 0, 1], msg: "Input should be a finite number" },
  { loc: ["body", "drawing"], msg: "Value error, Soils take their velocities from the water table. Draw one" },
]);
// The drawing refused: its layers' and shapes' names.
const NAMED = { layers: [{ name: "ground" }], shapes: [{ name: "block" }, { name: "lens" }] };

it("keeps a refusal's reasons at their places: a layer's, a shape's, an interface's by its index, past the kinds", () => {
  expect(drawingRefusalsOf(REFUSAL)).toEqual([
    { place: ["drawing", "shapes", 1, "shear_velocity_m_per_s"], reason: "Input should be greater than 0" },
    {
      place: ["drawing", "shapes", 1, "material"],
      reason: "Vp/Vs must be above √2. Got Vp 140 and Vs 100 m/s.",
    },
    { place: ["drawing", "layers", 0, "coordination_number"], reason: "Input should be greater than or equal to 1" },
    { place: ["drawing", "interfaces", 1, "points_m", 0, 1], reason: "Input should be a finite number" },
    { place: ["drawing"], reason: "Soils take their velocities from the water table. Draw one" },
  ]);
  expect(drawingRefusalsOf(new Refused(404, "No drawing named a"))).toEqual([{ place: [], reason: "No drawing named a" }]);
  expect(drawingRefusalsOf(new Error("Failed to fetch"))).toEqual([{ place: [], reason: "Failed to fetch" }]);
});

it("says a refusal's reasons after where they are: a layer or a shape at its name, an interface by its number", () => {
  expect(said(REFUSAL, NAMED)).toEqual([
    "lens, shear_velocity_m_per_s: Input should be greater than 0",
    "lens, material: Vp/Vs must be above √2. Got Vp 140 and Vs 100 m/s.",
    "ground, coordination_number: Input should be greater than or equal to 1",
    "interface 2, points_m, 0, 1: Input should be a finite number",
    "Soils take their velocities from the water table. Draw one",
  ]);
});

it("finds the reasons at a place by its path: a layer's or a shape's by its index, whatever it is named", () => {
  const refusals = drawingRefusalsOf(
    new Refused(422, [
      { loc: ["body", "drawing", "layers", 0, "material", "elastic", "density_kg_per_m3"], msg: "Input should be greater than 0" },
      { loc: ["body", "drawing", "shapes", 0, "outline", "material", "elastic"], msg: "Value error, Vp/Vs must be above √2" },
      { loc: ["body", "profile", "specfem2d"], msg: "Value error, par_file_entries: DT is set from the time step. Remove it." },
      { loc: ["body", "profile", "specfem2d", "pml_element_count"], msg: "Input should be greater than or equal to 1" },
      { loc: ["body", "profile", "receivers", "depths_m", 10], msg: "Input should be greater than or equal to 0" },
    ]),
  );
  expect(refusedAt(refusals, ["drawing", "layers", 0])).toEqual(["density_kg_per_m3: Input should be greater than 0"]);
  expect(refusedAt(refusals, ["drawing", "shapes", 0])).toEqual(["material: Vp/Vs must be above √2"]);
  expect(refusedAt(refusals, ["profile", "specfem2d", "pml_element_count"])).toEqual([
    "Input should be greater than or equal to 1",
  ]);
  expect(refusedAt(refusals, ["profile", "specfem2d"])).toEqual([
    "par_file_entries: DT is set from the time step. Remove it.",
    "pml_element_count: Input should be greater than or equal to 1",
  ]);
  expect(refusedAt(refusals, ["profile", "source"])).toEqual([]);
  // A row's reasons by its index: the 10th's, not the 1st's.
  const depths = within(refusals, ["profile", "receivers", "depths_m"]);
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

it("says each standing refusal once, at a place: the ground's at the drawing, the shot's domain's own at SPECFEM2D's settings, cells with no ground at the drawing", () => {
  const steep = { place: [], reason: "The water table is too steep at x = 1.5 m." };
  const vp = { place: ["drawing", "layers", 0, "material"], reason: "Vp/Vs must be above √2." };
  const own = { place: [], reason: "The source's depth must be 0 or more (m below the surface), got -1.0" };
  expect(
    standingRefusals({ preview: [steep, vp], domain: [steep, own], empty: "3 cells hold no ground.", twoReceivers: true }),
  ).toEqual([
    { place: ["drawing"], reason: steep.reason },
    vp,
    { place: ["profile", "specfem2d"], reason: own.reason },
    { place: ["drawing"], reason: "3 cells hold no ground." },
  ]);
});

it("leaves the receivers' refusals to the run bar while the profile waits for its two receivers", () => {
  const few = { place: ["profile", "receivers"], reason: "positions_m needs at least two receivers. Got [40.0]." };
  const quality = { place: ["profile", "quality_factor"], reason: "Input should be greater than 0" };
  expect(standingRefusals({ preview: [few, quality], domain: [], empty: null, twoReceivers: false })).toEqual([quality]);
  expect(standingRefusals({ preview: [few, quality], domain: [], empty: null, twoReceivers: true })).toEqual([few, quality]);
});

it("says a refusal where its field stands: the model's above the tabs, else in the ground's, the profile's or SPECFEM2D's tab", () => {
  expect(shownIn(["drawing", "span_m"])).toBe("model");
  expect(shownIn(["drawing", "depth_m"])).toBe("model");
  expect(shownIn(["drawing"])).toBe("ground");
  expect(shownIn(["drawing", "layers", 0, "material"])).toBe("ground");
  expect(shownIn(["profile", "quality_factor"])).toBe("ground");
  expect(shownIn(["profile"])).toBe("profile");
  expect(shownIn(["profile", "shots", "every"])).toBe("profile");
  expect(shownIn(["profile", "specfem2d"])).toBe("specfem2d");
  expect(shownIn(["profile", "specfem2d", "time_step_s"])).toBe("specfem2d");
});
