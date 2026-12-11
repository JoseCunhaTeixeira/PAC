import { describe, expect, it } from "vitest";
import {
  addCurvePoint,
  addPoint,
  addReceiver,
  addRegion,
  addShot,
  amend,
  begin,
  cpuWarnings,
  draggedDepthM,
  editCurve,
  lineCostWarning,
  moveBy,
  moveCurvePoint,
  movePoint,
  moveReceiver,
  moveShot,
  newCurve,
  newMaterial,
  newRegion,
  ON_THE_CPU,
  parText,
  parValue,
  placeRow,
  record,
  redo,
  removeCurvePoint,
  removePoint,
  removeReceiver,
  removeShot,
  reorder,
  reshape,
  setCurve,
  snapped,
  undo,
  withGeometry,
  withQualityFactor,
} from "./edit";
import { POSITION_MARGIN_M } from "../kit/numbers";
import { baseDepthM, described, drawnCurve, drawnDomain, hasSoil, soilName, standingDepthM } from "./model";
import type { Point } from "./model";
import type {
  SchemaBody as Body,
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaLayer as Layer,
  SchemaCheck as Check,
  SchemaMachine as Machine,
  SchemaShotDomain as ShotDomain,
  SchemaSpecfem2D as Specfem2D,
} from "../schema";

const values = {
  material: {
    kind: "elastic",
    shear_velocity_m_per_s: 200,
    compressional_velocity_m_per_s: 400,
    density_kg_per_m3: 1_800,
  },
} as const;
const top: Layer = {
  kind: "layer",
  name: "top",
  points_m: [
    [0, 2],
    [10, 2],
  ],
  smooth: false,
  ...values,
};
const ground: Layer = { kind: "layer", name: "ground", points_m: [[0, 20]], smooth: false, ...values };
const square: Body = {
  kind: "body",
  name: "lens",
  points_m: [
    [2, 1],
    [6, 1],
    [6, 3],
    [2, 3],
  ],
  smooth: true,
  ...values,
};

const drawing: DrawingAndLine = {
  drawing: {
    span_m: [-5, 25],
    depth_m: 20,
    cell_m: [0.5, 0.25],
    background: null,
    regions: [top, ground],
    surface: null,
    water_table: null,
  },
  line: {
    ground: { kind: "drawing", path: "drawing.json" },
    quality_factor: 30,
    receivers: { positions_m: null, count: 4, spacing_m: 2, depths_m: null },
    shots: { every: null, between: false, positions_m: null, times_s: null, depths_m: null },
    record: { duration_s: 1, sampling_frequency_hz: 1_000, quantity: "displacement" },
    source: { wavelet: { kind: "band", min_frequency_hz: 4, max_frequency_hz: 80 } },
    noise: {
      snr_db: 20,
      min_frequency_hz: null,
      max_frequency_hz: null,
      burst_count: 0,
      spike_count: 0,
      bad_traces: [],
      min_trigger_error_s: 0,
      max_trigger_error_s: 0,
      clean: false,
      draw: 0,
    },
    specfem2d: {
      geometry: "axisymmetric",
      absorbing_boundary: "c-pml",
      bulk_quality_factor: null,
      standard_linear_solid_count: 3,
      source_type: "vertical",
      points_per_wavelength: 5,
      meshing: "free",
      time_step_s: null,
      pml_element_count: 3,
      max_pml_stretching: 5,
      pml_damping: null,
      par_file_entries: [],
    },
    seed: 0,
  },
  shot: 0,
};

const regions = (edited: DrawingAndLine) => edited.drawing.regions;

describe("placing", () => {
  it("a point placed freely is kept to a hundredth of a cell, a snapped one on the cells' grid", () => {
    expect(snapped([3.14159, 7.77777], drawing.drawing, false)).toEqual([3.14, 7.7775]);
    expect(snapped([3.14159, 7.77777], drawing.drawing, true)).toEqual([3, 7.75]);
    expect(snapped([0.7, 0.3], { ...drawing.drawing, cell_m: [0.1, 0.1] }, true)).toEqual([0.7, 0.3]);
  });

  it("shapes drawn, moved and reshaped stay on a hundredth of a cell", () => {
    const circle = newRegion(
      "circle",
      [
        [0.1, 1],
        [0.4, 1.4],
      ],
      drawing.drawing,
    );
    expect(circle).toMatchObject({ center_m: [0.1, 1], radius_m: 0.5 });
    const placed = addRegion(drawing, circle).drawing;
    expect(regions(moveBy(placed, 0, [0.2, 0.1]))[0]).toMatchObject({ center_m: [0.3, 1.1] });
    expect(regions(reshape(placed, 0, [1.3, 1]))[0]).toMatchObject({ radius_m: 1.2 });
    const ellipse = newRegion(
      "ellipse",
      [
        [0.1, 0.2],
        [0.4, 0.9],
      ],
      drawing.drawing,
    );
    expect(ellipse).toMatchObject({ center_m: [0.25, 0.55], radii_m: [0.15, 0.35] });
  });
});

describe("points", () => {
  it("a point added to a layer lands in x order, in place of one at its x", () => {
    const added = addPoint(drawing, 0, [4, 3]);
    expect((regions(added)[0] as Layer).points_m).toEqual([
      [0, 2],
      [4, 3],
      [10, 2],
    ]);
    const replaced = addPoint(added, 0, [4, 5]);
    expect((regions(replaced)[0] as Layer).points_m).toEqual([
      [0, 2],
      [4, 5],
      [10, 2],
    ]);
    expect(regions(drawing)[0]).toBe(top); // the drawing given is not changed
  });

  it("a point added to an outline goes in the edge it lengthens least", () => {
    const outlined = addRegion(drawing, square).drawing;
    expect((regions(addPoint(outlined, 0, [4, 0.5]))[0] as Body).points_m).toEqual([
      [2, 1],
      [4, 0.5],
      [6, 1],
      [6, 3],
      [2, 3],
    ]);
  });

  it("a layer's point moved stays between its neighbours' x, and no higher than the section's top", () => {
    const three = addPoint(drawing, 0, [4, 3]);
    const moved = (regions(movePoint(three, 0, 1, [12, -1]))[0] as Layer).points_m;
    expect(moved[1][0]).toBeLessThan(10);
    expect(moved[1][0]).toBeGreaterThan(9.9);
    expect(moved[1][1]).toBe(0);
  });

  it("an outline's point moved onto a neighbour, to a float's rounding, stays; a margin and more off it, moves", () => {
    const outlined = addRegion(drawing, square).drawing;
    // Onto [2, 1], its x a float's rounding past 2 (as 0.1 + 0.2 is past 0.3).
    expect(movePoint(outlined, 0, 1, [2 * ((0.1 + 0.2) / 0.3), 1])).toBe(outlined);
    const offM = 2 + 2 * POSITION_MARGIN_M;
    expect((regions(movePoint(outlined, 0, 1, [offM, 1]))[0] as Body).points_m[1]).toEqual([offM, 1]);
  });

  it("a layer keeps one point, an outline three", () => {
    const one = removePoint(drawing, 1, 0);
    expect(regions(one)[1]).toBe(ground);
    const outlined = addRegion(drawing, square).drawing;
    const three = removePoint(outlined, 0, 0);
    expect((regions(three)[0] as Body).points_m).toHaveLength(3);
    expect(regions(removePoint(three, 0, 0))[0]).toBe(regions(three)[0]);
  });
});

describe("regions", () => {
  it("a new layer goes in order of depth, a new body on top", () => {
    const layer = newRegion("layer", [[5, 8]], drawing.drawing);
    const placed = addRegion(drawing, layer);
    expect(placed.index).toBe(1);
    expect(regions(placed.drawing).map((region) => region.name)).toEqual(["top", "layer", "ground"]);
    const circle = newRegion(
      "circle",
      [
        [5, 5],
        [6, 5],
      ],
      drawing.drawing,
    );
    expect(addRegion(placed.drawing, circle).index).toBe(0);
    expect(circle).toMatchObject({ kind: "circle", center_m: [5, 5], radius_m: 1 });
  });

  it("a new layer as deep as another, to a float's rounding, goes under it; a margin and more shallower, over it", () => {
    const layer = newRegion("layer", [[5, 2]], drawing.drawing);
    const at = (depthM: number) => {
      const given: Layer = { ...top, points_m: [[0, depthM], [10, depthM]] };
      return addRegion({ ...drawing, drawing: { ...drawing.drawing, regions: [given, ground] } }, layer).index;
    };
    expect(at(2)).toBe(1);
    // The other's base a float's rounding past 2 (as 0.1 + 0.2 is past 0.3).
    expect(at(2 * ((0.1 + 0.2) / 0.3))).toBe(1);
    expect(at(2 + 2 * POSITION_MARGIN_M)).toBe(0);
  });

  it("a new region is elastic, a layer's values or an anomaly's; a soil begins as sand", () => {
    const layer = newRegion("layer", [[5, 8]], drawing.drawing);
    const body = newRegion("body", square.points_m, drawing.drawing);
    expect(layer.material).toEqual({
      kind: "elastic",
      shear_velocity_m_per_s: 300,
      compressional_velocity_m_per_s: 600,
      density_kg_per_m3: 1_900,
    });
    expect(body.material).toEqual({
      kind: "elastic",
      shear_velocity_m_per_s: 120,
      compressional_velocity_m_per_s: 300,
      density_kg_per_m3: 1_700,
    });
    expect(newMaterial("soil", "layer")).toEqual({
      kind: "soil",
      soil: "sand",
      coordination_number: 9,
      non_slipping_fraction: 0.3,
    });
    expect(newMaterial("elastic", "circle")).toEqual(body.material);
  });

  it("a region moved moves all its points", () => {
    const outlined = addRegion(drawing, square).drawing;
    expect((regions(moveBy(outlined, 0, [1, 0.5]))[0] as Body).points_m[0]).toEqual([3, 1.5]);
    const circle = addRegion(
      drawing,
      newRegion(
        "circle",
        [
          [5, 5],
          [6, 5],
        ],
        drawing.drawing,
      ),
    ).drawing;
    expect(regions(moveBy(circle, 0, [-1, 1]))[0]).toMatchObject({ center_m: [4, 6] });
  });

  it("regions are reordered", () => {
    expect(regions(reorder(drawing, 1, 0)).map((region) => region.name)).toEqual(["ground", "top"]);
  });
});

describe("the surface and the water table", () => {
  const water = (edited: DrawingAndLine) => edited.drawing.water_table?.points_m;

  it("a curve drawn keeps its points in order of x, one to an x, none above the section's top", () => {
    const curve = newCurve(
      [
        [8.123, 4],
        [2, -1],
        [2, 3],
        [5, 1],
      ],
      drawing.drawing,
      true,
    );
    expect(curve).toEqual({
      points_m: [
        [2, 3],
        [5, 1],
        [8.125, 4],
      ],
      smooth: true,
    });
    expect(newCurve([[3, 2]], drawing.drawing)).toEqual({ points_m: [[3, 2]], smooth: false });
  });

  it("a curve drawn takes the place of the one before, and removed leaves none", () => {
    const surface = newCurve(
      [
        [0, 1],
        [10, 2],
      ],
      drawing.drawing,
    );
    const drawn = setCurve(drawing, "surface", surface);
    expect(drawn.drawing.surface).toBe(surface);
    expect(drawn.drawing.water_table).toBeNull();
    const redrawn = setCurve(drawn, "surface", newCurve([[3, 5]], drawing.drawing, true));
    expect(redrawn.drawing.surface).toEqual({ points_m: [[3, 5]], smooth: true });
    expect(setCurve(redrawn, "surface", null).drawing.surface).toBeNull();
    expect(drawing.drawing.surface).toBeNull(); // the drawing given is not changed
  });

  it("a curve's point added lands in order of x, moved stays between its neighbours, and a curve keeps one", () => {
    const base = setCurve(
      drawing,
      "water_table",
      newCurve(
        [
          [0, 4],
          [10, 6],
        ],
        drawing.drawing,
      ),
    );
    const added = addCurvePoint(base, "water_table", [4, 5]);
    expect(water(added)).toEqual([
      [0, 4],
      [4, 5],
      [10, 6],
    ]);
    expect(water(addCurvePoint(added, "water_table", [4, 7]))?.[1]).toEqual([4, 7]); // in place of one at its x
    const moved = water(moveCurvePoint(added, "water_table", 1, [12, -3]))![1];
    expect(moved[0]).toBeLessThan(10);
    expect(moved[0]).toBeGreaterThan(9.99);
    expect(moved[1]).toBe(0);
    const one = removeCurvePoint(removeCurvePoint(added, "water_table", 0), "water_table", 0);
    expect(water(one)).toEqual([[10, 6]]);
    expect(removeCurvePoint(one, "water_table", 0)).toBe(one);
    expect(addCurvePoint(drawing, "water_table", [1, 1])).toBe(drawing); // none drawn: nothing to add to
    expect(drawing.drawing.water_table).toBeNull();
  });

  it("a curve's smoothness is edited, its points kept", () => {
    const base = setCurve(drawing, "surface", newCurve([[3, 5]], drawing.drawing));
    expect(editCurve(base, "surface", { smooth: true }).drawing.surface).toEqual({ points_m: [[3, 5]], smooth: true });
    expect(editCurve(drawing, "surface", { smooth: true })).toBe(drawing);
  });

  it("is drawn as the server sampled it, as the drawing has it until it answers, and not at all where none is", () => {
    const curve = newCurve([[0, 2]], drawing.drawing);
    const sampledM: Point[] = [
      [-5, 2],
      [25, 2],
    ];
    expect(drawnCurve(curve, sampledM)).toBe(sampledM);
    expect(drawnCurve(curve, null)).toBe(curve.points_m);
    expect(drawnCurve(null, sampledM)).toBeNull();
  });

  it("holds the receivers and the shots at its depth, along the curve as sampled, flat past its ends", () => {
    const sampledM: Point[] = [
      [-5, 4],
      [5, 4],
      [15, 8],
      [25, 8],
    ];
    expect([-9, 0, 10, 20, 30].map((xM) => baseDepthM(sampledM, xM))).toEqual([4, 4, 6, 8, 8]);
  });

  it("stands a receiver or a shot its depth below it: the surface's elevation minus its depth", () => {
    const sampledM: Point[] = [
      [-5, 4],
      [5, 4],
      [15, 8],
    ];
    // m below the section's top; its elevation is minus that.
    expect(standingDepthM(sampledM, 10, 0)).toBe(6);
    expect(standingDepthM(sampledM, 10, 1.5)).toBe(7.5);
    expect(standingDepthM(sampledM, 30, 2)).toBe(10); // flat past its end
    expect(standingDepthM(null, 10, 1.5)).toBe(1.5); // none drawn: the section's top
  });

  it("is read by the soils only: the water table is offered where a region is a soil", () => {
    expect(hasSoil(drawing.drawing)).toBe(false);
    const soil: Layer = { ...ground, material: newMaterial("soil", "layer") };
    expect(hasSoil({ ...drawing.drawing, regions: [top, soil] })).toBe(true);
    expect(hasSoil({ ...drawing.drawing, regions: [] })).toBe(false);
  });
});

describe("receivers and shots", () => {
  it("receivers placed in a row from 0 at a spacing are the line's own row, on the surface", () => {
    const row = placeRow(drawing, 0, 1.5, 6);
    expect(row.line.receivers).toEqual({ positions_m: null, count: 6, spacing_m: 1.5, depths_m: null });
    const shifted = placeRow(moveReceiver(drawing, 1, 2, 3), 3, 1.5, 3);
    expect(shifted.line.receivers).toEqual({ positions_m: [3, 4.5, 6], count: 3, spacing_m: 1.5, depths_m: null });
  });

  it("a receiver added or moved keeps the order, its spacing the median gap", () => {
    const added = addReceiver(drawing, 5);
    expect(added.line.receivers).toEqual({ positions_m: [0, 2, 4, 5, 6], count: 5, spacing_m: 1.5, depths_m: null });
    const moved = moveReceiver(added, 3, 9, 0);
    expect(moved.line.receivers.positions_m?.[3]).toBeLessThan(6);
    expect(moved.line.receivers.positions_m?.[3]).toBeGreaterThan(5.99);
    expect(removeReceiver(removeReceiver(placeRow(drawing, 0, 1, 2), 0), 0).line.receivers.count).toBe(2);
  });

  it("a receiver moved down takes its depth, the row kept where it stays; the others keep theirs", () => {
    const buried = moveReceiver(drawing, 1, 2, 1.5);
    expect(buried.line.receivers).toEqual({ positions_m: null, count: 4, spacing_m: 2, depths_m: [0, 1.5, 0, 0] });
    const moved = moveReceiver(buried, 2, 5, 3);
    expect(moved.line.receivers).toEqual({
      positions_m: [0, 2, 5, 6],
      count: 4,
      spacing_m: 2,
      depths_m: [0, 1.5, 3, 0],
    });
    expect(addReceiver(moved, 1).line.receivers.depths_m).toEqual([0, 0, 1.5, 3, 0]);
    expect(removeReceiver(moved, 1).line.receivers.depths_m).toEqual([0, 3, 0]);
    // All on the surface again: none given.
    expect(moveReceiver(moveReceiver(moved, 1, 2, 0), 2, 5, 0).line.receivers.depths_m).toBeNull();
  });

  it("a shot placed joins those the line has, in order, on the surface", () => {
    const placed = addShot(drawing, 3, [-2, 8], [0, 0]);
    expect(placed.line.shots).toEqual({
      every: null,
      between: false,
      positions_m: [-2, 3, 8],
      times_s: null,
      depths_m: null,
    });
    expect(addShot(placed, 5, [-2, 3, 8], [0, 1, 0]).line.shots.depths_m).toEqual([0, 1, 0, 0]);
    expect(removeShot(placed, 0, [-2, 3, 8], [2, 1, 0]).line.shots.depths_m).toEqual([1, 0]);
  });

  it("a rule's shot moved down turns the rule's shots into their places, each at its depth", () => {
    const rule: DrawingAndLine = { ...drawing, line: { ...drawing.line, shots: { ...drawing.line.shots, every: 2 } } };
    // As the server places them: an end shot each side and one at each second receiver.
    const buried = moveShot(rule, 1, 2, 2.5, [-3, 2, 9], [0, 0, 0]);
    expect(buried.line.shots).toEqual({
      every: null,
      between: false,
      positions_m: [-3, 2, 9],
      times_s: null,
      depths_m: [0, 2.5, 0],
    });
    // Not moved: the rule kept.
    expect(moveShot(rule, 1, 2, 0, [-3, 2, 9], [0, 0, 0])).toBe(rule);
    // Moved along, kept between its neighbours; all on the surface again, none given.
    const along = moveShot(buried, 1, 12, 0, [-3, 2, 9], [0, 2.5, 0]);
    expect(along.line.shots.positions_m).toEqual([-3, 9, 9]);
    expect(along.line.shots.depths_m).toBeNull();
  });

  it("a drag's depth: none above the surface nor within reach of it, else to a hundredth of a cell", () => {
    const { drawing: drawn } = drawing; // cells 0.25 m down
    expect(draggedDepthM(0, -2, 0.1, drawn, false)).toBe(0);
    expect(draggedDepthM(0, 0.08, 0.1, drawn, false)).toBe(0);
    expect(draggedDepthM(0, 1.23456, 0.1, drawn, false)).toBe(1.235);
    expect(draggedDepthM(2, -0.5, 0.1, drawn, false)).toBe(1.5);
    expect(draggedDepthM(2, -1.95, 0.1, drawn, false)).toBe(0); // brought up onto it
    expect(draggedDepthM(0, 1.3, 0.1, drawn, true)).toBe(1.25); // snapped: on the cells
  });
});

describe("the chosen shot's domain", () => {
  // Its outline 50 m across and 40 m down, its absorbing layers 5 m thick, its half-space from
  // 10 to 12 m down; under a surface 2 m down at x -5, 4 m at 25 (flat past its ends).
  const domain: ShotDomain = {
    left_m: -20,
    right_m: 30,
    bottom_m: -40,
    absorbing_left_m: -15,
    absorbing_right_m: 25,
    absorbing_bottom_m: -35,
    half_space_top_m: [
      [-20, -10],
      [5, -12],
      [30, -10],
    ],
  };
  const surfaceM: Point[] = [
    [-5, 2],
    [25, 4],
  ];
  const stacey: ShotDomain = { ...domain, absorbing_left_m: -20, absorbing_right_m: 30, absorbing_bottom_m: -40 };

  it("is outlined from its left to its right, the surface its top, down to its bottom", () => {
    expect(drawnDomain(domain, surfaceM).outlineM).toEqual([
      [-20, 2],
      [-5, 2],
      [25, 4],
      [30, 4],
      [30, 40],
      [-20, 40],
    ]);
    expect(drawnDomain(domain, null).outlineM).toEqual([
      [-20, 0],
      [30, 0],
      [30, 40],
      [-20, 40],
    ]);
  });

  it("under C-PML, its absorbing bands between the outline and their inner edges, up to the surface", () => {
    const drawn = drawnDomain(domain, surfaceM);
    expect(drawn.bandsM).toEqual([
      [-15, 2],
      [-20, 2],
      [-20, 40],
      [30, 40],
      [30, 4],
      [25, 4],
      [25, 35],
      [-15, 35],
    ]);
    expect(drawn.edgesM).toBeNull();
  });

  it("under Stacey's condition no band: the outline's sides and bottom absorb", () => {
    const drawn = drawnDomain(stacey, surfaceM);
    expect(drawn.bandsM).toBeNull();
    expect(drawn.edgesM).toEqual([
      [-20, 2],
      [-20, 40],
      [30, 40],
      [30, 4],
    ]);
  });

  it("shades its half-space below its top, its elevations as depths", () => {
    expect(drawnDomain(domain, surfaceM).halfSpaceM).toEqual([
      [-20, 10],
      [5, 12],
      [30, 10],
      [30, 40],
      [-20, 40],
    ]);
  });
});

describe("history", () => {
  it("undo and redo", () => {
    const first = begin(drawing);
    const added = record(first, addPoint(drawing, 0, [4, 3]));
    const dragged = amend(
      record(added, movePoint(added.present, 0, 1, [4, 4])),
      movePoint(added.present, 0, 1, [4, 5]),
    );
    expect(dragged.past).toHaveLength(2); // the drag is one step
    const undone = undo(dragged);
    expect(undone.present).toBe(added.present);
    expect(undo(undone).present).toBe(drawing);
    expect(redo(undo(undone)).present).toBe(added.present);
    expect(record(undo(undone), addPoint(drawing, 0, [5, 3])).future).toEqual([]); // an edit drops what was undone
    expect(record(undone, undone.present)).toBe(undone); // the same drawing is no step
    expect(undo(first)).toBe(first);
  });
});

describe("the source and SPECFEM2D's settings", () => {
  it("gives an axisymmetric run a vertical force, C-PML and a free-form mesh, and leaves plane strain's as they are", () => {
    const settings: Specfem2D = {
      ...drawing.line.specfem2d,
      geometry: "plane_strain",
      source_type: "explosion",
      absorbing_boundary: "stacey",
      meshing: "rows",
    };
    expect(withGeometry(settings, "axisymmetric")).toMatchObject({
      geometry: "axisymmetric",
      source_type: "vertical",
      absorbing_boundary: "c-pml",
      meshing: "free",
    });
    expect(withGeometry(settings, "plane_strain")).toEqual(settings);
  });

  it("gives the line the ground's quality factor, and an elastic line no bulk one", () => {
    const attenuated: DrawingAndLine = {
      ...drawing,
      line: { ...drawing.line, specfem2d: { ...drawing.line.specfem2d, bulk_quality_factor: 50 } },
    };
    expect(withQualityFactor(attenuated, 12).line).toMatchObject({
      quality_factor: 12,
      specfem2d: { bulk_quality_factor: 50 },
    });
    expect(withQualityFactor(attenuated, null).line).toMatchObject({
      quality_factor: null,
      specfem2d: { bulk_quality_factor: null },
    });
    expect(withQualityFactor(attenuated, null).line.receivers).toEqual(drawing.line.receivers);
  });

  it("warns, where this machine's SPECFEM2D is a CUDA build, at each choice that sends the runs to the CPU", () => {
    const machine = (cuda: boolean | null): Machine => ({
      core_count: 8,
      specfem2d:
        cuda === null
          ? null
          : { source: "installed", folder: "/bin", version: "v8.1.0", commit: "dc4b653", cuda, build_name: "v8.1.0" },
      specfem2d_check: "",
    });
    const settings = (geometry: Specfem2D["geometry"], absorbing_boundary: Specfem2D["absorbing_boundary"]) => ({
      ...drawing.line.specfem2d,
      geometry,
      absorbing_boundary,
    });
    // C-PML in plane strain: the boundaries' choice only.
    expect(cpuWarnings(settings("plane_strain", "c-pml"), machine(true))).toEqual({ absorbing_boundary: ON_THE_CPU });
    // Axisymmetric (its boundaries C-PML): both choices.
    expect(cpuWarnings(settings("axisymmetric", "c-pml"), machine(true))).toEqual({
      geometry: ON_THE_CPU,
      absorbing_boundary: ON_THE_CPU,
    });
    // Stacey's condition in plane strain: the GPU's, nothing to warn of.
    expect(cpuWarnings(settings("plane_strain", "stacey"), machine(true))).toEqual({});
    // Without CUDA (a CPU build, none found, the machine not yet known): the CPU is all there is.
    expect(cpuWarnings(settings("axisymmetric", "c-pml"), machine(false))).toEqual({});
    expect(cpuWarnings(settings("axisymmetric", "c-pml"), machine(null))).toEqual({});
    expect(cpuWarnings(settings("axisymmetric", "c-pml"), null)).toEqual({});
    expect(ON_THE_CPU).toBe(
      "These runs go on the CPU: SPECFEM2D's GPU runs only plane-strain runs with Stacey's boundaries.",
    );
  });

  it("warns of a line long to run where its cost's check fails, whichever its meshing", () => {
    const found = "about 5.8 h on one core, 1 run as long as this shot's, free-form; in rows about 1.9 h";
    const grid: Check = { name: "grid", found: "every cell holds a region or the background", holds: true };
    const cost = (holds: boolean): Check => ({ name: "line cost", found, holds });
    expect(lineCostWarning([grid, cost(false)])).toBe(`Long to run\n${found}`);
    expect(lineCostWarning([grid, cost(true)])).toBeUndefined();
    // The grid refused (no mesh checked), or the drawing not checked since its last edit.
    expect(lineCostWarning([{ ...grid, holds: false }])).toBeUndefined();
    expect(lineCostWarning(null)).toBeUndefined();
  });

  it("reads a Par_file value as true or false, a number, or the words given", () => {
    expect(parValue("true")).toBe(true);
    expect(parValue(" false ")).toBe(false);
    expect(parValue("2")).toBe(2);
    expect(parValue("0.5")).toBe(0.5);
    expect(parValue("1d-3")).toBe("1d-3");
    expect(parValue(" yes ")).toBe("yes");
    expect([true, 2, 0.5, "1d-3"].map(parText)).toEqual(["true", "2", "0.5", "1d-3"]);
  });
});

describe("a material's label", () => {
  // Sand's grains and pores, as sigpipe's SOILS give them.
  const SOIL_PROPERTIES = {
    sand_fraction: 0.92,
    clay_fraction: 0.03,
    porosity: 0.43,
    van_genuchten_alpha_per_m: 14.5,
    van_genuchten_n: 2.68,
    residual_water_content: 0.045,
  };
  const SAND = { type: "sand", name: "sand", properties: SOIL_PROPERTIES } as const;

  it("reads its velocity, or its soil by sigpipe's name, and its contacts", () => {
    expect(
      described(
        {
          kind: "elastic",
          shear_velocity_m_per_s: 300,
          compressional_velocity_m_per_s: 600,
          density_kg_per_m3: 1_900,
        },
        null,
      ),
    ).toBe("Vs 300 m/s");
    const sand = { kind: "soil", soil: "sand", coordination_number: 8, non_slipping_fraction: 0.2 } as const;
    expect(described(sand, soilName(sand, [SAND]))).toBe("sand, N 8");
  });

  it("names a soil of its own properties so", () => {
    expect(soilName({ kind: "soil", soil: SOIL_PROPERTIES, coordination_number: 8, non_slipping_fraction: 0.2 }, [SAND])).toBe(
      "own soil",
    );
  });
});
