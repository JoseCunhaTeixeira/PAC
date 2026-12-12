import { describe, expect, it } from "vitest";
import {
  addCurvePoint,
  addInterface,
  addOutlinePoint,
  addReceiver,
  addShape,
  addShot,
  amend,
  begin,
  cpuWarnings,
  draggedDepthM,
  editCurve,
  editLayer,
  editShape,
  editShotRule,
  lineCostWarning,
  moveCurveBy,
  moveCurvePoint,
  moveOutlinePoint,
  moveReceiver,
  moveShape,
  moveShapeBy,
  moveShot,
  newCurve,
  newMaterial,
  newShape,
  ON_THE_CPU,
  parText,
  parValue,
  placeRow,
  record,
  redo,
  removeCurvePoint,
  removeInterface,
  removeOutlinePoint,
  removeReceiver,
  removeShape,
  removeShot,
  reshape,
  setCurve,
  shotsByHand,
  shotsByRule,
  snapped,
  splitLayer,
  undo,
  uniqueName,
  withGeometry,
  withQualityFactor,
} from "./edit";
import { POSITION_MARGIN_M } from "../kit/numbers";
import {
  curveDepthM,
  described,
  drawnCurve,
  drawnDomain,
  drawnWaterTable,
  hasSoil,
  kindsAllowed,
  layerAt,
  layerTopsM,
  receiverDepthsM,
  receiverPositionsM,
  shapeAt,
  soilName,
  standingDepthM,
} from "./model";
import type { Point } from "./model";
import type {
  SchemaCheck as Check,
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaMachine as Machine,
  SchemaMaterial as Material,
  SchemaOutline as Outline,
  SchemaSectionCurve as SectionCurve,
  SchemaShotDomain as ShotDomain,
  SchemaSpecfem2D as Specfem2D,
} from "../schema";

const elastic = (shearVelocityMPerS: number): Material => ({
  kind: "elastic",
  shear_velocity_m_per_s: shearVelocityMPerS,
  compressional_velocity_m_per_s: 2 * shearVelocityMPerS,
  density_kg_per_m3: 1_800,
});
// An interface flat across the section, `depthM` down.
const flat = (depthM: number): SectionCurve => ({
  points_m: [
    [-5, depthM],
    [25, depthM],
  ],
  smooth: false,
});
const square: Outline = {
  kind: "outline",
  name: "lens",
  points_m: [
    [2, 1],
    [6, 1],
    [6, 3],
    [2, 3],
  ],
  smooth: true,
  material: elastic(120),
};

// A topsoil 2 m thick over a clay down to 8 m, the half-space under them; no shape.
const drawing: DrawingAndLine = {
  drawing: {
    span_m: [-5, 25],
    depth_m: 20,
    cell_m: [0.5, 0.25],
    background: null,
    surface: null,
    interfaces: [flat(2), flat(8)],
    layers: [
      { name: "topsoil", material: elastic(200) },
      { name: "clay", material: elastic(350) },
      { name: "half-space", material: elastic(500) },
    ],
    shapes: [],
    water_table: null,
  },
  line: {
    ground: { kind: "drawing", path: "drawing.json" },
    quality_factor: 30,
    receivers: { positions_m: null, count: 4, spacing_m: 2, depths_m: null },
    shots: { every: null, between: false, end_spacing_count: null, positions_m: null, times_s: null, depths_m: null },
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

const layerNames = (edited: DrawingAndLine) => edited.drawing.layers.map((layer) => layer.name);
const withInterfaces = (interfaces: SectionCurve[]): DrawingAndLine => ({
  ...drawing,
  drawing: { ...drawing.drawing, interfaces },
});
const outlined = addShape(drawing, square).drawing;
const FIRST_INTERFACE = { kind: "interface", index: 0 } as const;

describe("placing", () => {
  it("a point placed freely is kept to a hundredth of a cell, a snapped one on the grid's lines", () => {
    expect(snapped([3.14159, 7.77777], drawing.drawing, null)).toEqual([3.14, 7.7775]);
    expect(snapped([3.14159, 7.77777], drawing.drawing, [2, 5])).toEqual([4, 10]);
    expect(snapped([0.7, 0.3], drawing.drawing, [0.1, 0.1])).toEqual([0.7, 0.3]);
  });

  it("shapes drawn, moved and reshaped stay on a hundredth of a cell", () => {
    const circle = newShape(
      "circle",
      [
        [0.1, 1],
        [0.4, 1.4],
      ],
      drawing.drawing,
    );
    expect(circle).toMatchObject({ center_m: [0.1, 1], radius_m: 0.5 });
    const placed = addShape(drawing, circle).drawing;
    expect(moveShapeBy(placed, 0, [0.2, 0.1]).drawing.shapes[0]).toMatchObject({ center_m: [0.3, 1.1] });
    expect(reshape(placed, 0, [1.3, 1]).drawing.shapes[0]).toMatchObject({ radius_m: 1.2 });
    const ellipse = newShape(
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

describe("interfaces make the layers", () => {
  it("addInterface splits the layer it crosses: among the others where its middle lies, both halves its values, the lower named uniquely", () => {
    // Its middle at x 10, 5 m down: in the clay.
    const sloping = newCurve(
      [
        [0, 1],
        [20, 9],
      ],
      drawing.drawing,
    );
    const added = addInterface(drawing, sloping);
    expect(added.index).toBe(1);
    expect(added.drawing.drawing.interfaces).toEqual([flat(2), sloping, flat(8)]);
    expect(layerNames(added.drawing)).toEqual(["topsoil", "clay", "clay 2", "half-space"]);
    expect(added.drawing.drawing.layers[2].material).toBe(drawing.drawing.layers[1].material);
    // Under the deepest: the half-space split, kept last, the new layer over it.
    const deep = addInterface(drawing, newCurve([[0, 12]], drawing.drawing));
    expect(deep.index).toBe(2);
    expect(layerNames(deep.drawing)).toEqual(["topsoil", "clay", "layer", "half-space"]);
    expect(deep.drawing.drawing.layers[2].material).toBe(drawing.drawing.layers[2].material);
    expect(drawing.drawing.interfaces).toHaveLength(2); // the drawing given is not changed
  });

  it("a new interface as deep as another, to a float's rounding, goes under it; a margin and more shallower, over it", () => {
    const at = (depthM: number) =>
      addInterface(
        { ...drawing, drawing: { ...drawing.drawing, interfaces: [flat(depthM)], layers: drawing.drawing.layers.slice(1) } },
        flat(2),
      ).index;
    expect(at(2)).toBe(1);
    // The other a float's rounding past 2 (as 0.1 + 0.2 is past 0.3).
    expect(at(2 * ((0.1 + 0.2) / 0.3))).toBe(1);
    expect(at(2 + 2 * POSITION_MARGIN_M)).toBe(0);
  });

  it("removeInterface keeps the upper layer: the one under it merged into it, whose values stay", () => {
    const removed = removeInterface(drawing, 0);
    expect(removed.drawing.interfaces).toEqual([flat(8)]);
    expect(removed.drawing.layers).toEqual([drawing.drawing.layers[0], drawing.drawing.layers[2]]);
    // The deepest: the layer over it the half-space now.
    expect(layerNames(removeInterface(drawing, 1))).toEqual(["topsoil", "clay"]);
  });

  it("the half-space is never removed: whatever is removed, a last layer stays", () => {
    const bare = removeInterface(removeInterface(drawing, 1), 0);
    expect(bare.drawing.interfaces).toEqual([]);
    expect(bare.drawing.layers).toEqual([drawing.drawing.layers[0]]);
    expect(removeInterface(bare, 0)).toBe(bare);
    expect(removeInterface(drawing, 2)).toBe(drawing);
  });

  it("splitLayer cuts where the layer is thickest: a flat interface at its middle depth, both halves its values", () => {
    // The clay from 2 m down to a base from 9 m (x -5) to 12 m (x 25): thickest at x 25, 10 m;
    // cut flat at 7 m, above its base all along.
    const sloping = withInterfaces([
      flat(2),
      {
        points_m: [
          [-5, 9],
          [25, 12],
        ],
        smooth: false,
      },
    ]);
    const split = splitLayer(sloping, 1);
    expect(split.drawing.interfaces[1]).toEqual(flat(7));
    expect(split.drawing.interfaces[2]).toBe(sloping.drawing.interfaces[1]);
    expect(layerNames(split)).toEqual(["topsoil", "clay", "clay 2", "half-space"]);
    expect(split.drawing.layers[2].material).toBe(drawing.drawing.layers[1].material);
    // The half-space down to the model's bottom: from 8 to 20 m, cut at 14 m, kept last.
    const deep = splitLayer(drawing, 2);
    expect(deep.drawing.interfaces[2]).toEqual(flat(14));
    expect(layerNames(deep)).toEqual(["topsoil", "clay", "layer", "half-space"]);
  });

  it("where the base rises above that middle, splitLayer cuts parallel to the base, at the model's top at most", () => {
    // The clay from 2 m down to a base sloping from 6 m (x -5) to 12 m (x 25): thickest at x 25,
    // 10 m; cut 5 m above its base, from 1 m (over the clay's top: laid on it) to 7 m.
    const sloping = withInterfaces([
      flat(2),
      {
        points_m: [
          [-5, 6],
          [25, 12],
        ],
        smooth: false,
      },
    ]);
    expect(splitLayer(sloping, 1).drawing.interfaces[1]).toEqual({
      points_m: [
        [-5, 1],
        [25, 7],
      ],
      smooth: false,
    });
    // A smooth base, 3 m deep at x -5, 12 m at x 10, 4 m at x 25: thickest at x 10, 10 m; the cut
    // smooth as it, 5 m above it, at the model's top where the base is shallower than 5 m. A cut
    // shifted keeps a smooth base's curve between its points: it never lies under it.
    const smooth = withInterfaces([
      flat(2),
      {
        points_m: [
          [-5, 3],
          [10, 12],
          [25, 4],
        ],
        smooth: true,
      },
    ]);
    expect(splitLayer(smooth, 1).drawing.interfaces[1]).toEqual({
      points_m: [
        [-5, 0],
        [10, 7],
        [25, 0],
      ],
      smooth: true,
    });
  });

  it("a layer pinched out all along is not split", () => {
    const pinched = withInterfaces([flat(2), flat(2)]);
    expect(splitLayer(pinched, 1)).toBe(pinched);
  });

  it("names stay unique across the layers and the shapes", () => {
    expect(uniqueName("clay", drawing.drawing)).toBe("clay 2");
    expect(uniqueName("sand", drawing.drawing)).toBe("sand");
    expect(layerNames(splitLayer(splitLayer(drawing, 1), 1))).toEqual(["topsoil", "clay", "clay 3", "clay 2", "half-space"]);
    const circle = newShape(
      "circle",
      [
        [5, 5],
        [6, 5],
      ],
      drawing.drawing,
    );
    expect(circle.name).toBe("circle");
    const circled = addShape(drawing, circle).drawing;
    expect(newShape("circle", circle.kind === "circle" ? [circle.center_m, [6, 5]] : [], circled.drawing).name).toBe("circle 2");
    expect(uniqueName("lens", outlined.drawing)).toBe("lens 2");
  });

  it("soils lie on top, elastic below: a layer may be a soil under soils only, elastic over elastic only", () => {
    const soil = newMaterial("soil", "layer");
    const allowed = (edited: DrawingAndLine) => edited.drawing.layers.map((_, i) => kindsAllowed(edited.drawing.layers, i));
    const both = { elastic: true, soil: true };
    // All elastic: the topsoil may turn a soil, nothing under it.
    expect(allowed(drawing)).toEqual([both, { elastic: true, soil: false }, { elastic: true, soil: false }]);
    // The topsoil a soil: the clay may turn one too, the half-space under the elastic clay not.
    const topsoil = editLayer(drawing, 0, { material: soil });
    expect(allowed(topsoil)).toEqual([both, both, { elastic: true, soil: false }]);
    // The clay a soil as well: the topsoil over it stays one, the half-space may turn one.
    expect(allowed(editLayer(topsoil, 1, { material: soil }))).toEqual([{ elastic: false, soil: true }, both, both]);
  });

  it("a layer's name and values are edited on its row", () => {
    expect(editLayer(drawing, 1, { name: "silt", material: elastic(300) }).drawing.layers[1]).toEqual({
      name: "silt",
      material: elastic(300),
    });
  });
});

describe("points", () => {
  const interfacePoints = (edited: DrawingAndLine) => edited.drawing.interfaces[0].points_m;
  const outlinePoints = (edited: DrawingAndLine) => (edited.drawing.shapes[0] as Outline).points_m;

  it("a point added to an interface lands in x order, in place of one at its x", () => {
    const added = addCurvePoint(drawing, FIRST_INTERFACE, [4, 3]);
    expect(interfacePoints(added)).toEqual([
      [-5, 2],
      [4, 3],
      [25, 2],
    ]);
    expect(interfacePoints(addCurvePoint(added, FIRST_INTERFACE, [4, 5]))).toEqual([
      [-5, 2],
      [4, 5],
      [25, 2],
    ]);
    expect(drawing.drawing.interfaces[0]).toEqual(flat(2)); // the drawing given is not changed
  });

  it("a point added to an outline goes in the edge it lengthens least", () => {
    expect(outlinePoints(addOutlinePoint(outlined, 0, [4, 0.5]))).toEqual([
      [2, 1],
      [4, 0.5],
      [6, 1],
      [6, 3],
      [2, 3],
    ]);
  });

  it("an interface's point moved stays between its neighbours' x, and no higher than the section's top", () => {
    const three = addCurvePoint(drawing, FIRST_INTERFACE, [4, 3]);
    const moved = interfacePoints(moveCurvePoint(three, FIRST_INTERFACE, 1, [30, -1]))[1];
    expect(moved[0]).toBeLessThan(25);
    expect(moved[0]).toBeGreaterThan(24.99);
    expect(moved[1]).toBe(0);
  });

  it("an outline's point moved onto a neighbour, to a float's rounding, stays; a margin and more off it, moves", () => {
    // Onto [2, 1], its x a float's rounding past 2 (as 0.1 + 0.2 is past 0.3).
    expect(moveOutlinePoint(outlined, 0, 1, [2 * ((0.1 + 0.2) / 0.3), 1])).toBe(outlined);
    const offM = 2 + 2 * POSITION_MARGIN_M;
    expect(outlinePoints(moveOutlinePoint(outlined, 0, 1, [offM, 1]))[1]).toEqual([offM, 1]);
  });

  it("an interface keeps one point, an outline three", () => {
    const one = removeCurvePoint(drawing, FIRST_INTERFACE, 0);
    expect(interfacePoints(one)).toEqual([[25, 2]]);
    expect(removeCurvePoint(one, FIRST_INTERFACE, 0)).toBe(one);
    const three = removeOutlinePoint(outlined, 0, 0);
    expect(outlinePoints(three)).toHaveLength(3);
    expect(removeOutlinePoint(three, 0, 0)).toBe(three);
  });

  it("a curve drawn, a point added or dragged, stays in the model: over its span, a cell above its bottom at least", () => {
    // The model from x -5 to 25, 20 m deep, its cells 0.25 m down: 19.75 m deep at most.
    expect(
      newCurve(
        [
          [-9, 3],
          [30, 25],
        ],
        drawing.drawing,
      ).points_m,
    ).toEqual([
      [-5, 3],
      [25, 19.75],
    ]);
    expect(interfacePoints(moveCurvePoint(drawing, FIRST_INTERFACE, 1, [40, 30]))[1]).toEqual([25, 19.75]);
    expect(interfacePoints(addCurvePoint(drawing, FIRST_INTERFACE, [-9, 30]))[0]).toEqual([-5, 19.75]);
  });

  it("an interface moved moves all its points as far as they stay in the model", () => {
    expect(interfacePoints(moveCurveBy(drawing, FIRST_INTERFACE, [1, -3]))).toEqual([
      [-5, 0],
      [25, 0],
    ]);
    expect(interfacePoints(moveCurveBy(drawing, FIRST_INTERFACE, [0, 30]))).toEqual([
      [-5, 19.75],
      [25, 19.75],
    ]);
  });
});

describe("shapes", () => {
  it("a new shape goes on top of the others, over every layer", () => {
    const circle = newShape(
      "circle",
      [
        [5, 5],
        [6, 5],
      ],
      outlined.drawing,
    );
    expect(circle).toMatchObject({ kind: "circle", center_m: [5, 5], radius_m: 1 });
    const placed = addShape(outlined, circle);
    expect(placed.index).toBe(0);
    expect(placed.drawing.drawing.shapes.map((shape) => shape.name)).toEqual(["circle", "lens"]);
    expect(placed.drawing.drawing.layers).toBe(drawing.drawing.layers);
  });

  it("a shape begins elastic, an anomaly's values; a layer turned elastic a layer's; a soil begins as sand", () => {
    expect(newShape("outline", square.points_m, drawing.drawing).material).toEqual({
      kind: "elastic",
      shear_velocity_m_per_s: 120,
      compressional_velocity_m_per_s: 300,
      density_kg_per_m3: 1_700,
    });
    expect(newMaterial("elastic", "layer")).toEqual({
      kind: "elastic",
      shear_velocity_m_per_s: 300,
      compressional_velocity_m_per_s: 600,
      density_kg_per_m3: 1_900,
    });
    expect(newMaterial("soil", "shape")).toEqual({
      kind: "soil",
      soil: "sand",
      coordination_number: 9,
      non_slipping_fraction: 0.3,
    });
  });

  it("a shape moved moves all its points", () => {
    expect((moveShapeBy(outlined, 0, [1, 0.5]).drawing.shapes[0] as Outline).points_m[0]).toEqual([3, 1.5]);
    const circled = addShape(
      drawing,
      newShape(
        "circle",
        [
          [5, 5],
          [6, 5],
        ],
        drawing.drawing,
      ),
    ).drawing;
    expect(moveShapeBy(circled, 0, [-1, 1]).drawing.shapes[0]).toMatchObject({ center_m: [4, 6] });
  });

  it("shapes are reordered among themselves, edited and removed", () => {
    const two = addShape(
      outlined,
      newShape(
        "rectangle",
        [
          [0, 0],
          [2, 1],
        ],
        outlined.drawing,
      ),
    ).drawing;
    expect(moveShape(two, 1, 0).drawing.shapes.map((shape) => shape.name)).toEqual(["lens", "rectangle"]);
    expect(moveShape(two, 1, 5).drawing.shapes.map((shape) => shape.name)).toEqual(["rectangle", "lens"]);
    expect(removeShape(two, 0).drawing.shapes).toEqual([square]);
    expect(editShape(two, 1, { name: "lens 1" }).drawing.shapes[1].name).toBe("lens 1");
  });
});

describe("where a point lies", () => {
  const interfacesM = [
    [
      [-5, 2],
      [25, 2],
    ],
    [
      [-5, 8],
      [25, 8],
    ],
  ];

  it("in the layer under as many interfaces as lie at or above it, as sigpipe reads the drawing", () => {
    expect([1, 2, 5, 9].map((depthM) => layerAt(interfacesM, null, [0, depthM]))).toEqual([0, 1, 1, 2]);
  });

  it("an interface drawn above the surface or the one over it lies on it: the layer between pinched out", () => {
    // The surface 3 m down: the topsoil gone under it, nothing above it.
    const surfaceM = [
      [-5, 3],
      [25, 3],
    ];
    expect(layerAt(interfacesM, surfaceM, [0, 1])).toBe(-1);
    expect(layerAt(interfacesM, surfaceM, [0, 3.5])).toBe(1);
    // The second drawn at 1 m, over the first: the clay pinched out.
    expect(layerAt([interfacesM[0], [[0, 1]]], null, [0, 5])).toBe(2);
  });

  it("each layer's top, as it is painted: the surface, then each interface no higher than the one over it", () => {
    // The second interface drawn from 5 m down at x = 0 to 15 m at x = 100, the first flat at 10 m:
    // it lies on the first until they cross at x = 50.
    const tops = layerTopsM(
      [
        [
          [0, 10],
          [100, 10],
        ],
        [
          [0, 5],
          [100, 15],
        ],
      ],
      null,
      [0, 100],
    );
    expect(tops).toEqual([
      [
        [0, 0],
        [100, 0],
      ],
      [
        [0, 10],
        [100, 10],
      ],
      [
        [0, 10],
        [50, 10],
        [100, 15],
      ],
    ]);
    // A point's layer: the last whose top lies at or above it, as layerAt reads it.
    for (const pointM of [[25, 7], [25, 12], [75, 11], [75, 14]] as Point[]) {
      const layer = tops.findLastIndex((topM) => curveDepthM(topM, pointM[0]) <= pointM[1]);
      expect(layer).toBe(layerAt([tops[1], [[0, 5], [100, 15]]], null, pointM));
    }
  });

  it("in the first shape holding it, the top one first", () => {
    const shapesM = [
      [
        [0, 0],
        [4, 0],
        [4, 4],
        [0, 4],
      ],
      [
        [2, 2],
        [8, 2],
        [8, 8],
        [2, 8],
      ],
    ];
    expect([[1, 1], [3, 3], [6, 6], [9, 9]].map((pointM) => shapeAt(shapesM, pointM as Point))).toEqual([0, 0, 1, -1]);
  });
});

describe("the surface and the water table", () => {
  const water = (edited: DrawingAndLine) => edited.drawing.water_table?.points_m;
  const WATER_TABLE = { kind: "water_table" } as const;
  const SURFACE = { kind: "surface" } as const;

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
    const added = addCurvePoint(base, WATER_TABLE, [4, 5]);
    expect(water(added)).toEqual([
      [0, 4],
      [4, 5],
      [10, 6],
    ]);
    expect(water(addCurvePoint(added, WATER_TABLE, [4, 7]))?.[1]).toEqual([4, 7]); // in place of one at its x
    const moved = water(moveCurvePoint(added, WATER_TABLE, 1, [12, -3]))![1];
    expect(moved[0]).toBeLessThan(10);
    expect(moved[0]).toBeGreaterThan(9.99);
    expect(moved[1]).toBe(0);
    const one = removeCurvePoint(removeCurvePoint(added, WATER_TABLE, 0), WATER_TABLE, 0);
    expect(water(one)).toEqual([[10, 6]]);
    expect(removeCurvePoint(one, WATER_TABLE, 0)).toBe(one);
    expect(addCurvePoint(drawing, WATER_TABLE, [1, 1])).toBe(drawing); // none drawn: nothing to add to
    expect(drawing.drawing.water_table).toBeNull();
  });

  it("a curve's smoothness is edited, its points kept", () => {
    const base = setCurve(drawing, "surface", newCurve([[3, 5]], drawing.drawing));
    expect(editCurve(base, SURFACE, { smooth: true }).drawing.surface).toEqual({ points_m: [[3, 5]], smooth: true });
    expect(editCurve(drawing, SURFACE, { smooth: true })).toBe(drawing);
    expect(editCurve(drawing, FIRST_INTERFACE, { smooth: true }).drawing.interfaces[0]).toEqual({ ...flat(2), smooth: true });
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

  it("the water table is drawn in the server's pieces, in the soils or under them; until it answers, one piece in the soils", () => {
    const tableM: Point[] = [
      [-5, 2],
      [25, 2],
    ];
    const pieces = [
      { points_m: [tableM[0], [10, 2]], in_soils: true },
      { points_m: [[10, 2], tableM[1]], in_soils: false },
    ];
    expect(drawnWaterTable(tableM, pieces)).toEqual({ curveM: tableM, pieces });
    expect(drawnWaterTable(tableM, [])).toEqual({ curveM: tableM, pieces: [{ points_m: tableM, in_soils: true }] });
    expect(drawnWaterTable(null, pieces)).toBeNull();
  });

  it("holds the receivers and the shots at its depth, along the curve as sampled, flat past its ends", () => {
    const sampledM: Point[] = [
      [-5, 4],
      [5, 4],
      [15, 8],
      [25, 8],
    ];
    expect([-9, 0, 10, 20, 30].map((xM) => curveDepthM(sampledM, xM))).toEqual([4, 4, 6, 8, 8]);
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

  it("is read by the soils only: the water table is offered where a layer or a shape is a soil", () => {
    expect(hasSoil(drawing.drawing)).toBe(false);
    const soil = newMaterial("soil", "layer");
    expect(hasSoil(editLayer(drawing, 0, { material: soil }).drawing)).toBe(true);
    expect(hasSoil(editShape(outlined, 0, { material: soil }).drawing)).toBe(true);
  });
});

describe("receivers and shots", () => {
  const none: DrawingAndLine = { ...drawing, line: { ...drawing.line, receivers: null } };

  it("a line begins without receivers: a row placed, or one clicked after another", () => {
    expect(receiverPositionsM(null)).toEqual([]);
    expect(receiverDepthsM(null)).toEqual([]);
    const first = addReceiver(none, 3);
    expect(first.line.receivers).toEqual({ positions_m: [3], count: 1, spacing_m: null, depths_m: null });
    expect(addReceiver(first, 1).line.receivers).toEqual({ positions_m: [1, 3], count: 2, spacing_m: 2, depths_m: null });
    expect(placeRow(none, 0, 2, 3).line.receivers).toEqual({ positions_m: null, count: 3, spacing_m: 2, depths_m: null });
  });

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
    expect(moved.line.receivers?.positions_m?.[3]).toBeLessThan(6);
    expect(moved.line.receivers?.positions_m?.[3]).toBeGreaterThan(5.99);
  });

  it("a receiver removed leaves the others, the last one none: the line without receivers", () => {
    const two = placeRow(drawing, 0, 1, 2);
    expect(removeReceiver(two, 0).line.receivers).toEqual({ positions_m: [1], count: 1, spacing_m: null, depths_m: null });
    expect(removeReceiver(removeReceiver(two, 0), 0).line.receivers).toBeNull();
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
    expect(addReceiver(moved, 1).line.receivers?.depths_m).toEqual([0, 0, 1.5, 3, 0]);
    expect(removeReceiver(moved, 1).line.receivers?.depths_m).toEqual([0, 3, 0]);
    // All on the surface again: none given.
    expect(moveReceiver(moveReceiver(moved, 1, 2, 0), 2, 5, 0).line.receivers?.depths_m).toBeNull();
  });

  it("a shot placed joins those the line has, in order, on the surface: the shots given, no rule", () => {
    const placed = addShot(drawing, 3, [-2, 8], [0, 0]);
    expect(placed.line.shots).toEqual({
      every: null,
      between: false,
      end_spacing_count: null,
      positions_m: [-2, 3, 8],
      times_s: null,
      depths_m: null,
    });
    expect(addShot(placed, 5, [-2, 3, 8], [0, 1, 0]).line.shots.depths_m).toEqual([0, 1, 0, 0]);
    expect(removeShot(placed, 0, [-2, 3, 8], [2, 1, 0]).line.shots.depths_m).toEqual([1, 0]);
    // The shot chosen stays the same shot; the first placed is chosen.
    expect(addShot({ ...placed, shot: 1 }, -5, [-2, 3, 8], [0, 0, 0]).shot).toBe(2);
    expect(addShot({ ...placed, shot: 1 }, 9, [-2, 3, 8], [0, 0, 0]).shot).toBe(1);
    expect(addShot(drawing, 4, [], []).shot).toBe(0);
  });

  it("shots by hand begin with none, and the last one is removed too", () => {
    const byHand = shotsByHand(
      { ...drawing, line: { ...drawing.line, shots: { ...drawing.line.shots, end_spacing_count: 3 } } },
      [],
      [],
    );
    expect(byHand.line.shots).toEqual({
      every: null,
      between: false,
      end_spacing_count: null,
      positions_m: [],
      times_s: null,
      depths_m: null,
    });
    expect(removeShot(addShot(byHand, 4, [], []), 0, [4], [0]).line.shots.positions_m).toEqual([]);
  });

  it("shots switched to the rule start as every empty, at receivers, end spacings 1, the first shot chosen", () => {
    const placed = { ...addShot(drawing, 3, [-2, 8], [0, 0]), shot: 2 };
    const ruled = shotsByRule(placed);
    expect(ruled.line.shots).toEqual({
      every: null,
      between: false,
      end_spacing_count: 1,
      positions_m: null,
      times_s: null,
      depths_m: null,
    });
    expect(ruled.shot).toBe(0);
    // The rule changed: its shots others, the first chosen.
    const every = editShotRule({ ...ruled, shot: 3 }, { every: 2 });
    expect(every.line.shots).toMatchObject({ every: 2, end_spacing_count: 1 });
    expect(every.shot).toBe(0);
  });

  it("a shot removed leaves the shot chosen as it was, or the one in its place", () => {
    const three = { ...addShot(drawing, 3, [1, 2], [0, 0]), shot: 2 };
    const at = [1, 2, 3];
    expect(removeShot(three, 0, at, [0, 0, 0]).shot).toBe(1); // the same shot, one place up
    expect(removeShot(three, 2, at, [0, 0, 0]).shot).toBe(1); // the chosen gone: the one before it, the last
    expect(removeShot({ ...three, shot: 0 }, 0, at, [0, 0, 0]).shot).toBe(0); // the next in its place
  });

  it("a rule's shot moved down turns the rule's shots into their places, each at its depth", () => {
    const rule: DrawingAndLine = {
      ...drawing,
      line: { ...drawing.line, shots: { ...drawing.line.shots, every: 2, end_spacing_count: 1 } },
    };
    // As the server places them: an end shot each side and one at each second receiver.
    const buried = moveShot(rule, 1, 2, 2.5, [-3, 2, 9], [0, 0, 0]);
    expect(buried.line.shots).toEqual({
      every: null,
      between: false,
      end_spacing_count: null,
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
    expect(draggedDepthM(0, -2, 0.1, drawn, null)).toBe(0);
    expect(draggedDepthM(0, 0.08, 0.1, drawn, null)).toBe(0);
    expect(draggedDepthM(0, 1.23456, 0.1, drawn, null)).toBe(1.235);
    expect(draggedDepthM(2, -0.5, 0.1, drawn, null)).toBe(1.5);
    expect(draggedDepthM(2, -1.95, 0.1, drawn, null)).toBe(0); // brought up onto it
    expect(draggedDepthM(0, 1.3, 0.1, drawn, [2, 0.5])).toBe(1.5); // snapped: on the grid's lines down
  });
});

describe("the chosen shot's domain, drawn as lines", () => {
  // Its outline 50 m across and 40 m down, its absorbing layers 5 m thick; under a surface 2 m
  // down at x -5, 4 m at 25 (flat past its ends).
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
  const plain: ShotDomain = { ...domain, absorbing_left_m: -20, absorbing_right_m: 30, absorbing_bottom_m: -40 };

  it("is outlined from its left to its right, the surface its top, down to its bottom", () => {
    expect(drawnDomain(domain, surfaceM, "c-pml").outlineM).toEqual([
      [-20, 2],
      [-5, 2],
      [25, 4],
      [30, 4],
      [30, 40],
      [-20, 40],
    ]);
    expect(drawnDomain(domain, null, "c-pml").outlineM).toEqual([
      [-20, 0],
      [30, 0],
      [30, 40],
      [-20, 40],
    ]);
  });

  it("under C-PML, its layers' inner edge from the surface down and across", () => {
    const drawn = drawnDomain(domain, surfaceM, "c-pml");
    expect(drawn.innerM).toEqual([
      [-15, 2],
      [-15, 35],
      [25, 35],
      [25, 4],
    ]);
    expect(drawn.absorbingM).toBeNull();
  });

  it("under Stacey's condition, its sides and bottom absorb", () => {
    const drawn = drawnDomain(plain, surfaceM, "stacey");
    expect(drawn.absorbingM).toEqual([
      [-20, 2],
      [-20, 40],
      [30, 40],
      [30, 4],
    ]);
    expect(drawn.innerM).toBeNull();
  });

  it("with free edges, its outline alone", () => {
    const drawn = drawnDomain(plain, surfaceM, "none");
    expect(drawn.innerM).toBeNull();
    expect(drawn.absorbingM).toBeNull();
  });
});

describe("history", () => {
  it("undo and redo", () => {
    const first = begin(drawing);
    const added = record(first, addCurvePoint(drawing, FIRST_INTERFACE, [4, 3]));
    const dragged = amend(
      record(added, moveCurvePoint(added.present, FIRST_INTERFACE, 1, [4, 4])),
      moveCurvePoint(added.present, FIRST_INTERFACE, 1, [4, 5]),
    );
    expect(dragged.past).toHaveLength(2); // the drag is one step
    const undone = undo(dragged);
    expect(undone.present).toBe(added.present);
    expect(undo(undone).present).toBe(drawing);
    expect(redo(undo(undone)).present).toBe(added.present);
    expect(record(undo(undone), addCurvePoint(drawing, FIRST_INTERFACE, [5, 3])).future).toEqual([]); // an edit drops what was undone
    expect(record(undone, undone.present)).toBe(undone); // the same drawing is no step
    expect(undo(first)).toBe(first);
  });
});

describe("the source and SPECFEM2D's settings", () => {
  it("gives an axisymmetric run a vertical force, no Stacey edge and a free-form mesh, and leaves plane strain's as they are", () => {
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
    // Free edges: an axisymmetric run's too.
    expect(withGeometry({ ...settings, absorbing_boundary: "none" }, "axisymmetric").absorbing_boundary).toBe("none");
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
    // C-PML in plane strain: the edges' choice only.
    expect(cpuWarnings(settings("plane_strain", "c-pml"), machine(true))).toEqual({ absorbing_boundary: ON_THE_CPU });
    // Axisymmetric with C-PML: both choices; with free edges, the geometry's alone.
    expect(cpuWarnings(settings("axisymmetric", "c-pml"), machine(true))).toEqual({
      geometry: ON_THE_CPU,
      absorbing_boundary: ON_THE_CPU,
    });
    expect(cpuWarnings(settings("axisymmetric", "none"), machine(true))).toEqual({ geometry: ON_THE_CPU });
    // Stacey's edges or free ones in plane strain: the GPU's, nothing to warn of.
    expect(cpuWarnings(settings("plane_strain", "stacey"), machine(true))).toEqual({});
    expect(cpuWarnings(settings("plane_strain", "none"), machine(true))).toEqual({});
    // Without CUDA (a CPU build, none found, the machine not yet known): the CPU is all there is.
    expect(cpuWarnings(settings("axisymmetric", "c-pml"), machine(false))).toEqual({});
    expect(cpuWarnings(settings("axisymmetric", "c-pml"), machine(null))).toEqual({});
    expect(cpuWarnings(settings("axisymmetric", "c-pml"), null)).toEqual({});
    expect(ON_THE_CPU).toBe("These runs use the CPU: the GPU runs only plane strain without C-PML.");
  });

  it("warns of a line long to run where its cost's check fails, whichever its meshing", () => {
    const found = "about 5.8 h on one core, 1 run as long as this shot's, free-form; in rows about 1.9 h";
    const grid: Check = { name: "grid", found: "every cell under the surface holds ground", holds: true };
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

  it("reads its velocity, or its soil by sigpipe's name and its contacts, a part each", () => {
    expect(described(elastic(300), null)).toEqual(["Vs 300 m/s"]);
    const sand = { kind: "soil", soil: "sand", coordination_number: 8, non_slipping_fraction: 0.2 } as const;
    expect(described(sand, soilName(sand, [SAND]))).toEqual(["Sand", "N 8"]);
  });

  it("names a soil of its own properties so", () => {
    expect(soilName({ kind: "soil", soil: SOIL_PROPERTIES, coordination_number: 8, non_slipping_fraction: 0.2 }, [SAND])).toBe(
      "own soil",
    );
  });
});
