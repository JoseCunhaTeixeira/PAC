import { describe, expect, it } from "vitest";
import {
  addInterfacePoint,
  addInterface,
  addOutlinePoint,
  addReceiver,
  addShape,
  addShot,
  amend,
  begin,
  cpuWarning,
  editInterface,
  editLayer,
  editShape,
  editShotRule,
  keptEdit,
  lineCostWarning,
  moveInterfaceBy,
  moveInterfacePoint,
  moveOutlinePoint,
  moveReceiver,
  moveShape,
  moveShapeBy,
  moveShot,
  newInterface,
  newMaterial,
  newShape,
  ON_THE_CPU,
  parText,
  parValue,
  placeRow,
  record,
  redo,
  removeInterfacePoint,
  removeInterface,
  removeOutlinePoint,
  removeReceiver,
  removeShape,
  removeShot,
  reshape,
  setInterface,
  shotsByHand,
  shotsByRule,
  snapped,
  splitLayer,
  undo,
  uniqueName,
  unsaved,
  withQualityFactor,
} from "./edit";
import { POSITION_MARGIN_M } from "../kit/numbers";
import {
  interfaceDepthM,
  described,
  drawnInterface,
  columnParts,
  drawnDomain,
  drawnWaterTable,
  hasSoil,
  kindsAllowed,
  layerAt,
  layerTopsM,
  pastModelM,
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
  SchemaInterface as Interface,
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
const flat = (depthM: number): Interface => ({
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
      geometry: "plane_strain",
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
/** A smooth interface's depth at `xM`, as sigpipe samples it (scipy's PchipInterpolator, flat past
 * its ends): its points' Hermite cubics, each slope the weighted harmonic mean of the slopes beside
 * it (none where they differ in sign), an end's the three-point estimate held to its side's sign
 * and to three times its slope. */
function pchipDepthM(points: Point[], xM: number): number {
  const xs = points.map(([x]) => x);
  const ys = points.map(([, y]) => y);
  const last = xs.length - 1;
  if (xM <= xs[0]) return ys[0];
  if (xM >= xs[last]) return ys[last];
  const hs = xs.slice(1).map((x, k) => x - xs[k]);
  const deltas = hs.map((h, k) => (ys[k + 1] - ys[k]) / h);
  const end = (h0: number, h1: number, d0: number, d1: number) => {
    const slope = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1);
    if (Math.sign(slope) !== Math.sign(d0)) return 0;
    return Math.sign(d0) !== Math.sign(d1) && Math.abs(slope) > Math.abs(3 * d0) ? 3 * d0 : slope;
  };
  const slopes = xs.map((_, k) => {
    if (last === 1) return deltas[0];
    if (k === 0) return end(hs[0], hs[1], deltas[0], deltas[1]);
    if (k === last) return end(hs[last - 1], hs[last - 2], deltas[last - 1], deltas[last - 2]);
    const [before, after] = [deltas[k - 1], deltas[k]];
    if (Math.sign(before) !== Math.sign(after) || before === 0 || after === 0) return 0;
    const [w1, w2] = [2 * hs[k] + hs[k - 1], hs[k] + 2 * hs[k - 1]];
    return (w1 + w2) / (w1 / before + w2 / after);
  });
  const k = xs.findIndex((x, i) => xM >= x && xM <= xs[i + 1]);
  const t = (xM - xs[k]) / hs[k];
  return (
    (2 * t ** 3 - 3 * t ** 2 + 1) * ys[k] +
    (t ** 3 - 2 * t ** 2 + t) * hs[k] * slopes[k] +
    (-2 * t ** 3 + 3 * t ** 2) * ys[k + 1] +
    (t ** 3 - t ** 2) * hs[k] * slopes[k + 1]
  );
}
const withInterfaces = (interfaces: Interface[]): DrawingAndLine => ({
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
    const sloping = newInterface(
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
    const deep = addInterface(drawing, newInterface([[0, 12]], drawing.drawing));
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
    // A smooth base, 3 m deep at x -5, 12 m at x 10, 4 m at x 25: thickest at x 10, 10 m; rising
    // nearer the model's top than half that, the cut the base scaled (7/9) from the top at its
    // shallowest point to the middle, 7 m, at x 10; each point to a hundredth of a cell.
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
        [25, 0.7775],
      ],
      smooth: true,
    });
  });

  it("a smooth base rising to the model's top is cut under it nowhere, sampled as sigpipe samples it", () => {
    // 7 m deep at x 6, at the top at x 8, 17 m at x 18: thickest from x 18 on, 15 m, its middle 9.5 m.
    const base: Interface = {
      points_m: [
        [6, 7],
        [8, 0],
        [18, 17],
      ],
      smooth: true,
    };
    const cut = splitLayer(withInterfaces([flat(2), base]), 1).drawing.interfaces[1];
    expect(cut.smooth).toBe(true);
    expect(pchipDepthM(cut.points_m, 18)).toBeCloseTo(9.5, 9);
    for (let xM = -5; xM <= 25; xM += 0.01) {
      const cutM = pchipDepthM(cut.points_m, xM);
      expect(cutM).toBeGreaterThanOrEqual(-POSITION_MARGIN_M);
      expect(cutM).toBeLessThanOrEqual(pchipDepthM(base.points_m, xM) + POSITION_MARGIN_M);
    }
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
    const added = addInterfacePoint(drawing, FIRST_INTERFACE, [4, 3]);
    expect(interfacePoints(added)).toEqual([
      [-5, 2],
      [4, 3],
      [25, 2],
    ]);
    expect(interfacePoints(addInterfacePoint(added, FIRST_INTERFACE, [4, 5]))).toEqual([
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
    const three = addInterfacePoint(drawing, FIRST_INTERFACE, [4, 3]);
    const moved = interfacePoints(moveInterfacePoint(three, FIRST_INTERFACE, 1, [30, -1]))[1];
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
    const one = removeInterfacePoint(drawing, FIRST_INTERFACE, 0);
    expect(interfacePoints(one)).toEqual([[25, 2]]);
    expect(removeInterfacePoint(one, FIRST_INTERFACE, 0)).toBe(one);
    const three = removeOutlinePoint(outlined, 0, 0);
    expect(outlinePoints(three)).toHaveLength(3);
    expect(removeOutlinePoint(three, 0, 0)).toBe(three);
  });

  it("an interface drawn, a point added or dragged, stays in the model: over its span, a cell above its bottom at least", () => {
    // The model from x -5 to 25, 20 m deep, its cells 0.25 m down: 19.75 m deep at most.
    expect(
      newInterface(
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
    expect(interfacePoints(moveInterfacePoint(drawing, FIRST_INTERFACE, 1, [40, 30]))[1]).toEqual([25, 19.75]);
    expect(interfacePoints(addInterfacePoint(drawing, FIRST_INTERFACE, [-9, 30]))[0]).toEqual([-5, 19.75]);
  });

  it("an interface moved moves all its points as far as they stay in the model", () => {
    expect(interfacePoints(moveInterfaceBy(drawing, FIRST_INTERFACE, [1, -3]))).toEqual([
      [-5, 0],
      [25, 0],
    ]);
    expect(interfacePoints(moveInterfaceBy(drawing, FIRST_INTERFACE, [0, 30]))).toEqual([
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

  it("an interface's depth found among its points by halves, a few of them read: the section's layers painted at once on every edit", () => {
    // An interface as sigpipe draws one at 0.5 m cells: a point every 5 cm along 80 m.
    const pointsM = Array.from({ length: 1_601 }, (_, i) => [i * 0.05, 2 + Math.sin(i / 100)]);
    let reads = 0;
    const counted = new Proxy(pointsM, {
      get(target, key, receiver) {
        if (typeof key === "string" && /^\d+$/.test(key)) reads += 1;
        return Reflect.get(target, key, receiver);
      },
    });
    for (const xM of [-1, 0, 0.05, 0.075, 40.01, 79.99, 80, 81]) {
      const i = Math.min(Math.max(Math.ceil(xM / 0.05 - 1e-9), 1), 1_600);
      const [[x0M, depth0M], [x1M, depth1M]] = [pointsM[i - 1], pointsM[i]];
      const expectedM = xM <= 0 ? pointsM[0][1] : xM >= 80 ? pointsM[1_600][1] : depth0M + ((xM - x0M) * (depth1M - depth0M)) / (x1M - x0M);
      reads = 0;
      expect(interfaceDepthM(counted, xM)).toBeCloseTo(expectedM, 12);
      expect(reads).toBeLessThanOrEqual(2 * Math.ceil(Math.log2(pointsM.length)) + 4);
    }
    // Two points at one x (a step): its depth there the first's, as before.
    expect(interfaceDepthM([[0, 1], [5, 2], [5, 6], [10, 6]], 5)).toBe(2);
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
      const layer = tops.findLastIndex((topM) => interfaceDepthM(topM, pointM[0]) <= pointM[1]);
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

  it("an interface drawn keeps its points in order of x, one to an x, none above the section's top", () => {
    const made = newInterface(
      [
        [8.123, 4],
        [2, -1],
        [2, 3],
        [5, 1],
      ],
      drawing.drawing,
      true,
    );
    expect(made).toEqual({
      points_m: [
        [2, 3],
        [5, 1],
        [8.125, 4],
      ],
      smooth: true,
    });
    expect(newInterface([[3, 2]], drawing.drawing)).toEqual({ points_m: [[3, 2]], smooth: false });
  });

  it("two points of an interface a rounding apart are one", () => {
    // The model's side a rounding off a hundredth of a cell: a point clamped to it, and one
    // drawn at it.
    const side = drawing.drawing.span_m[1] + POSITION_MARGIN_M / 10;
    const drawn = { ...drawing.drawing, span_m: [drawing.drawing.span_m[0], side] as Point };
    const made = newInterface(
      [
        [side + 5, 2],
        [drawing.drawing.span_m[1], 3],
      ],
      drawn,
    );
    expect(made.points_m).toHaveLength(1);
  });

  it("an interface drawn takes the place of the one before, and removed leaves none", () => {
    const surface = newInterface(
      [
        [0, 1],
        [10, 2],
      ],
      drawing.drawing,
    );
    const drawn = setInterface(drawing, "surface", surface);
    expect(drawn.drawing.surface).toBe(surface);
    expect(drawn.drawing.water_table).toBeNull();
    const redrawn = setInterface(drawn, "surface", newInterface([[3, 5]], drawing.drawing, true));
    expect(redrawn.drawing.surface).toEqual({ points_m: [[3, 5]], smooth: true });
    expect(setInterface(redrawn, "surface", null).drawing.surface).toBeNull();
    expect(drawing.drawing.surface).toBeNull(); // the drawing given is not changed
  });

  it("an interface's point added lands in order of x, moved stays between its neighbours, and an interface keeps one", () => {
    const base = setInterface(
      drawing,
      "water_table",
      newInterface(
        [
          [0, 4],
          [10, 6],
        ],
        drawing.drawing,
      ),
    );
    const added = addInterfacePoint(base, WATER_TABLE, [4, 5]);
    expect(water(added)).toEqual([
      [0, 4],
      [4, 5],
      [10, 6],
    ]);
    expect(water(addInterfacePoint(added, WATER_TABLE, [4, 7]))?.[1]).toEqual([4, 7]); // in place of one at its x
    const moved = water(moveInterfacePoint(added, WATER_TABLE, 1, [12, -3]))![1];
    expect(moved[0]).toBeLessThan(10);
    expect(moved[0]).toBeGreaterThan(9.99);
    expect(moved[1]).toBe(0);
    const one = removeInterfacePoint(removeInterfacePoint(added, WATER_TABLE, 0), WATER_TABLE, 0);
    expect(water(one)).toEqual([[10, 6]]);
    expect(removeInterfacePoint(one, WATER_TABLE, 0)).toBe(one);
    expect(addInterfacePoint(drawing, WATER_TABLE, [1, 1])).toBe(drawing); // none drawn: nothing to add to
    expect(drawing.drawing.water_table).toBeNull();
  });

  it("an interface's smoothness is edited, its points kept", () => {
    const base = setInterface(drawing, "surface", newInterface([[3, 5]], drawing.drawing));
    expect(editInterface(base, SURFACE, { smooth: true }).drawing.surface).toEqual({ points_m: [[3, 5]], smooth: true });
    expect(editInterface(drawing, SURFACE, { smooth: true })).toBe(drawing);
    expect(editInterface(drawing, FIRST_INTERFACE, { smooth: true }).drawing.interfaces[0]).toEqual({ ...flat(2), smooth: true });
  });

  it("is drawn as the server sampled it, as the drawing has it until it answers, and not at all where none is", () => {
    const made = newInterface([[0, 2]], drawing.drawing);
    const sampledM: Point[] = [
      [-5, 2],
      [25, 2],
    ];
    expect(drawnInterface(made, sampledM)).toBe(sampledM);
    expect(drawnInterface(made, null)).toBe(made.points_m);
    expect(drawnInterface(null, sampledM)).toBeNull();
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
    expect(drawnWaterTable(tableM, pieces)).toEqual({ interfaceM: tableM, pieces });
    expect(drawnWaterTable(tableM, [])).toEqual({ interfaceM: tableM, pieces: [{ points_m: tableM, in_soils: true }] });
    expect(drawnWaterTable(null, pieces)).toBeNull();
  });

  it("holds the receivers and the shots at its depth, along the surface as sampled, flat past its ends", () => {
    const sampledM: Point[] = [
      [-5, 4],
      [5, 4],
      [15, 8],
      [25, 8],
    ];
    expect([-9, 0, 10, 20, 30].map((xM) => interfaceDepthM(sampledM, xM))).toEqual([4, 4, 6, 8, 8]);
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
    const first = addReceiver(none, 3);
    expect(first.line.receivers).toEqual({ positions_m: [3], count: 1, spacing_m: null, depths_m: null });
    expect(addReceiver(first, 1).line.receivers).toEqual({ positions_m: [1, 3], count: 2, spacing_m: 2, depths_m: null });
    expect(placeRow(none, 0, 2, 3).line.receivers).toEqual({ positions_m: null, count: 3, spacing_m: 2, depths_m: null });
  });

  it("receivers placed in a row from 0 at a spacing are the line's own row, on the surface", () => {
    const row = placeRow(drawing, 0, 1.5, 6);
    expect(row.line.receivers).toEqual({ positions_m: null, count: 6, spacing_m: 1.5, depths_m: null });
    const shifted = placeRow(moveReceiver(drawing, 1, 2.5), 3, 1.5, 3);
    expect(shifted.line.receivers).toEqual({ positions_m: [3, 4.5, 6], count: 3, spacing_m: 1.5, depths_m: null });
  });

  it("a receiver added or moved keeps the order, its spacing the median gap", () => {
    const added = addReceiver(drawing, 5);
    expect(added.line.receivers).toEqual({ positions_m: [0, 2, 4, 5, 6], count: 5, spacing_m: 1.5, depths_m: null });
    const moved = moveReceiver(added, 3, 9);
    expect(moved.line.receivers?.positions_m?.[3]).toBeLessThan(6);
    expect(moved.line.receivers?.positions_m?.[3]).toBeGreaterThan(5.99);
  });

  it("a receiver removed leaves the others, the last one none: the line without receivers", () => {
    const two = placeRow(drawing, 0, 1, 2);
    expect(removeReceiver(two, 0).line.receivers).toEqual({ positions_m: [1], count: 1, spacing_m: null, depths_m: null });
    expect(removeReceiver(removeReceiver(two, 0), 0).line.receivers).toBeNull();
  });

  it("a receiver moved goes along the surface only, no depth given; where it stays, the drawing as it is", () => {
    const moved = moveReceiver(drawing, 2, 5);
    expect(moved.line.receivers).toEqual({ positions_m: [0, 2, 5, 6], count: 4, spacing_m: 2, depths_m: null });
    expect(moveReceiver(drawing, 1, 2)).toBe(drawing);
  });

  it("a shot placed joins those the line has, in order, on the surface: the shots given, no rule", () => {
    const placed = addShot(drawing, 3, [-2, 8]);
    expect(placed.line.shots).toEqual({
      every: null,
      between: false,
      end_spacing_count: null,
      positions_m: [-2, 3, 8],
      times_s: null,
      depths_m: null,
    });
    expect(addShot(placed, 5, [-2, 3, 8]).line.shots).toMatchObject({ positions_m: [-2, 3, 5, 8], depths_m: null });
    expect(removeShot(placed, 0, [-2, 3, 8]).line.shots).toMatchObject({ positions_m: [3, 8], depths_m: null });
    // The shot chosen stays the same shot; the first placed is chosen.
    expect(addShot({ ...placed, shot: 1 }, -5, [-2, 3, 8]).shot).toBe(2);
    expect(addShot({ ...placed, shot: 1 }, 9, [-2, 3, 8]).shot).toBe(1);
    expect(addShot(drawing, 4, []).shot).toBe(0);
  });

  it("shots by hand begin with none, and the last one is removed too", () => {
    const byHand = shotsByHand(
      { ...drawing, line: { ...drawing.line, shots: { ...drawing.line.shots, end_spacing_count: 3 } } },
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
    expect(removeShot(addShot(byHand, 4, []), 0, [4]).line.shots.positions_m).toEqual([]);
  });

  it("shots switched to the rule start as every empty, at receivers, end spacings 1, the first shot chosen", () => {
    const placed = { ...addShot(drawing, 3, [-2, 8]), shot: 2 };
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
    const three = { ...addShot(drawing, 3, [1, 2]), shot: 2 };
    const at = [1, 2, 3];
    expect(removeShot(three, 0, at).shot).toBe(1); // the same shot, one place up
    expect(removeShot(three, 2, at).shot).toBe(1); // the chosen gone: the one before it, the last
    expect(removeShot({ ...three, shot: 0 }, 0, at).shot).toBe(0); // the next in its place
  });

  it("a rule's shot moved along turns the rule's shots into their places, on the surface", () => {
    const rule: DrawingAndLine = {
      ...drawing,
      line: { ...drawing.line, shots: { ...drawing.line.shots, every: 2, end_spacing_count: 1 } },
    };
    // As the server places them: an end shot each side and one at each second receiver.
    const moved = moveShot(rule, 1, 3, [-3, 2, 9]);
    expect(moved.line.shots).toEqual({
      every: null,
      between: false,
      end_spacing_count: null,
      positions_m: [-3, 3, 9],
      times_s: null,
      depths_m: null,
    });
    // Not moved: the rule kept.
    expect(moveShot(rule, 1, 2, [-3, 2, 9])).toBe(rule);
    // Moved along, kept between its neighbours.
    expect(moveShot(moved, 1, 12, [-3, 3, 9]).line.shots.positions_m).toEqual([-3, 9, 9]);
  });
});

describe("the chosen shot's domain, as the section draws it", () => {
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

  it("is outlined up its left side from its bottom, along the surface, down its right side and back along its bottom", () => {
    expect(drawnDomain(domain, surfaceM, "c-pml").outlineM).toEqual([
      [-20, 40],
      [-20, 2],
      [-5, 2],
      [25, 4],
      [30, 4],
      [30, 40],
      [-20, 40],
    ]);
    expect(drawnDomain(domain, null, "c-pml").outlineM).toEqual([
      [-20, 40],
      [-20, 0],
      [30, 0],
      [30, 40],
      [-20, 40],
    ]);
  });

  it("under C-PML, its layers a band each side from the surface to its bottom and one along its bottom between them, from its outline in to where they begin", () => {
    const drawn = drawnDomain(domain, surfaceM, "c-pml");
    expect(drawn.bandsM).toEqual([
      [
        [-20, 40],
        [-20, 2],
        [-15, 2],
        [-15, 40],
      ],
      [
        [25, 40],
        [25, 4],
        [30, 4],
        [30, 40],
      ],
      [
        [-15, 35],
        [25, 35],
        [25, 40],
        [-15, 40],
      ],
    ]);
    expect(drawn.absorbingM).toBeNull();
  });

  it("under Stacey's condition, its edges but the surface absorb: down its left side, along its bottom, up its right side", () => {
    const drawn = drawnDomain(plain, surfaceM, "stacey");
    expect(drawn.absorbingM).toEqual([
      [-20, 2],
      [-20, 40],
      [30, 40],
      [30, 4],
    ]);
    expect(drawn.bandsM).toEqual([]);
  });

  it("with free edges, its outline alone", () => {
    const drawn = drawnDomain(plain, surfaceM, "none");
    expect(drawn.bandsM).toEqual([]);
    expect(drawn.absorbingM).toBeNull();
  });

  it("its run's ground past the model: beside its sides and under its bottom, out to where its layers begin", () => {
    // Its run stops at the model: nothing past it, nor a float's breadth past it.
    expect(pastModelM(domain, [-15, 25], 35)).toEqual({ sidesM: [], belowM: null, acrossM: [-15, 25] });
    expect(pastModelM(domain, [-15 + POSITION_MARGIN_M / 2, 25 - POSITION_MARGIN_M / 2], 35 - POSITION_MARGIN_M / 2)).toEqual({
      sidesM: [],
      belowM: null,
      acrossM: [-15, 25],
    });
    // A station on the model's sides, its bottom shallower than the waves need: past both sides
    // and under it, across from where the layers begin on the left to where they begin on the
    // right; under Stacey's condition or free edges, out to its outline.
    expect(pastModelM(domain, [-10, 20], 20)).toEqual({
      sidesM: [
        [-15, -10],
        [20, 25],
      ],
      belowM: [20, 35],
      acrossM: [-15, 25],
    });
    expect(pastModelM(plain, [-10, 20], 20)).toEqual({
      sidesM: [
        [-20, -10],
        [20, 30],
      ],
      belowM: [20, 40],
      acrossM: [-20, 30],
    });
    expect(pastModelM(plain, [-20, 22], 40)).toEqual({ sidesM: [[22, 30]], belowM: null, acrossM: [-20, 30] });
  });
});

describe("a column's parts, as the section fills them", () => {
  // Under a surface 1 m down, an interface from 4 m down at x 0 to 6 m at x 8 (flat past its
  // ends), a model 20 m deep; two rectangles 2 to 3 m down, one from x -1 to 3, one from 5 to 7.
  const surfaceM = [
    [0, 1],
    [10, 1],
  ];
  const interfacesM = [
    [
      [0, 4],
      [8, 6],
    ],
  ];
  const shapesM = [
    [
      [-1, 2],
      [3, 2],
      [3, 3],
      [-1, 3],
    ],
    [
      [5, 2],
      [7, 2],
      [7, 3],
      [5, 3],
    ],
  ];
  // Its two layers, or its half-space alone; or over a background, none.
  const layered = { ...drawing.drawing, depth_m: 20, layers: drawing.drawing.layers.slice(1) };
  const halfSpace = { ...layered, layers: layered.layers.slice(1) };
  const overBackground = { ...layered, layers: [], background: { kind: "grid" as const, path: "grid.hdf5" } };

  it("each layer from its top to the model's bottom, then each shape's stretch across it, the first on top", () => {
    expect(columnParts(layered, interfacesM, surfaceM, shapesM, 0)).toEqual([
      { part: "layer", index: 0, topM: 1, bottomM: 20 },
      { part: "layer", index: 1, topM: 4, bottomM: 20 },
      { part: "shape", index: 0, topM: 2, bottomM: 3 },
    ]);
    expect(columnParts(layered, interfacesM, surfaceM, shapesM, 6)).toEqual([
      { part: "layer", index: 0, topM: 1, bottomM: 20 },
      { part: "layer", index: 1, topM: 5.5, bottomM: 20 },
      { part: "shape", index: 1, topM: 2, bottomM: 3 },
    ]);
    // Both across it: the last first, the first painted on top.
    const both = [shapesM[0], shapesM[0].map(([xM, depthM]) => [xM, depthM + 0.5])];
    expect(columnParts(halfSpace, [], surfaceM, both, 0).map(({ part, index }) => [part, index])).toEqual([
      ["layer", 0],
      ["shape", 1],
      ["shape", 0],
    ]);
    // Over a background: its shapes alone.
    expect(columnParts(overBackground, [], surfaceM, shapesM, 0)).toEqual([{ part: "shape", index: 0, topM: 2, bottomM: 3 }]);
  });

  it("a shape over the surface cut at it, and one across the model's bottom at it", () => {
    const high = [
      [
        [-1, 0],
        [1, 0],
        [1, 25],
        [-1, 25],
      ],
    ];
    expect(columnParts(halfSpace, [], surfaceM, high, 0)).toEqual([
      { part: "layer", index: 0, topM: 1, bottomM: 20 },
      { part: "shape", index: 0, topM: 1, bottomM: 20 },
    ]);
  });
});

describe("history", () => {
  it("undo and redo", () => {
    const first = begin(drawing);
    const added = record(first, addInterfacePoint(drawing, FIRST_INTERFACE, [4, 3]));
    const dragged = amend(
      record(added, moveInterfacePoint(added.present, FIRST_INTERFACE, 1, [4, 4])),
      moveInterfacePoint(added.present, FIRST_INTERFACE, 1, [4, 5]),
    );
    expect(dragged.past).toHaveLength(2); // the drag is one step
    const undone = undo(dragged);
    expect(undone.present).toBe(added.present);
    expect(undo(undone).present).toBe(drawing);
    expect(redo(undo(undone)).present).toBe(added.present);
    expect(record(undo(undone), addInterfacePoint(drawing, FIRST_INTERFACE, [5, 3])).future).toEqual([]); // an edit drops what was undone
    expect(record(undone, undone.present)).toBe(undone); // the same drawing is no step
    expect(undo(first)).toBe(first);
  });

  it("a tab's copy of a drawing it never edited is no edit: the drawing as saved since shown", () => {
    const stored = <T,>(value: T): T => JSON.parse(JSON.stringify(value)) as T;
    const newer = addInterfacePoint(drawing, FIRST_INTERFACE, [4, 3]);
    expect(keptEdit(stored({ name: "d", drawing, from: drawing }), "d", newer)).toBe(newer);
    const edited = editShotRule(drawing, { end_spacing_count: 2 });
    expect(keptEdit(stored({ name: "d", drawing: edited, from: drawing }), "d", drawing)).toEqual(edited);
    expect(keptEdit(stored({ name: "other", drawing: edited, from: drawing }), "d", drawing)).toBe(drawing);
  });

  it("a shot chosen is no change to save: the ground or the line edited is", () => {
    expect(unsaved(drawing, drawing)).toBe(false);
    expect(unsaved({ ...drawing, shot: 1 }, drawing)).toBe(false);
    expect(unsaved(addInterfacePoint(drawing, FIRST_INTERFACE, [4, 3]), drawing)).toBe(true);
    expect(unsaved(editShotRule(drawing, { end_spacing_count: 2 }), drawing)).toBe(true);
  });
});

describe("the source and SPECFEM2D's settings", () => {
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

  it("warns, where this machine's SPECFEM2D is a CUDA build, where C-PML's edges send the runs to the CPU", () => {
    const machine = (cuda: boolean | null): Machine => ({
      core_count: 8,
      default_workers: 7,
      specfem2d:
        cuda === null
          ? null
          : {
              source: "installed", folder: "/bin", version: "v8.1.0", commit: "dc4b653", cuda,
              mpi: false, cpml_attenuation_fix: true, build_name: "v8.1.0",
            },
      specfem2d_check: "",
      validated_points_per_wavelength: 5,
      validated_pml_element_count: 4,
    });
    const settings = (absorbing_boundary: Specfem2D["absorbing_boundary"]) => ({ ...drawing.line.specfem2d, absorbing_boundary });
    expect(cpuWarning(settings("c-pml"), machine(true))).toBe(ON_THE_CPU);
    // Stacey's edges or free ones: the GPU's, nothing to warn of.
    expect(cpuWarning(settings("stacey"), machine(true))).toBeUndefined();
    expect(cpuWarning(settings("none"), machine(true))).toBeUndefined();
    // Without CUDA (a CPU build, none found, the machine not yet known): the CPU is all there is.
    expect(cpuWarning(settings("c-pml"), machine(false))).toBeUndefined();
    expect(cpuWarning(settings("c-pml"), machine(null))).toBeUndefined();
    expect(cpuWarning(settings("c-pml"), null)).toBeUndefined();
    expect(ON_THE_CPU).toBe("These runs use the CPU. Only runs without C-PML can use the GPU.");
  });

  it("warns of a line long to run where its cost's check fails, whichever its meshing", () => {
    const found = "About 5.8 h on one core, meshed free-form. The line takes 1 run as long as this shot's. Meshed in rows, about 1.9 h.";
    const grid: Check = { name: "grid", found: "Every cell under the surface has ground.", holds: true };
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

  it("reads a soil by sigpipe's name and its contacts, a part each", () => {
    const sand = { kind: "soil", soil: "sand", coordination_number: 8, non_slipping_fraction: 0.2 } as const;
    expect(described(sand, soilName(sand, [SAND]))).toEqual(["Sand", "N 8"]);
  });

  it("names a soil of its own properties so", () => {
    expect(soilName({ kind: "soil", soil: SOIL_PROPERTIES, coordination_number: 8, non_slipping_fraction: 0.2 }, [SAND])).toBe(
      "own soil",
    );
  });
});
