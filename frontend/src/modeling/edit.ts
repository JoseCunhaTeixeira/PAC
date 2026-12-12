// The drawing's edits, each a new drawing (the one given is never changed), and their history.

import { receiverSpacingM } from "../components/records";
import { POSITION_MARGIN_M, samePosition } from "../kit/numbers";
import {
  type CurveAt,
  type CurveName,
  type Point,
  type ShapeKind,
  curveDepthM,
  receiverDepthsM,
  receiverPositionsM,
  surfaceDepthM,
} from "./model";
import type {
  SchemaAnyShape as Shape,
  SchemaCheck as Check,
  SchemaDrawing as Drawing,
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaLayer as Layer,
  SchemaLineDescription as LineFile,
  SchemaMachine as Machine,
  SchemaMaterial as Material,
  SchemaParFileEntry as ParFileEntry,
  SchemaSectionCurve as SectionCurve,
  SchemaShots as Shots,
  SchemaSpecfem2D as Specfem2D,
} from "../schema";

// Two neighbours along the line are kept this far apart at least (m): a curve's points and the
// receivers go strictly along it.
const GAP_M = 1e-3;
// The steps kept to undo.
const KEPT = 200;
// A new material, elastic: a layer's, and a shape's (an anomaly's); a soil as it begins when chosen.
const LAYER: Material = {
  kind: "elastic",
  shear_velocity_m_per_s: 300,
  compressional_velocity_m_per_s: 600,
  density_kg_per_m3: 1_900,
};
const ANOMALY: Material = {
  kind: "elastic",
  shear_velocity_m_per_s: 120,
  compressional_velocity_m_per_s: 300,
  density_kg_per_m3: 1_700,
};
const SOIL: Material = { kind: "soil", soil: "sand", coordination_number: 9, non_slipping_fraction: 0.3 };
// Shots placed by the line's rule, as the rule begins: one past each end, a receiver spacing out.
const RULE: Shots = {
  every: null,
  between: false,
  end_spacing_count: 1,
  positions_m: null,
  times_s: null,
  depths_m: null,
};
const clamp = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);
const distanceM = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/** `pointM` on the grid's lines where `gridM` (their steps across and down, m) is given, else to a
 * hundredth of a cell: what is drawn keeps the figures its cells give it. */
export function snapped(pointM: Point, drawn: Drawing, gridM: Point | null): Point {
  const [acrossM, downM] = gridM ?? [drawn.cell_m[0] / 100, drawn.cell_m[1] / 100];
  return [on(pointM[0], acrossM), on(pointM[1], downM)];
}

/** `valueM` on the nearest multiple of `stepM`, rid of the binary fractions' noise. */
const on = (valueM: number, stepM: number) => Number((Math.round(valueM / stepM) * stepM).toPrecision(12));
/** `pointM` to a hundredth of a cell. */
const kept = (pointM: Point, drawn: Drawing) => snapped(pointM, drawn, null);
/** A length to a hundredth of the cells' smaller side. */
const lengthKept = (valueM: number, drawn: Drawing) => on(valueM, Math.min(...drawn.cell_m) / 100);

/** `pointM` among `pointsM` (a curve's, x increasing) in order of x, in place of a point at its x. */
function inserted(pointsM: Point[], pointM: Point): Point[] {
  const found = pointsM.filter(([xM]) => !samePosition(xM, pointM[0]));
  const after = found.findIndex(([xM]) => xM > pointM[0]);
  found.splice(after === -1 ? found.length : after, 0, pointM);
  return found;
}

/** The deepest a curve's point lies (m): a cell above the model's bottom, as sigpipe takes it. */
const deepestM = (drawn: Drawing) => drawn.depth_m - drawn.cell_m[1];
/** `pointM` brought into the model, as a curve's points lie: over its span, from its top down to
 * a cell above its bottom. */
const inModel = ([xM, depthM]: Point, drawn: Drawing): Point => [
  clamp(xM, drawn.span_m[0], drawn.span_m[1]),
  clamp(depthM, 0, deepestM(drawn)),
];

/** `toM` as point `point` of a curve's `pointsM` (x increasing) may stand: its x kept between its
 * neighbours', in the model. */
function between(pointsM: Point[], point: number, toM: Point, drawn: Drawing): Point {
  const lowM = point > 0 ? pointsM[point - 1][0] + GAP_M : -Infinity;
  const highM = point < pointsM.length - 1 ? pointsM[point + 1][0] - GAP_M : Infinity;
  return inModel([clamp(toM[0], lowM, highM), toM[1]], drawn);
}

/** `pointsM` moved by `byM` (m along the line and down), none higher than the section's top, each
 * kept to a hundredth of a cell. */
function movedBy(pointsM: Point[], byM: Point, drawn: Drawing): Point[] {
  const downM = Math.max(byM[1], -Math.min(...pointsM.map(([, depthM]) => depthM)));
  return pointsM.map(([xM, depthM]) => kept([xM + byM[0], depthM + downM], drawn));
}

/** `base`, or where a layer or a shape of `drawn` is so named already, the first of `base 2`,
 * `base 3`... that none is. */
export function uniqueName(base: string, drawn: Drawing): string {
  const taken = new Set([...drawn.layers, ...drawn.shapes].map((part) => part.name));
  let name = base;
  for (let n = 2; taken.has(name); n++) name = `${base} ${n}`;
  return name;
}

/** A material of `kind` as it begins in a layer or a shape (`part`): a soil sand, an elastic one
 * a layer's values or an anomaly's. */
export function newMaterial(kind: Material["kind"], part: "layer" | "shape"): Material {
  return kind === "soil" ? SOIL : part === "layer" ? LAYER : ANOMALY;
}

/** The points drawn (`pointsM`: x and depth, m), each kept to a hundredth of a cell and no higher
 * than the section's top. */
const below = (pointsM: Point[], drawn: Drawing): Point[] =>
  pointsM.map(([xM, depthM]) => kept([xM, Math.max(depthM, 0)], drawn));

/** The points drawn as a curve's: each to a hundredth of a cell in the model, one to an x, in
 * order of x. */
function alongTheLine(pointsM: Point[], drawn: Drawing): Point[] {
  const keptM = pointsM.map((pointM) => inModel(kept(pointM, drawn), drawn));
  return [...new Map(keptM.map((pointM) => [pointM[0], pointM])).values()].sort((a, b) => a[0] - b[0]);
}

/** A new curve (an interface, the surface, the water table) through the points drawn (`pointsM`:
 * x and depth, m), in order of x. */
export function newCurve(pointsM: Point[], drawn: Drawing, smooth = false): SectionCurve {
  return { points_m: alongTheLine(pointsM, drawn), smooth };
}

/** A new shape of `kind` from the points drawn (`pointsM`: x and depth, m): an outline through
 * them, a circle from its centre to its edge, an ellipse or a rectangle across the box from one
 * corner to the other; a cell across at least. Named after its kind (uniqueName), an anomaly's
 * values (newMaterial). */
export function newShape(kind: ShapeKind, pointsM: Point[], drawn: Drawing, smooth = false): Shape {
  const name = uniqueName(kind, drawn);
  const leastM = Math.min(...drawn.cell_m);
  switch (kind) {
    case "outline":
      return { kind, name, points_m: below(pointsM, drawn), smooth, material: ANOMALY };
    case "circle":
      return {
        kind,
        name,
        center_m: kept(pointsM[0], drawn),
        radius_m: Math.max(lengthKept(distanceM(pointsM[0], pointsM[1]), drawn), leastM),
        material: ANOMALY,
      };
    case "ellipse":
    case "rectangle": {
      const [[x0M, depth0M], [x1M, depth1M]] = pointsM;
      const centerM = kept([(x0M + x1M) / 2, (depth0M + depth1M) / 2], drawn);
      const [acrossM, downM] = kept(
        [Math.max(Math.abs(x1M - x0M), leastM), Math.max(Math.abs(depth1M - depth0M), leastM)],
        drawn,
      );
      return kind === "ellipse"
        ? { kind, name, center_m: centerM, radii_m: [acrossM / 2, downM / 2], angle_degrees: 0, material: ANOMALY }
        : { kind, name, center_m: centerM, size_m: [acrossM, downM], angle_degrees: 0, material: ANOMALY };
    }
  }
}

/** The curve at `at` in `drawn`: null where the surface or the water table is not drawn. */
function curveOf(drawn: Drawing, at: CurveAt): SectionCurve | null {
  return at.kind === "interface" ? (drawn.interfaces[at.index] ?? null) : (drawn[at.kind] ?? null);
}

/** The drawing with `curve` at `at`. */
function withCurve(drawing: DrawingAndLine, at: CurveAt, curve: SectionCurve): DrawingAndLine {
  return at.kind === "interface"
    ? editDrawing(drawing, { interfaces: drawing.drawing.interfaces.with(at.index, curve) })
    : setCurve(drawing, at.kind, curve);
}

/** The drawing with its curve `name` (the surface or the water table) `curve`: null, none. */
export function setCurve(drawing: DrawingAndLine, name: CurveName, curve: SectionCurve | null): DrawingAndLine {
  return { ...drawing, drawing: { ...drawing.drawing, [name]: curve } };
}

/** The curve at `at` with `changes` (its smoothness or points); where the drawing has none, as it is. */
export function editCurve(drawing: DrawingAndLine, at: CurveAt, changes: Partial<SectionCurve>): DrawingAndLine {
  const curve = curveOf(drawing.drawing, at);
  return curve === null ? drawing : withCurve(drawing, at, { ...curve, ...changes });
}

/** `pointM` added to the curve at `at` in the model, in order of x (in place of a point at its x). */
export function addCurvePoint(drawing: DrawingAndLine, at: CurveAt, pointM: Point): DrawingAndLine {
  const curve = curveOf(drawing.drawing, at);
  if (curve === null) return drawing;
  return editCurve(drawing, at, { points_m: inserted(curve.points_m, inModel(pointM, drawing.drawing)) });
}

/** Point `point` of the curve at `at` moved to `toM`: its x kept between its neighbours', in the
 * model. */
export function moveCurvePoint(drawing: DrawingAndLine, at: CurveAt, point: number, toM: Point): DrawingAndLine {
  const curve = curveOf(drawing.drawing, at);
  if (curve === null) return drawing;
  return editCurve(drawing, at, { points_m: curve.points_m.with(point, between(curve.points_m, point, toM, drawing.drawing)) });
}

/** Point `point` of the curve at `at` removed: a curve keeps one point. */
export function removeCurvePoint(drawing: DrawingAndLine, at: CurveAt, point: number): DrawingAndLine {
  const curve = curveOf(drawing.drawing, at);
  if (curve === null || curve.points_m.length <= 1) return drawing;
  return editCurve(drawing, at, { points_m: curve.points_m.toSpliced(point, 1) });
}

/** The curve at `at` moved whole by `byM` (m along the line and down), as far as its points stay
 * in the model. */
export function moveCurveBy(drawing: DrawingAndLine, at: CurveAt, byM: Point): DrawingAndLine {
  const curve = curveOf(drawing.drawing, at);
  if (curve === null) return drawing;
  const drawn = drawing.drawing;
  const [xsM, depthsM] = [curve.points_m.map(([xM]) => xM), curve.points_m.map(([, depthM]) => depthM)];
  // How far it moves each way: none where it holds more than the model already.
  const within = (wantedM: number, lowM: number, highM: number) => (lowM <= highM ? clamp(wantedM, lowM, highM) : 0);
  const dxM = within(byM[0], drawn.span_m[0] - Math.min(...xsM), drawn.span_m[1] - Math.max(...xsM));
  const dzM = within(byM[1], -Math.min(...depthsM), deepestM(drawn) - Math.max(...depthsM));
  return editCurve(drawing, at, { points_m: curve.points_m.map(([xM, depthM]) => kept([xM + dxM, depthM + dzM], drawn)) });
}

/** Where the surface and each interface of `drawn` lie at `xM` (m down), as sigpipe lays them:
 * each interface no higher than the surface and the one over it; then the section's bottom, or
 * the deepest interface where it lies lower. Layer k lies between the k-th and the next. */
function boundsM(drawn: Drawing, xM: number): number[] {
  const found = [surfaceDepthM(drawn.surface?.points_m ?? null, xM)];
  for (const curve of drawn.interfaces) found.push(Math.max(curveDepthM(curve.points_m, xM), found.at(-1)!));
  found.push(Math.max(drawn.depth_m, found.at(-1)!));
  return found;
}

/** Layer `layer` split by the interface `cut` laid in it, both halves its values: the lower one
 * named after it (uniqueName), or, where the half-space is split, the upper one a new "layer",
 * the half-space kept last. */
function splitBy(drawing: DrawingAndLine, layer: number, cut: SectionCurve): DrawingAndLine {
  const { interfaces, layers } = drawing.drawing;
  const last = layer === layers.length - 1;
  const added: Layer = { name: uniqueName(last ? "layer" : layers[layer].name, drawing.drawing), material: layers[layer].material };
  return editDrawing(drawing, {
    interfaces: interfaces.toSpliced(layer, 0, cut),
    layers: layers.toSpliced(last ? layer : layer + 1, 0, added),
  });
}

/** `curve` added as an interface, and where: above the first interface lying deeper than it at
 * its middle (by more than POSITION_MARGIN_M, each as drawn), else under all; the layer it
 * crosses split in two (splitBy). */
export function addInterface(drawing: DrawingAndLine, curve: SectionCurve): { drawing: DrawingAndLine; index: number } {
  const xsM = curve.points_m.map(([xM]) => xM);
  const xM = (Math.min(...xsM) + Math.max(...xsM)) / 2;
  const depthM = curveDepthM(curve.points_m, xM);
  const { interfaces } = drawing.drawing;
  const deeper = interfaces.findIndex((given) => curveDepthM(given.points_m, xM) > depthM + POSITION_MARGIN_M);
  const index = deeper === -1 ? interfaces.length : deeper;
  return { drawing: splitBy(drawing, index, curve), index };
}

/** Interface `index` removed, the layer under it merged into the one over it, whose values stay:
 * a last layer, the half-space, always stays. */
export function removeInterface(drawing: DrawingAndLine, index: number): DrawingAndLine {
  const { interfaces, layers } = drawing.drawing;
  if (index < 0 || index >= interfaces.length) return drawing;
  return editDrawing(drawing, { interfaces: interfaces.toSpliced(index, 1), layers: layers.toSpliced(index + 1, 1) });
}

/** Layer `layer` split in two (splitBy) where it is thickest, along the line, as its curves'
 * points and every cell's edge across sample it: by an interface at its middle depth there (to a
 * hundredth of a cell), straight across, or where its base rises above that depth, parallel to its
 * base, half that thickness above it (at the model's top at most; sigpipe lays it on the layer's
 * top where it is drawn higher). Shifted, a curve keeps its shape between its points, smooth or
 * straight: the cut never lies under the base. A layer pinched out all along is not split. */
export function splitLayer(drawing: DrawingAndLine, layer: number): DrawingAndLine {
  const drawn = drawing.drawing;
  const [startM, endM, cellM] = [drawn.span_m[0], drawn.span_m[1], drawn.cell_m[0]];
  const xsM = [
    ...Array.from({ length: Math.ceil((endM - startM) / cellM) }, (_, i) => startM + i * cellM),
    endM,
    ...[drawn.surface, ...drawn.interfaces].flatMap((curve) => (curve?.points_m ?? []).map(([xM]) => xM)),
  ]
    .filter((xM) => xM >= startM && xM <= endM)
    .sort((a, b) => a - b);
  const thicknessesM = xsM.map((xM) => {
    const found = boundsM(drawn, xM);
    return [found[layer], found[layer + 1] - found[layer]];
  });
  const [topM, thicknessM] = thicknessesM.reduce((thickest, one) => (one[1] > thickest[1] ? one : thickest));
  if (thicknessM <= POSITION_MARGIN_M) return drawing;
  const middleM = on(topM + thicknessM / 2, drawn.cell_m[1] / 100);
  const base = drawn.interfaces[layer];
  if (base === undefined || base.points_m.every(([, depthM]) => depthM >= middleM))
    return splitBy(drawing, layer, { points_m: [[startM, middleM], [endM, middleM]], smooth: false });
  const halfM = on(thicknessM / 2, drawn.cell_m[1] / 100);
  const cutM = base.points_m.map(([xM, depthM]): Point => [xM, Math.max(Number((depthM - halfM).toPrecision(12)), 0)]);
  return splitBy(drawing, layer, { points_m: cutM, smooth: base.smooth });
}

/** Layer `index` with `changes` (its name, values). */
export function editLayer(drawing: DrawingAndLine, index: number, changes: Partial<Layer>): DrawingAndLine {
  return editDrawing(drawing, { layers: drawing.drawing.layers.with(index, { ...drawing.drawing.layers[index], ...changes }) });
}

function withShape(drawing: DrawingAndLine, index: number, shape: Shape): DrawingAndLine {
  return editDrawing(drawing, { shapes: drawing.drawing.shapes.with(index, shape) });
}

/** `shape` added on top of the others, over every layer. */
export function addShape(drawing: DrawingAndLine, shape: Shape): { drawing: DrawingAndLine; index: number } {
  return { drawing: editDrawing(drawing, { shapes: [shape, ...drawing.drawing.shapes] }), index: 0 };
}

/** Shape `index` with `changes` (its name, values, smoothness, place or size). */
export function editShape(drawing: DrawingAndLine, index: number, changes: Partial<Shape>): DrawingAndLine {
  return withShape(drawing, index, { ...drawing.drawing.shapes[index], ...changes } as Shape);
}

/** Shape `index` removed. */
export function removeShape(drawing: DrawingAndLine, index: number): DrawingAndLine {
  return editDrawing(drawing, { shapes: drawing.drawing.shapes.toSpliced(index, 1) });
}

/** Shape `from` moved to place `to` among the shapes (the first on top). */
export function moveShape(drawing: DrawingAndLine, from: number, to: number): DrawingAndLine {
  const shapes = drawing.drawing.shapes.toSpliced(from, 1);
  return editDrawing(drawing, { shapes: shapes.toSpliced(clamp(to, 0, shapes.length), 0, drawing.drawing.shapes[from]) });
}

/** Shape `index` moved by `byM` (m along the line and down), an outline's points kept no higher
 * than the section's top. */
export function moveShapeBy(drawing: DrawingAndLine, index: number, byM: Point): DrawingAndLine {
  const shape = drawing.drawing.shapes[index];
  if (shape.kind === "outline") return withShape(drawing, index, { ...shape, points_m: movedBy(shape.points_m, byM, drawing.drawing) });
  const centerM = kept([shape.center_m[0] + byM[0], shape.center_m[1] + byM[1]], drawing.drawing);
  return withShape(drawing, index, { ...shape, center_m: centerM });
}

/** Shape `index` (a circle, an ellipse or a rectangle) reshaped by its handle dragged to `toM`:
 * a circle's edge, an ellipse's or a rectangle's corner (turned with it); a cell at least. */
export function reshape(drawing: DrawingAndLine, index: number, toM: Point): DrawingAndLine {
  const shape = drawing.drawing.shapes[index];
  const leastM = Math.min(...drawing.drawing.cell_m) / 2;
  if (shape.kind === "circle") {
    const radiusM = Math.max(lengthKept(distanceM(shape.center_m, toM), drawing.drawing), 2 * leastM);
    return withShape(drawing, index, { ...shape, radius_m: radiusM });
  }
  if (shape.kind === "outline") return drawing;
  const turn = (shape.angle_degrees * Math.PI) / 180;
  const [dxM, dzM] = [toM[0] - shape.center_m[0], toM[1] - shape.center_m[1]];
  const acrossM = Math.max(lengthKept(Math.abs(dxM * Math.cos(turn) + dzM * Math.sin(turn)), drawing.drawing), leastM);
  const downM = Math.max(lengthKept(Math.abs(-dxM * Math.sin(turn) + dzM * Math.cos(turn)), drawing.drawing), leastM);
  return shape.kind === "ellipse"
    ? withShape(drawing, index, { ...shape, radii_m: [acrossM, downM] })
    : withShape(drawing, index, { ...shape, size_m: [2 * acrossM, 2 * downM] });
}

/** `pointM` added to outline `index` (a shape), in the edge it lengthens least. */
export function addOutlinePoint(drawing: DrawingAndLine, index: number, pointM: Point): DrawingAndLine {
  const shape = drawing.drawing.shapes[index];
  if (shape.kind !== "outline") return drawing;
  const atM: Point = [pointM[0], Math.max(pointM[1], 0)];
  const n = shape.points_m.length;
  const detourM = (i: number) => {
    const [a, b] = [shape.points_m[i], shape.points_m[(i + 1) % n]];
    return distanceM(a, atM) + distanceM(atM, b) - distanceM(a, b);
  };
  let edge = 0;
  for (let i = 1; i < n; i++) if (detourM(i) < detourM(edge)) edge = i;
  return withShape(drawing, index, { ...shape, points_m: shape.points_m.toSpliced(edge + 1, 0, atM) });
}

/** Point `point` of outline `index` moved to `toM`, no higher than the section's top, and not
 * onto either neighbour (within POSITION_MARGIN_M). */
export function moveOutlinePoint(drawing: DrawingAndLine, index: number, point: number, toM: Point): DrawingAndLine {
  const shape = drawing.drawing.shapes[index];
  if (shape.kind !== "outline") return drawing;
  const atM: Point = [toM[0], Math.max(toM[1], 0)];
  const n = shape.points_m.length;
  const neighboursM = [shape.points_m[(point + n - 1) % n], shape.points_m[(point + 1) % n]];
  if (neighboursM.some((neighbourM) => distanceM(neighbourM, atM) <= POSITION_MARGIN_M)) return drawing;
  return withShape(drawing, index, { ...shape, points_m: shape.points_m.with(point, atM) });
}

/** Point `point` of outline `index` removed: an outline keeps three. */
export function removeOutlinePoint(drawing: DrawingAndLine, index: number, point: number): DrawingAndLine {
  const shape = drawing.drawing.shapes[index];
  if (shape.kind !== "outline" || shape.points_m.length <= 3) return drawing;
  return withShape(drawing, index, { ...shape, points_m: shape.points_m.toSpliced(point, 1) });
}

/** The section's frame changed (its span, depth or cells). */
export function editDrawing(drawing: DrawingAndLine, changes: Partial<Drawing>): DrawingAndLine {
  return { ...drawing, drawing: { ...drawing.drawing, ...changes } };
}

/** The line with `changes` (its settings, each whole). */
export function editLine(drawing: DrawingAndLine, changes: Partial<LineFile>): DrawingAndLine {
  return { ...drawing, line: { ...drawing.line, ...changes } };
}

/** The line with the ground's quality factor `qualityFactor` (null: an elastic line, which takes
 * no bulk one: it is the attenuation's). */
export function withQualityFactor(drawing: DrawingAndLine, qualityFactor: number | null): DrawingAndLine {
  const { specfem2d } = drawing.line;
  return editLine(drawing, {
    quality_factor: qualityFactor,
    specfem2d: qualityFactor === null ? { ...specfem2d, bulk_quality_factor: null } : specfem2d,
  });
}

/** SPECFEM2D's settings meshed in `geometry`: an axisymmetric run's source a vertical force, its
 * mesh free-form and its edges C-PML or free (Stacey's turned C-PML), the only ones it takes. */
export function withGeometry(settings: Specfem2D, geometry: Specfem2D["geometry"]): Specfem2D {
  if (geometry !== "axisymmetric") return { ...settings, geometry };
  const absorbing = settings.absorbing_boundary === "stacey" ? "c-pml" : settings.absorbing_boundary;
  return { ...settings, geometry, source_type: "vertical", absorbing_boundary: absorbing, meshing: "free" };
}

/** What a run sent to the CPU is warned with: a CUDA build of SPECFEM2D (v8.1.0) runs on its GPU
 * only plane-strain runs without C-PML. */
export const ON_THE_CPU =
  "These runs use the CPU: the GPU runs only plane strain without C-PML.";

/** The caution `settings` call for on `machine`, at each choice that sends the runs to the CPU
 * (an axisymmetric geometry, C-PML's edges), where its SPECFEM2D is a CUDA build; none
 * otherwise. */
export function cpuWarnings(
  settings: Specfem2D,
  machine: Machine | null,
): Partial<Record<"geometry" | "absorbing_boundary", string>> {
  if (!machine?.specfem2d?.cuda) return {};
  return {
    ...(settings.geometry === "axisymmetric" && { geometry: ON_THE_CPU }),
    ...(settings.absorbing_boundary === "c-pml" && { absorbing_boundary: ON_THE_CPU }),
  };
}

/** The caution a line long to run calls for, at its meshing: the found text of sigpipe's check of
 * its cost (named "line cost", told meshed either way) where it fails; none where it holds, or
 * the drawing is not checked as it is. */
export function lineCostWarning(checks: Check[] | null): string | undefined {
  const cost = checks?.find((check) => check.name === "line cost");
  return cost && !cost.holds ? `Long to run\n${cost.found}` : undefined;
}

/** A Par_file value as typed: true or false (as Fortran's too), a number, else the words given. */
export function parValue(text: string): ParFileEntry[1] {
  const value = text.trim();
  if (["true", ".true."].includes(value.toLowerCase())) return true;
  if (["false", ".false."].includes(value.toLowerCase())) return false;
  return /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(value) ? Number(value) : value;
}

/** A Par_file value as it is typed. */
export const parText = (value: ParFileEntry[1]): string => String(value);

/** The depths (m) as the line holds them: none where all stand on the surface. */
const held = (depthsM: number[]) => (depthsM.every((depthM) => samePosition(depthM, 0)) ? null : depthsM);
/** Where `xM` goes among `positionsM` (in order): after those at its x. */
const placeOf = (positionsM: number[], xM: number) => positionsM.filter((placedM) => placedM <= xM).length;

/** The line's receivers at `positionsM`, each at its depth (`depthsM`, m below the surface): none
 * (null) where none is left. */
function withReceivers(drawing: DrawingAndLine, positionsM: number[], depthsM: number[]): DrawingAndLine {
  return editLine(drawing, {
    receivers: positionsM.length
      ? { positions_m: positionsM, count: positionsM.length, spacing_m: receiverSpacingM(positionsM), depths_m: held(depthsM) }
      : null,
  });
}

/** `count` receivers in a row from `firstM` (m) at `spacingM` (m), on the surface: the line's own
 * row from 0. */
export function placeRow(drawing: DrawingAndLine, firstM: number, spacingM: number, count: number): DrawingAndLine {
  if (samePosition(firstM, 0))
    return editLine(drawing, { receivers: { positions_m: null, count, spacing_m: spacingM, depths_m: null } });
  return withReceivers(
    drawing,
    Array.from({ length: count }, (_, i) => firstM + i * spacingM),
    Array.from({ length: count }, () => 0),
  );
}

/** A receiver added at `xM` on the surface, among the others in order (none where one is there):
 * the line's first too, which sigpipe refuses until a second is placed. */
export function addReceiver(drawing: DrawingAndLine, xM: number): DrawingAndLine {
  const { receivers } = drawing.line;
  const positionsM = receiverPositionsM(receivers);
  if (positionsM.some((placedM) => samePosition(placedM, xM))) return drawing;
  const place = placeOf(positionsM, xM);
  return withReceivers(drawing, positionsM.toSpliced(place, 0, xM), receiverDepthsM(receivers).toSpliced(place, 0, 0));
}

/** Receiver `index` moved to `xM`, kept between its neighbours, and `depthM` (m) below the surface;
 * where it stays at its x, the receivers as they are given (a row kept). */
export function moveReceiver(drawing: DrawingAndLine, index: number, xM: number, depthM: number): DrawingAndLine {
  const { receivers } = drawing.line;
  if (receivers === null) return drawing;
  const positionsM = receiverPositionsM(receivers);
  const lowM = index > 0 ? positionsM[index - 1] + GAP_M : -Infinity;
  const highM = index < positionsM.length - 1 ? positionsM[index + 1] - GAP_M : Infinity;
  const toM = clamp(xM, lowM, highM);
  const depthsM = receiverDepthsM(receivers).with(index, depthM);
  return samePosition(toM, positionsM[index])
    ? editLine(drawing, { receivers: { ...receivers, depths_m: held(depthsM) } })
    : withReceivers(drawing, positionsM.with(index, toM), depthsM);
}

/** Receiver `index` removed: the last one too, the line then without receivers. */
export function removeReceiver(drawing: DrawingAndLine, index: number): DrawingAndLine {
  const { receivers } = drawing.line;
  const positionsM = receiverPositionsM(receivers);
  return withReceivers(drawing, positionsM.toSpliced(index, 1), receiverDepthsM(receivers).toSpliced(index, 1));
}

/** The line's shots at `positionsM`, each at its depth (`depthsM`, m below the surface): the shots
 * given from now on, no rule (a rule's take no depth), at the trigger error the noise draws. */
function withShots(drawing: DrawingAndLine, positionsM: number[], depthsM: number[]): DrawingAndLine {
  return editLine(drawing, {
    shots: {
      every: null,
      between: false,
      end_spacing_count: null,
      positions_m: positionsM,
      times_s: null,
      depths_m: held(depthsM),
    },
  });
}

/** The shots placed by hand from now on, where they stand (`shotPositionsM` and `shotDepthsM`, as
 * the server places a rule's). */
export const shotsByHand = (drawing: DrawingAndLine, shotPositionsM: number[], shotDepthsM: number[]): DrawingAndLine =>
  withShots(drawing, shotPositionsM, shotDepthsM);

/** The shots placed by the line's rule, as it begins (one past each end, a spacing out), the
 * first chosen. */
export const shotsByRule = (drawing: DrawingAndLine): DrawingAndLine => ({ ...editLine(drawing, { shots: RULE }), shot: 0 });

/** The line's rule with `changes`: its shots others, the first chosen. */
export function editShotRule(
  drawing: DrawingAndLine,
  changes: Partial<Pick<Shots, "every" | "between" | "end_spacing_count">>,
): DrawingAndLine {
  return { ...editLine(drawing, { shots: { ...drawing.line.shots, ...changes } }), shot: 0 };
}

/** A shot placed at `xM` on the surface among the line's shots (at `shotPositionsM` and
 * `shotDepthsM`, as the server places them), in order: the shot chosen kept, the first chosen. */
export function addShot(drawing: DrawingAndLine, xM: number, shotPositionsM: number[], shotDepthsM: number[]): DrawingAndLine {
  const place = placeOf(shotPositionsM, xM);
  const shot = shotPositionsM.length && place <= drawing.shot ? drawing.shot + 1 : drawing.shot;
  return { ...withShots(drawing, shotPositionsM.toSpliced(place, 0, xM), shotDepthsM.toSpliced(place, 0, 0)), shot };
}

/** Shot `index` of the line's (at `shotPositionsM` and `shotDepthsM`) moved to `xM`, kept between
 * its neighbours, and `depthM` (m) below the surface: the shots placed, a rule's too (it can
 * place none underground); where it stays, the drawing as it is. */
export function moveShot(
  drawing: DrawingAndLine,
  index: number,
  xM: number,
  depthM: number,
  shotPositionsM: number[],
  shotDepthsM: number[],
): DrawingAndLine {
  const toM = clamp(
    xM,
    index > 0 ? shotPositionsM[index - 1] : -Infinity,
    index < shotPositionsM.length - 1 ? shotPositionsM[index + 1] : Infinity,
  );
  if (samePosition(toM, shotPositionsM[index]) && samePosition(depthM, shotDepthsM[index])) return drawing;
  return withShots(drawing, shotPositionsM.with(index, toM), shotDepthsM.with(index, depthM));
}

/** Shot `index` of the line's (at `shotPositionsM` and `shotDepthsM`) removed, the last one too:
 * the shot chosen kept, or where it is the one removed, the one in its place (the last one
 * before it where it was last). */
export function removeShot(drawing: DrawingAndLine, index: number, shotPositionsM: number[], shotDepthsM: number[]): DrawingAndLine {
  const shot = index < drawing.shot ? drawing.shot - 1 : Math.min(drawing.shot, Math.max(shotPositionsM.length - 2, 0));
  return { ...withShots(drawing, shotPositionsM.toSpliced(index, 1), shotDepthsM.toSpliced(index, 1)), shot };
}

/** The depth (m below the surface) of a receiver or a shot dragged `byM` (m) down from `fromM`
 * (its depth when the drag began): on the surface where that is above it or within `nearM` (m)
 * of it, else whole steps of the grid's down where `gridM` (its steps across and down, m) is
 * given, else to a hundredth of a cell down. */
export function draggedDepthM(fromM: number, byM: number, nearM: number, drawn: Drawing, gridM: Point | null): number {
  const depthM = fromM + byM;
  return depthM <= nearM ? 0 : on(depthM, gridM?.[1] ?? drawn.cell_m[1] / 100);
}

/** What can be undone and redone around the drawing now. */
export interface History<T> {
  past: T[];
  present: T;
  future: T[];
}

export const begin = <T>(present: T): History<T> => ({ past: [], present, future: [] });

/** `next` as a step of its own (what was undone is dropped). */
export function record<T>(history: History<T>, next: T): History<T> {
  if (next === history.present) return history;
  return { past: [...history.past, history.present].slice(-KEPT), present: next, future: [] };
}

/** `next` in place of the present, in its step (a drag goes on). */
export const amend = <T>(history: History<T>, next: T): History<T> => ({ ...history, present: next });

export function undo<T>(history: History<T>): History<T> {
  if (!history.past.length) return history;
  return {
    past: history.past.slice(0, -1),
    present: history.past[history.past.length - 1],
    future: [history.present, ...history.future],
  };
}

export function redo<T>(history: History<T>): History<T> {
  if (!history.future.length) return history;
  return { past: [...history.past, history.present], present: history.future[0], future: history.future.slice(1) };
}
