// The drawing's edits, each a new drawing (the one given is never changed), and their history.

import { receiverSpacingM } from "../components/records";
import { POSITION_MARGIN_M, samePosition } from "../kit/numbers";
import {
  type CurveName,
  type Kind,
  type Point,
  baseDepthM,
  receiverDepthsM,
  receiverPositionsM,
} from "./model";
import type {
  SchemaAnyRegion as Region,
  SchemaSectionCurve as SectionCurve,
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaLineDescription as LineFile,
  SchemaCheck as Check,
  SchemaMachine as Machine,
  SchemaMaterial as Material,
  SchemaParFileEntry as ParFileEntry,
  SchemaDrawing as Drawing,
  SchemaSpecfem2D as Specfem2D,
} from "../schema";

// Two neighbours along the line are kept this far apart at least (m): a layer's points and the
// receivers go strictly along it.
const GAP_M = 1e-3;
// The steps kept to undo.
const KEPT = 200;
// A new region's material, elastic: a layer's, and an anomaly's; a soil as it begins when chosen.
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
const clamp = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);
const distanceM = (a: Point, b: Point) => Math.hypot(a[0] - b[0], a[1] - b[1]);

function withRegion(drawing: DrawingAndLine, index: number, region: Region): DrawingAndLine {
  const regions = drawing.drawing.regions.map((given, i) => (i === index ? region : given));
  return { ...drawing, drawing: { ...drawing.drawing, regions } };
}

/** `pointM` on the section's cells when `snap`, else to a hundredth of a cell: what is drawn
 * keeps the figures its cells give it. */
export function snapped(pointM: Point, drawn: Drawing, snap: boolean): Point {
  const [acrossM, downM] = drawn.cell_m;
  const share = snap ? 1 : 100;
  return [on(pointM[0], acrossM / share), on(pointM[1], downM / share)];
}

/** `valueM` on the nearest multiple of `stepM`, rid of the binary fractions' noise. */
const on = (valueM: number, stepM: number) => Number((Math.round(valueM / stepM) * stepM).toPrecision(12));
/** `pointM` to a hundredth of a cell. */
const kept = (pointM: Point, drawn: Drawing) => snapped(pointM, drawn, false);
/** A length to a hundredth of the cells' smaller side. */
const lengthKept = (valueM: number, drawn: Drawing) => on(valueM, Math.min(...drawn.cell_m) / 100);

/** `pointM` among `pointsM` (a base's or a curve's, x increasing) in order of x, in place of a
 * point at its x. */
function inserted(pointsM: Point[], pointM: Point): Point[] {
  const found = pointsM.filter(([xM]) => !samePosition(xM, pointM[0]));
  const after = found.findIndex(([xM]) => xM > pointM[0]);
  found.splice(after === -1 ? found.length : after, 0, pointM);
  return found;
}

/** `toM` as point `point` of `pointsM` (x increasing) may stand: its x kept between its
 * neighbours', the section's top its highest. */
function between(pointsM: Point[], point: number, toM: Point): Point {
  const lowM = point > 0 ? pointsM[point - 1][0] + GAP_M : -Infinity;
  const highM = point < pointsM.length - 1 ? pointsM[point + 1][0] - GAP_M : Infinity;
  return [clamp(toM[0], lowM, highM), Math.max(toM[1], 0)];
}

/** `pointM` added to region `index`: a layer's in order of x (in place of a point at its x), an
 * outline's in the edge it lengthens least. Other regions have no points. */
export function addPoint(drawing: DrawingAndLine, index: number, pointM: Point): DrawingAndLine {
  const region = drawing.drawing.regions[index];
  const atM: Point = [pointM[0], Math.max(pointM[1], 0)];
  if (region.kind === "layer") {
    return withRegion(drawing, index, { ...region, points_m: inserted(region.points_m, atM) });
  }
  if (region.kind === "body") {
    const n = region.points_m.length;
    const detourM = (i: number) => {
      const [a, b] = [region.points_m[i], region.points_m[(i + 1) % n]];
      return distanceM(a, atM) + distanceM(atM, b) - distanceM(a, b);
    };
    let edge = 0;
    for (let i = 1; i < n; i++) if (detourM(i) < detourM(edge)) edge = i;
    const pointsM = [...region.points_m];
    pointsM.splice(edge + 1, 0, atM);
    return withRegion(drawing, index, { ...region, points_m: pointsM });
  }
  return drawing;
}

/** Point `point` of region `index` moved to `toM`, no higher than the section's top: a layer's
 * kept between its neighbours' x; an outline's not onto either neighbour (within
 * POSITION_MARGIN_M). */
export function movePoint(drawing: DrawingAndLine, index: number, point: number, toM: Point): DrawingAndLine {
  const region = drawing.drawing.regions[index];
  if (region.kind !== "layer" && region.kind !== "body") return drawing;
  const pointsM = [...region.points_m];
  const atM: Point = region.kind === "layer" ? between(pointsM, point, toM) : [toM[0], Math.max(toM[1], 0)];
  if (region.kind === "body") {
    const n = pointsM.length;
    const neighboursM = [pointsM[(point + n - 1) % n], pointsM[(point + 1) % n]];
    if (neighboursM.some((neighbourM) => distanceM(neighbourM, atM) <= POSITION_MARGIN_M)) return drawing;
  }
  pointsM[point] = atM;
  return withRegion(drawing, index, { ...region, points_m: pointsM });
}

/** Point `point` of region `index` removed: a layer keeps one point, an outline three. */
export function removePoint(drawing: DrawingAndLine, index: number, point: number): DrawingAndLine {
  const region = drawing.drawing.regions[index];
  if (region.kind !== "layer" && region.kind !== "body") return drawing;
  if (region.points_m.length <= (region.kind === "layer" ? 1 : 3)) return drawing;
  return withRegion(drawing, index, { ...region, points_m: region.points_m.filter((_, i) => i !== point) });
}

/** The drawing with its curve `name` (the surface or the water table) `curve`: null, none. */
export function setCurve(drawing: DrawingAndLine, name: CurveName, curve: SectionCurve | null): DrawingAndLine {
  return { ...drawing, drawing: { ...drawing.drawing, [name]: curve } };
}

/** The curve `name` with `changes` (its smoothness or points); where the drawing has none, as it is. */
export function editCurve(drawing: DrawingAndLine, name: CurveName, changes: Partial<SectionCurve>): DrawingAndLine {
  const curve = drawing.drawing[name];
  return curve == null ? drawing : setCurve(drawing, name, { ...curve, ...changes });
}

/** `pointM` added to the curve `name`, in order of x (in place of a point at its x). */
export function addCurvePoint(drawing: DrawingAndLine, name: CurveName, pointM: Point): DrawingAndLine {
  const curve = drawing.drawing[name];
  if (curve == null) return drawing;
  return editCurve(drawing, name, { points_m: inserted(curve.points_m, [pointM[0], Math.max(pointM[1], 0)]) });
}

/** Point `point` of the curve `name` moved to `toM`: its x kept between its neighbours', no
 * higher than the section's top. */
export function moveCurvePoint(drawing: DrawingAndLine, name: CurveName, point: number, toM: Point): DrawingAndLine {
  const curve = drawing.drawing[name];
  if (curve == null) return drawing;
  const pointsM = [...curve.points_m];
  pointsM[point] = between(pointsM, point, toM);
  return editCurve(drawing, name, { points_m: pointsM });
}

/** Point `point` of the curve `name` removed: a curve keeps one point. */
export function removeCurvePoint(drawing: DrawingAndLine, name: CurveName, point: number): DrawingAndLine {
  const curve = drawing.drawing[name];
  if (curve == null || curve.points_m.length <= 1) return drawing;
  return editCurve(drawing, name, { points_m: curve.points_m.filter((_, i) => i !== point) });
}

/** A material of `kind` as it begins for a region of kind `region`: a soil sand, an elastic one a
 * layer's values or an anomaly's. */
export function newMaterial(kind: Material["kind"], region: Kind): Material {
  return kind === "soil" ? SOIL : region === "layer" ? LAYER : ANOMALY;
}

/** The points drawn (`pointsM`: x and depth, m), each kept to a hundredth of a cell and no higher
 * than the section's top. */
const below = (pointsM: Point[], drawn: Drawing): Point[] =>
  pointsM.map(([xM, depthM]) => kept([xM, Math.max(depthM, 0)], drawn));

/** The points drawn as a base's or a curve's: `below` the top, one to an x, in order of x. */
function alongTheLine(pointsM: Point[], drawn: Drawing): Point[] {
  const belowM = below(pointsM, drawn);
  return [...new Map(belowM.map((pointM) => [pointM[0], pointM])).values()].sort((a, b) => a[0] - b[0]);
}

/** A new region of `kind` from the points drawn (`pointsM`: x and depth, m): a layer's base or an
 * outline through them (a layer's in order of x), a circle from its centre to its edge, an
 * ellipse or a rectangle across the box from one corner to the other; a cell across at least.
 * Named after its kind (numbered past the first), elastic (newMaterial). */
export function newRegion(kind: Kind, pointsM: Point[], drawn: Drawing, smooth = false): Region {
  const taken = new Set(drawn.regions.map((region) => region.name));
  let name: string = kind;
  for (let n = 2; taken.has(name); n++) name = `${kind} ${n}`;
  const leastM = Math.min(...drawn.cell_m);
  switch (kind) {
    case "layer":
      return { kind, name, points_m: alongTheLine(pointsM, drawn), smooth, material: LAYER };
    case "body":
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

/** A new curve (the surface, the water table) through the points drawn (`pointsM`: x and depth,
 * m), in order of x. */
export function newCurve(pointsM: Point[], drawn: Drawing, smooth = false): SectionCurve {
  return { points_m: alongTheLine(pointsM, drawn), smooth };
}

/** `region` added to the drawing, and where: a layer above the first layer deeper than it where
 * it is drawn (by more than POSITION_MARGIN_M), any other region on top of all. */
export function addRegion(drawing: DrawingAndLine, region: Region): { drawing: DrawingAndLine; index: number } {
  const regions = drawing.drawing.regions;
  let index = 0;
  if (region.kind === "layer") {
    const xsM = region.points_m.map(([xM]) => xM);
    const xM = (Math.min(...xsM) + Math.max(...xsM)) / 2;
    const depthM = baseDepthM(region.points_m, xM);
    index = regions.findIndex((given) => given.kind === "layer" && baseDepthM(given.points_m, xM) > depthM + POSITION_MARGIN_M);
    if (index === -1) index = regions.length;
  }
  const added = [...regions.slice(0, index), region, ...regions.slice(index)];
  return { drawing: { ...drawing, drawing: { ...drawing.drawing, regions: added } }, index };
}

/** Region `index` moved by `byM` (m along the line and down), a layer's or an outline's points
 * kept no higher than the section's top. */
export function moveBy(drawing: DrawingAndLine, index: number, byM: Point): DrawingAndLine {
  const region = drawing.drawing.regions[index];
  const [dxM, dzM] = byM;
  if (region.kind === "layer" || region.kind === "body") {
    const downM = Math.max(dzM, -Math.min(...region.points_m.map(([, depthM]) => depthM)));
    const pointsM = region.points_m.map(([xM, depthM]) => kept([xM + dxM, depthM + downM], drawing.drawing));
    return withRegion(drawing, index, { ...region, points_m: pointsM });
  }
  return withRegion(drawing, index, {
    ...region,
    center_m: kept([region.center_m[0] + dxM, region.center_m[1] + dzM], drawing.drawing),
  });
}

/** Region `index` (a circle, an ellipse or a rectangle) reshaped by its handle dragged to `toM`:
 * a circle's edge, an ellipse's or a rectangle's corner (turned with it); a cell at least. */
export function reshape(drawing: DrawingAndLine, index: number, toM: Point): DrawingAndLine {
  const region = drawing.drawing.regions[index];
  const leastM = Math.min(...drawing.drawing.cell_m) / 2;
  if (region.kind === "circle") {
    const radiusM = Math.max(lengthKept(distanceM(region.center_m, toM), drawing.drawing), 2 * leastM);
    return withRegion(drawing, index, { ...region, radius_m: radiusM });
  }
  if (region.kind !== "ellipse" && region.kind !== "rectangle") return drawing;
  const turn = (region.angle_degrees * Math.PI) / 180;
  const [dxM, dzM] = [toM[0] - region.center_m[0], toM[1] - region.center_m[1]];
  const acrossM = Math.max(lengthKept(Math.abs(dxM * Math.cos(turn) + dzM * Math.sin(turn)), drawing.drawing), leastM);
  const downM = Math.max(lengthKept(Math.abs(-dxM * Math.sin(turn) + dzM * Math.cos(turn)), drawing.drawing), leastM);
  return region.kind === "ellipse"
    ? withRegion(drawing, index, { ...region, radii_m: [acrossM, downM] })
    : withRegion(drawing, index, { ...region, size_m: [2 * acrossM, 2 * downM] });
}

/** Region `index` with `changes` (its name, values, smoothness, place or size). */
export function editRegion(drawing: DrawingAndLine, index: number, changes: Partial<Region>): DrawingAndLine {
  return withRegion(drawing, index, { ...drawing.drawing.regions[index], ...changes } as Region);
}

/** Region `index` removed. */
export function removeRegion(drawing: DrawingAndLine, index: number): DrawingAndLine {
  const regions = drawing.drawing.regions.filter((_, i) => i !== index);
  return { ...drawing, drawing: { ...drawing.drawing, regions } };
}

/** Region `from` moved to place `to` in the order (the first on top). */
export function reorder(drawing: DrawingAndLine, from: number, to: number): DrawingAndLine {
  const regions = [...drawing.drawing.regions];
  const [region] = regions.splice(from, 1);
  regions.splice(clamp(to, 0, regions.length), 0, region);
  return { ...drawing, drawing: { ...drawing.drawing, regions } };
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
 * boundaries C-PML and its mesh free-form, the only ones it takes. */
export function withGeometry(settings: Specfem2D, geometry: Specfem2D["geometry"]): Specfem2D {
  return geometry === "axisymmetric"
    ? { ...settings, geometry, source_type: "vertical", absorbing_boundary: "c-pml", meshing: "free" }
    : { ...settings, geometry };
}

/** What a run sent to the CPU is warned with: a CUDA build of SPECFEM2D (v8.1.0) runs on its GPU
 * only plane-strain runs with Stacey's boundaries. */
export const ON_THE_CPU =
  "These runs go on the CPU: SPECFEM2D's GPU runs only plane-strain runs with Stacey's boundaries.";

/** The caution `settings` call for on `machine`, at each choice that sends the runs to the CPU
 * (an axisymmetric geometry, C-PML's boundaries), where its SPECFEM2D is a CUDA build; none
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

function withReceivers(drawing: DrawingAndLine, positionsM: number[], depthsM: number[]): DrawingAndLine {
  return editLine(drawing, {
    receivers: {
      positions_m: positionsM,
      count: positionsM.length,
      spacing_m: receiverSpacingM(positionsM),
      depths_m: held(depthsM),
    },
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

/** A receiver added at `xM` on the surface, among the others in order (none where one is there). */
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
  const positionsM = receiverPositionsM(receivers);
  const lowM = index > 0 ? positionsM[index - 1] + GAP_M : -Infinity;
  const highM = index < positionsM.length - 1 ? positionsM[index + 1] - GAP_M : Infinity;
  const toM = clamp(xM, lowM, highM);
  const depthsM = receiverDepthsM(receivers).with(index, depthM);
  return samePosition(toM, positionsM[index])
    ? editLine(drawing, { receivers: { ...receivers, depths_m: held(depthsM) } })
    : withReceivers(drawing, positionsM.with(index, toM), depthsM);
}

/** Receiver `index` removed: a line keeps two. */
export function removeReceiver(drawing: DrawingAndLine, index: number): DrawingAndLine {
  const { receivers } = drawing.line;
  const positionsM = receiverPositionsM(receivers);
  if (positionsM.length <= 2) return drawing;
  return withReceivers(drawing, positionsM.toSpliced(index, 1), receiverDepthsM(receivers).toSpliced(index, 1));
}

/** The line's shots at `positionsM`, each at its depth (`depthsM`, m below the surface): the shots
 * given from now on (a rule's take no depth), at the trigger error the noise draws. */
function withShots(drawing: DrawingAndLine, positionsM: number[], depthsM: number[]): DrawingAndLine {
  return editLine(drawing, {
    shots: { ...drawing.line.shots, every: null, positions_m: positionsM, times_s: null, depths_m: held(depthsM) },
  });
}

/** A shot placed at `xM` on the surface among the line's shots (at `shotPositionsM` and
 * `shotDepthsM`, as the server places them), in order. */
export function addShot(drawing: DrawingAndLine, xM: number, shotPositionsM: number[], shotDepthsM: number[]): DrawingAndLine {
  const place = placeOf(shotPositionsM, xM);
  return withShots(drawing, shotPositionsM.toSpliced(place, 0, xM), shotDepthsM.toSpliced(place, 0, 0));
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

/** Shot `index` of the line's (at `shotPositionsM` and `shotDepthsM`) removed: a line keeps one. */
export function removeShot(drawing: DrawingAndLine, index: number, shotPositionsM: number[], shotDepthsM: number[]): DrawingAndLine {
  return shotPositionsM.length <= 1
    ? drawing
    : withShots(drawing, shotPositionsM.toSpliced(index, 1), shotDepthsM.toSpliced(index, 1));
}

/** The depth (m below the surface) of a receiver or a shot dragged `byM` (m) down from `fromM`
 * (its depth when the drag began): on the surface where that is above it or within `nearM` (m)
 * of it, else to a hundredth of a cell down (on the cells where `snap`). */
export function draggedDepthM(fromM: number, byM: number, nearM: number, drawn: Drawing, snap: boolean): number {
  const depthM = fromM + byM;
  return depthM <= nearM ? 0 : on(depthM, drawn.cell_m[1] / (snap ? 1 : 100));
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
