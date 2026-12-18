// The drawing and what the server answers, as PAC's modeling routes send and take them
// (pac.api.routers.modeling), each field named as the server names it, its unit in it: x along
// the line and depth down from the section's top, in metres (a made line's receivers and shots
// their depth below the surface where each stands, as sigpipe made them; a drawing's on it).

import { POSITION_MARGIN_M } from "../kit/numbers";
import { capitalized, type Readout } from "../kit/tips";
import type {
  SchemaAnyShape as Shape,
  SchemaAnyWavelet as Wavelet,
  SchemaDrawing as Drawing,
  SchemaMaterial as Material,
  SchemaPreview as Preview,
  SchemaReceivers as Receivers,
  SchemaInterface as Interface,
  SchemaShotDomain as ShotDomain,
  SchemaSoil as Soil,
  SchemaSoilChoice as SoilChoice,
  SchemaSpecfem2D as Specfem2D,
  SchemaWaterTablePiece as WaterTablePiece,
} from "../schema";

export type Point = [number, number];

/** `material` as a plot reads it: "Vs 300 m/s", or its soil's name (`soil`, sigpipe's) and its
 * N: "Sand", "N 9". */
export function described(material: Material, soil: string | null): Readout {
  return material.kind === "elastic"
    ? [`Vs ${material.shear_velocity_m_per_s} m/s`]
    : [capitalized(soil ?? ""), `N ${material.coordination_number}`];
}

/** The colour of the soil the part `name` (a layer's or a shape's) is, sigpipe's (`section`'s
 * soil_names and soil_colors, as the server answers them for the drawing); null where it is none,
 * or not named yet (`section`: null). */
export function soilColor(section: Pick<Preview, "soil_names" | "soil_colors"> | null, name: string): string | null {
  const soil = section?.soil_names[name];
  return soil === undefined ? null : (section?.soil_colors[soil] ?? null);
}

/** A soil's name: its type's, as sigpipe names it (`soils`, GET /modeling/soils; its type while
 * they load), or "own soil" for a soil of its own properties. */
export function soilName(soil: Soil, soils: readonly SoilChoice[] | null): string {
  if (typeof soil.soil !== "string") return "own soil";
  return soils?.find((one) => one.type === soil.soil)?.name ?? soil.soil;
}

/** The drawing's fields that frame the model: its span and its depth. */
export const MODEL_FIELDS = ["span_m", "depth_m"] as const;

export type ShapeKind = Shape["kind"];

/** The section's two interfaces of their own, by the name of their field in its drawing. */
export type InterfaceName = "surface" | "water_table";

/** An interface of the drawing whose points are edited: the surface, the water table, or one between
 * two layers (`index`: its place, the shallowest first). */
export type InterfaceAt = { kind: InterfaceName } | { kind: "interface"; index: number };

export type WaveletKind = Wavelet["kind"];

/** A receiver's x along the line (m), each: those placed, or a row from 0 at the spacing; none
 * where the line has none yet (null). */
export function receiverPositionsM(receivers: Receivers | null): number[] {
  if (receivers === null) return [];
  return receivers.positions_m ?? Array.from({ length: receivers.count ?? 0 }, (_, i) => i * (receivers.spacing_m ?? 0));
}

/** The depth (m) at `xM` of the interface through `pointsM` (x increasing; a layer's base, the
 * surface): straight between its points, flat past its ends. Its segment found by halves: the
 * first point at or past `xM`, the one before it. */
export function interfaceDepthM(pointsM: number[][], xM: number): number {
  if (xM <= pointsM[0][0]) return pointsM[0][1];
  let [low, high] = [1, pointsM.length];
  while (low < high) {
    const middle = (low + high) >> 1;
    if (pointsM[middle][0] < xM) low = middle + 1;
    else high = middle;
  }
  if (low === pointsM.length) return pointsM[pointsM.length - 1][1];
  const [x0M, depth0M] = pointsM[low - 1];
  const [x1M, depth1M] = pointsM[low];
  return depth0M + ((xM - x0M) * (depth1M - depth0M)) / (x1M - x0M);
}

/** The surface's depth (m) at `xM`, as drawn (`surfaceM`; null: none, the section's top). */
export const surfaceDepthM = (surfaceM: number[][] | null, xM: number) =>
  surfaceM === null ? 0 : interfaceDepthM(surfaceM, xM);

/** Where what stands `depthM` (m) below the surface at `xM` is, as the section draws it: its
 * depth below the section's top (m; its elevation minus that), the surface as drawn (`surfaceM`;
 * null: none, the section's top) then `depthM` down. */
export const standingDepthM = (surfaceM: number[][] | null, xM: number, depthM: number) =>
  surfaceDepthM(surfaceM, xM) + depthM;

/** An interface as drawn (`interfaceM`, x increasing: a layer's base, the surface; null: none, the
 * section's top) from `fromM` to `toM` (m along the line, either way): its depth at both and its
 * points between. */
export function interfaceFromM(interfaceM: number[][] | null, fromM: number, toM: number): number[][] {
  const [lowM, highM] = [Math.min(fromM, toM), Math.max(fromM, toM)];
  const pointsM = [
    [lowM, surfaceDepthM(interfaceM, lowM)],
    ...(interfaceM ?? []).filter(([xM]) => xM > lowM && xM < highM),
    [highM, surfaceDepthM(interfaceM, highM)],
  ];
  return fromM <= toM ? pointsM : pointsM.reverse();
}

/** A shot's domain as the section draws it (x, depth below the section's top; m), its top the
 * surface as drawn, whole: its outline, up its left side from its bottom, along the surface, down
 * its right side and back along its bottom; under C-PML, its layers around the ground its run
 * computes, from the outline in to where they begin (`bandsM`, each closed: a side's from the
 * surface to the bottom, the bottom's between them; none otherwise); under Stacey's condition, the
 * outline but the surface, which absorbs (`absorbingM`: down its left side, along its bottom, up
 * its right side; null otherwise). Free edges: the outline alone. */
export interface DrawnDomain {
  outlineM: number[][];
  bandsM: number[][][];
  absorbingM: number[][] | null;
}

/** How the section draws `domain` (DrawnDomain) under the surface as drawn (`surfaceM`; null:
 * none, the section's top), its edges `edges` (SPECFEM2D's absorbing boundary). */
export function drawnDomain(domain: ShotDomain, surfaceM: number[][] | null, edges: Specfem2D["absorbing_boundary"]): DrawnDomain {
  const [bottomM, layersBottomM] = [-domain.bottom_m, -domain.absorbing_bottom_m];
  // From `fromM` to `toM` along the surface, down to the domain's bottom at each end.
  const under = (fromM: number, toM: number) => [[fromM, bottomM], ...interfaceFromM(surfaceM, fromM, toM), [toM, bottomM]];
  const outlineM = under(domain.left_m, domain.right_m);
  return {
    outlineM: [...outlineM, outlineM[0]],
    bandsM:
      edges === "c-pml"
        ? [
            under(domain.left_m, domain.absorbing_left_m),
            under(domain.absorbing_right_m, domain.right_m),
            [
              [domain.absorbing_left_m, layersBottomM],
              [domain.absorbing_right_m, layersBottomM],
              [domain.absorbing_right_m, bottomM],
              [domain.absorbing_left_m, bottomM],
            ],
          ]
        : [],
    absorbingM:
      edges === "stacey"
        ? [
            [domain.left_m, surfaceDepthM(surfaceM, domain.left_m)],
            [domain.left_m, bottomM],
            [domain.right_m, bottomM],
            [domain.right_m, surfaceDepthM(surfaceM, domain.right_m)],
          ]
        : null,
  };
}

/** A section's box on show: `xM` along the line, `depthM` below its top (m). */
export interface ShownM {
  xM: [number, number];
  depthM: [number, number];
}

/** Which of `domain`'s marks (drawnDomain's, under `edges`) the box on show (`shownM`) meets, as
 * the section's legend names them: its outer edge by its sides and its bottom (along the surface
 * it lies on the surface's own line), its C-PML's bands, Stacey's edges, and the ground past the
 * model (`pastM`, the model `modelDepthM` deep). */
export function domainMarksShown(
  domain: ShotDomain,
  edges: Specfem2D["absorbing_boundary"],
  pastM: PastModelM | null,
  modelDepthM: number,
  shownM: ShownM,
): { outline: boolean; band: boolean; absorbingEdges: boolean; past: boolean } {
  // Within the box past POSITION_MARGIN_M: a piece touching its edge is not on show.
  const meets = (xM: readonly [number, number], depthM: readonly [number, number]) =>
    xM[0] < shownM.xM[1] - POSITION_MARGIN_M &&
    xM[1] > shownM.xM[0] + POSITION_MARGIN_M &&
    depthM[0] < shownM.depthM[1] - POSITION_MARGIN_M &&
    depthM[1] > shownM.depthM[0] + POSITION_MARGIN_M;
  const [bottomM, layersTopM] = [-domain.bottom_m, -domain.absorbing_bottom_m];
  const down: [number, number] = [-Infinity, bottomM];
  const edgesMet =
    meets([domain.left_m, domain.left_m], down) || meets([domain.right_m, domain.right_m], down) || meets([domain.left_m, domain.right_m], [bottomM, bottomM]);
  return {
    outline: edgesMet,
    band:
      edges === "c-pml" &&
      (meets([domain.left_m, domain.absorbing_left_m], down) ||
        meets([domain.absorbing_right_m, domain.right_m], down) ||
        meets([domain.absorbing_left_m, domain.absorbing_right_m], [layersTopM, bottomM])),
    absorbingEdges: edges === "stacey" && edgesMet,
    past:
      pastM !== null &&
      (pastM.sidesM.some((sideM) => meets(sideM, [-Infinity, modelDepthM])) || (pastM.belowM !== null && meets(pastM.acrossM, pastM.belowM))),
  };
}

/** Where a shot's run computes the ground past the model (pastModelM), out to where its absorbing
 * layers begin: beside the model, a stretch along the line each side it reaches past (`sidesM`, m,
 * the left one first), from the surface to the model's bottom; under the model's bottom, a stretch
 * down (`belowM`, m below the section's top; null: none) across the run's width (`acrossM`, m along
 * the line). */
export interface PastModelM {
  sidesM: [number, number][];
  belowM: [number, number] | null;
  acrossM: [number, number];
}

/** Where the run of `domain` computes the ground past the model (`spanM`, m along the line, and
 * `depthM` deep), from where its absorbing layers begin (its outline, under Stacey's condition or
 * free edges) to the model (PastModelM); nothing past a side or the bottom it stops at, within
 * POSITION_MARGIN_M. The ground there is the model's, carried as sigpipe's drawing carries it: past
 * a side, the end column, flat; under the bottom, what lies under the shapes (the half-space, or a
 * background's bottom cells). */
export function pastModelM(domain: ShotDomain, spanM: readonly [number, number], depthM: number): PastModelM {
  const [startM, endM] = spanM;
  const sidesM: [number, number][] = [];
  if (domain.absorbing_left_m < startM - POSITION_MARGIN_M) sidesM.push([domain.absorbing_left_m, startM]);
  if (domain.absorbing_right_m > endM + POSITION_MARGIN_M) sidesM.push([endM, domain.absorbing_right_m]);
  const layersTopM = -domain.absorbing_bottom_m;
  return {
    sidesM,
    belowM: layersTopM > depthM + POSITION_MARGIN_M ? [depthM, layersTopM] : null,
    acrossM: [Math.min(domain.absorbing_left_m, startM), Math.max(domain.absorbing_right_m, endM)],
  };
}

/** A part of a column as the section fills it: a layer or a shape (its index among the drawing's)
 * from `topM` to `bottomM` (m below the section's top). */
export interface ColumnPart {
  part: "layer" | "shape";
  index: number;
  topM: number;
  bottomM: number;
}

/** The parts of `drawing`'s column at `xM` (m along the line) as the section fills them
 * (PartFills), in the order they are painted: each of its layers from its top (layerTopsM, under
 * the surface `surfaceM` and the interfaces `drawnInterfacesM`, each as drawn; a background has
 * none) to the model's bottom, the deeper over; then each shape (`drawnShapesM`, its outline as
 * drawn) across the column, even-odd as shapeAt reads it, under the surface and over the model's
 * bottom, the last first. */
export function columnParts(
  drawing: Drawing,
  drawnInterfacesM: number[][][],
  surfaceM: number[][] | null,
  drawnShapesM: number[][][],
  xM: number,
): ColumnPart[] {
  const topsM = layerTopsM(drawnInterfacesM, surfaceM, [xM, xM]);
  const layers = drawing.layers.map(
    (_, index): ColumnPart => ({ part: "layer", index, topM: topsM[index][0][1], bottomM: drawing.depth_m }),
  );
  const surfaceDepth = surfaceDepthM(surfaceM, xM);
  const shapes = drawnShapesM.flatMap((outlineM, index) => {
    const crossingsM: number[] = [];
    for (let i = 0, j = outlineM.length - 1; i < outlineM.length; j = i++) {
      const [xiM, ziM] = outlineM[i];
      const [xjM, zjM] = outlineM[j];
      if (xiM > xM !== xjM > xM) crossingsM.push(ziM + ((xM - xiM) * (zjM - ziM)) / (xjM - xiM));
    }
    crossingsM.sort((one, other) => one - other);
    const stretches: ColumnPart[] = [];
    for (let k = 0; k + 1 < crossingsM.length; k += 2) {
      const [topM, bottomM] = [Math.max(crossingsM[k], surfaceDepth), Math.min(crossingsM[k + 1], drawing.depth_m)];
      if (bottomM > topM) stretches.push({ part: "shape", index, topM, bottomM });
    }
    return stretches;
  });
  return [...layers, ...shapes.reverse()];
}

/** The layer holding `pointM` (x, depth; m), as sigpipe reads the drawing: under as many
 * interfaces (`drawnInterfacesM`, each as drawn, the shallowest first) as lie at or above it,
 * each lying no higher than the surface (`surfaceM`; null: none, the section's top) and the
 * one over it; -1 above the surface. */
export function layerAt(drawnInterfacesM: number[][][], surfaceM: number[][] | null, pointM: Point): number {
  const [xM, depthM] = pointM;
  let aboveM = surfaceDepthM(surfaceM, xM);
  if (depthM < aboveM) return -1;
  let layer = 0;
  for (const interfaceM of drawnInterfacesM) {
    aboveM = Math.max(interfaceDepthM(interfaceM, xM), aboveM);
    if (aboveM <= depthM) layer += 1;
  }
  return layer;
}

/** The deeper of the interfaces `aM` and `bM` (x increasing, flat past their ends) at each x of
 * `spanM` (m): an interface through both's points within it, its ends and where they cross. */
function deeperM(aM: number[][], bM: number[][], [startM, endM]: [number, number]): number[][] {
  const inside = [...aM, ...bM].map(([xM]) => xM).filter((xM) => xM > startM && xM < endM);
  const xsM = [...new Set([startM, ...inside, endM])].sort((p, q) => p - q);
  const apartM = (xM: number) => interfaceDepthM(aM, xM) - interfaceDepthM(bM, xM);
  return xsM.flatMap((xM, i) => {
    const deeper = [xM, Math.max(interfaceDepthM(aM, xM), interfaceDepthM(bM, xM))];
    const [beforeM, nowM] = i > 0 ? [apartM(xsM[i - 1]), apartM(xM)] : [0, 0];
    if (beforeM * nowM >= 0) return [deeper];
    // Straight both between two of these x: crossed once, there.
    const crossM = xsM[i - 1] + ((xM - xsM[i - 1]) * beforeM) / (beforeM - nowM);
    return [[crossM, interfaceDepthM(aM, crossM)], deeper];
  });
}

/** Each layer's top along `spanM` (m), as sigpipe reads the drawing (see layerAt): the first's the
 * surface (`surfaceM`; null: none, the section's top), each next one's its interface
 * (`drawnInterfacesM`, as drawn, the shallowest first) where it lies no higher than the top over
 * it, that top elsewhere. A point lies in the last layer whose top is at or above it. */
export function layerTopsM(drawnInterfacesM: number[][][], surfaceM: number[][] | null, spanM: [number, number]): number[][][] {
  const tops = [interfaceFromM(surfaceM, spanM[0], spanM[1])];
  for (const interfaceM of drawnInterfacesM) tops.push(deeperM(interfaceM, tops[tops.length - 1], spanM));
  return tops;
}

/** The first shape (`drawnShapesM`, each its outline as drawn, the top one first) holding
 * `pointM` (x, depth; m), even-odd as sigpipe reads it; -1 where none does. */
export function shapeAt(drawnShapesM: number[][][], pointM: Point): number {
  const [xM, depthM] = pointM;
  return drawnShapesM.findIndex((outlineM) => {
    let inside = false;
    for (let i = 0, j = outlineM.length - 1; i < outlineM.length; j = i++) {
      const [xiM, ziM] = outlineM[i];
      const [xjM, zjM] = outlineM[j];
      if (ziM > depthM !== zjM > depthM && xM < xiM + ((depthM - ziM) * (xjM - xiM)) / (zjM - ziM)) inside = !inside;
    }
    return inside;
  });
}

/** Whether a layer or a shape of `drawn` is a soil: only soils read the water table. */
export function hasSoil(drawn: Drawing): boolean {
  return [...drawn.layers, ...drawn.shapes].some((part) => part.material.kind === "soil");
}

/** Which kinds layer `index` of `layers` (the shallowest first) may be: soils lie on top, elastic
 * below, so a soil where only soils lie over it, elastic where only elastic lies under it. */
export function kindsAllowed(layers: Drawing["layers"], index: number): Record<Material["kind"], boolean> {
  return {
    elastic: layers.slice(index + 1).every((layer) => layer.material.kind === "elastic"),
    soil: layers.slice(0, index).every((layer) => layer.material.kind === "soil"),
  };
}

/** The water table as a section draws it: its points as drawn (x, depth; m) and its pieces, in the
 * soils or under them. */
export interface DrawnWaterTable {
  interfaceM: number[][];
  pieces: WaterTablePiece[];
}

/** The water table drawn through `interfaceM` (null: none) in the server's `pieces`, or one piece in
 * the soils until it answers. */
export function drawnWaterTable(interfaceM: number[][] | null, pieces: WaterTablePiece[]): DrawnWaterTable | null {
  if (interfaceM === null) return null;
  return { interfaceM, pieces: pieces.length > 0 ? pieces : [{ points_m: interfaceM, in_soils: true }] };
}

/** `given` as drawn (x, depth; m): the server's sampled one (`sampledM`), the interface's own points
 * until it answers; null where the drawing has none, whatever the server last sampled. */
export function drawnInterface(given: Interface | null | undefined, sampledM: number[][] | null): number[][] | null {
  return given == null ? null : (sampledM ?? given.points_m);
}
