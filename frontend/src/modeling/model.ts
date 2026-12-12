// The drawing and what the server answers, as PAC's modeling routes send and take them
// (pac.api.routers.modeling), each field named as the server names it, its unit in it: x along
// the line and depth down from the section's top, in metres (a receiver's and a shot's depth from
// the surface where it stands).

import { capitalized, type Readout } from "../kit/tips";
import type {
  SchemaAnyShape as Shape,
  SchemaAnyWavelet as Wavelet,
  SchemaDrawing as Drawing,
  SchemaMaterial as Material,
  SchemaReceivers as Receivers,
  SchemaSectionCurve as SectionCurve,
  SchemaShotDomain as ShotDomain,
  SchemaShots as Shots,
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

/** A soil's name: its type's, as sigpipe names it (`soils`, GET /modeling/soils; its type while
 * they load), or "own soil" for a soil of its own properties. */
export function soilName(soil: Soil, soils: readonly SoilChoice[] | null): string {
  if (typeof soil.soil !== "string") return "own soil";
  return soils?.find((one) => one.type === soil.soil)?.name ?? soil.soil;
}

/** The drawing's fields that frame the model: its span, its depth, its picture's cells. */
export const MODEL_FIELDS = ["span_m", "depth_m", "cell_m"] as const;

export type ShapeKind = Shape["kind"];

/** The section's two curves of their own, by the name of their field in its drawing. */
export type CurveName = "surface" | "water_table";

/** A curve of the drawing whose points are edited: the surface, the water table, or an interface
 * (`index`: its place, the shallowest first). */
export type CurveAt = { kind: CurveName } | { kind: "interface"; index: number };

export type WaveletKind = Wavelet["kind"];

/** A receiver's x along the line (m), each: those placed, or a row from 0 at the spacing; none
 * where the line has none yet (null). */
export function receiverPositionsM(receivers: Receivers | null): number[] {
  if (receivers === null) return [];
  return receivers.positions_m ?? Array.from({ length: receivers.count ?? 0 }, (_, i) => i * (receivers.spacing_m ?? 0));
}

/** Each receiver's depth below the surface where it stands (m): those given, or 0 each. */
export function receiverDepthsM(receivers: Receivers | null): number[] {
  return receivers?.depths_m ?? receiverPositionsM(receivers).map(() => 0);
}

/** Each of the shots' depth below the surface where it stands (m), the shots at `positionsM` (as
 * the server places them): those given, or 0 each. */
export function shotDepthsM(shots: Shots, positionsM: number[]): number[] {
  return shots.depths_m ?? positionsM.map(() => 0);
}

/** The depth (m) at `xM` of the curve through `pointsM` (x increasing; an interface, the surface):
 * straight between its points, flat past its ends. */
export function curveDepthM(pointsM: number[][], xM: number): number {
  if (xM <= pointsM[0][0]) return pointsM[0][1];
  for (let i = 1; i < pointsM.length; i++) {
    const [x0M, depth0M] = pointsM[i - 1];
    const [x1M, depth1M] = pointsM[i];
    if (xM <= x1M) return depth0M + ((xM - x0M) * (depth1M - depth0M)) / (x1M - x0M);
  }
  return pointsM[pointsM.length - 1][1];
}

/** The surface's depth (m) at `xM`, as drawn (`surfaceM`; null: none, the section's top). */
export const surfaceDepthM = (surfaceM: number[][] | null, xM: number) =>
  surfaceM === null ? 0 : curveDepthM(surfaceM, xM);

/** Where what stands `depthM` (m) below the surface at `xM` is, as the section draws it: its
 * depth below the section's top (m; its elevation minus that), the surface as drawn (`surfaceM`;
 * null: none, the section's top) then `depthM` down. */
export const standingDepthM = (surfaceM: number[][] | null, xM: number, depthM: number) =>
  surfaceDepthM(surfaceM, xM) + depthM;

/** A curve as drawn (`curveM`, x increasing: a layer's base, the surface; null: none, the
 * section's top) from `fromM` to `toM` (m along the line, either way): its depth at both and its
 * points between. */
export function curveFromM(curveM: number[][] | null, fromM: number, toM: number): number[][] {
  const [lowM, highM] = [Math.min(fromM, toM), Math.max(fromM, toM)];
  const pointsM = [
    [lowM, surfaceDepthM(curveM, lowM)],
    ...(curveM ?? []).filter(([xM]) => xM > lowM && xM < highM),
    [highM, surfaceDepthM(curveM, highM)],
  ];
  return fromM <= toM ? pointsM : pointsM.reverse();
}

/** A shot's domain as the section draws it, in lines (x, depth below the section's top; m), its
 * top the surface as drawn: its outline; under C-PML, its layers' inner edge (`innerM`, from the
 * surface down, across and up again; null otherwise); under Stacey's condition, the outline's
 * sides and bottom, which absorb (`absorbingM`; null otherwise). Free edges: the outline alone. */
export interface DrawnDomain {
  outlineM: number[][];
  innerM: number[][] | null;
  absorbingM: number[][] | null;
}

/** How the section draws `domain` (DrawnDomain) under the surface as drawn (`surfaceM`; null:
 * none, the section's top), its edges `edges` (SPECFEM2D's absorbing boundary). */
export function drawnDomain(
  domain: ShotDomain,
  surfaceM: number[][] | null,
  edges: Specfem2D["absorbing_boundary"],
): DrawnDomain {
  const [leftM, rightM, bottomM] = [domain.left_m, domain.right_m, -domain.bottom_m];
  const [innerLeftM, innerRightM, innerBottomM] = [
    domain.absorbing_left_m,
    domain.absorbing_right_m,
    -domain.absorbing_bottom_m,
  ];
  const sides = (left: number, right: number, bottom: number) => [
    [left, surfaceDepthM(surfaceM, left)],
    [left, bottom],
    [right, bottom],
    [right, surfaceDepthM(surfaceM, right)],
  ];
  return {
    outlineM: [...curveFromM(surfaceM, leftM, rightM), [rightM, bottomM], [leftM, bottomM]],
    innerM: edges === "c-pml" ? sides(innerLeftM, innerRightM, innerBottomM) : null,
    absorbingM: edges === "stacey" ? sides(leftM, rightM, bottomM) : null,
  };
}

/** The layer holding `pointM` (x, depth; m), as sigpipe reads the drawing: under as many
 * interfaces (`interfaceCurvesM`, each as drawn, the shallowest first) as lie at or above it,
 * each lying no higher than the surface (`surfaceM`; null: none, the section's top) and the
 * one over it; -1 above the surface. */
export function layerAt(interfaceCurvesM: number[][][], surfaceM: number[][] | null, pointM: Point): number {
  const [xM, depthM] = pointM;
  let aboveM = surfaceDepthM(surfaceM, xM);
  if (depthM < aboveM) return -1;
  let layer = 0;
  for (const curveM of interfaceCurvesM) {
    aboveM = Math.max(curveDepthM(curveM, xM), aboveM);
    if (aboveM <= depthM) layer += 1;
  }
  return layer;
}

/** The deeper of the curves `aM` and `bM` (x increasing, flat past their ends) at each x of
 * `spanM` (m): a curve through both's points within it, its ends and where they cross. */
function deeperM(aM: number[][], bM: number[][], [startM, endM]: [number, number]): number[][] {
  const inside = [...aM, ...bM].map(([xM]) => xM).filter((xM) => xM > startM && xM < endM);
  const xsM = [...new Set([startM, ...inside, endM])].sort((p, q) => p - q);
  const apartM = (xM: number) => curveDepthM(aM, xM) - curveDepthM(bM, xM);
  return xsM.flatMap((xM, i) => {
    const deeper = [xM, Math.max(curveDepthM(aM, xM), curveDepthM(bM, xM))];
    const [beforeM, nowM] = i > 0 ? [apartM(xsM[i - 1]), apartM(xM)] : [0, 0];
    if (beforeM * nowM >= 0) return [deeper];
    // Straight both between two of these x: crossed once, there.
    const crossM = xsM[i - 1] + ((xM - xsM[i - 1]) * beforeM) / (beforeM - nowM);
    return [[crossM, curveDepthM(aM, crossM)], deeper];
  });
}

/** Each layer's top along `spanM` (m), as sigpipe reads the drawing (see layerAt): the first's the
 * surface (`surfaceM`; null: none, the section's top), each next one's its interface
 * (`interfaceCurvesM`, as drawn, the shallowest first) where it lies no higher than the top over
 * it, that top elsewhere. A point lies in the last layer whose top is at or above it. */
export function layerTopsM(interfaceCurvesM: number[][][], surfaceM: number[][] | null, spanM: [number, number]): number[][][] {
  const tops = [curveFromM(surfaceM, spanM[0], spanM[1])];
  for (const curveM of interfaceCurvesM) tops.push(deeperM(curveM, tops[tops.length - 1], spanM));
  return tops;
}

/** The first shape (`shapeCurvesM`, each its outline as drawn, the top one first) holding
 * `pointM` (x, depth; m), even-odd as sigpipe reads it; -1 where none does. */
export function shapeAt(shapeCurvesM: number[][][], pointM: Point): number {
  const [xM, depthM] = pointM;
  return shapeCurvesM.findIndex((curveM) => {
    let inside = false;
    for (let i = 0, j = curveM.length - 1; i < curveM.length; j = i++) {
      const [xiM, ziM] = curveM[i];
      const [xjM, zjM] = curveM[j];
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

/** The water table as a section draws it: its curve (x, depth; m) and its pieces, in the soils or
 * under them. */
export interface DrawnWaterTable {
  curveM: number[][];
  pieces: WaterTablePiece[];
}

/** The water table whose curve is drawn `curveM` (null: none) in the server's `pieces`, or one
 * piece in the soils until it answers. */
export function drawnWaterTable(curveM: number[][] | null, pieces: WaterTablePiece[]): DrawnWaterTable | null {
  if (curveM === null) return null;
  return { curveM, pieces: pieces.length > 0 ? pieces : [{ points_m: curveM, in_soils: true }] };
}

/** `curve` as drawn (x, depth; m): the server's sampled one (`sampledM`), the curve's own points
 * until it answers; null where the drawing has none, whatever the server last sampled. */
export function drawnCurve(curve: SectionCurve | null | undefined, sampledM: number[][] | null): number[][] | null {
  return curve == null ? null : (sampledM ?? curve.points_m);
}
