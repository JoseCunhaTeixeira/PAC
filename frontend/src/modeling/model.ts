// The drawing and what the server answers, as PAC's modeling routes send and take them
// (pac.api.routers.modeling), each field named as the server names it, its unit in it: x along
// the line and depth down from the section's top, in metres (a receiver's and a shot's depth from
// the surface where it stands).

import type {
  SchemaAnyRegion as Region,
  SchemaAnyWavelet as Wavelet,
  SchemaDrawing as Drawing,
  SchemaMaterial as Material,
  SchemaReceivers as Receivers,
  SchemaSectionCurve as SectionCurve,
  SchemaShotDomain as ShotDomain,
  SchemaShots as Shots,
  SchemaSoil as Soil,
  SchemaSoilChoice as SoilChoice,
} from "../schema";
import { samePosition } from "../kit/numbers";

export type Point = [number, number];

/** `material` in a few words: "Vs 300 m/s", or its soil's name (`soil`, sigpipe's) and N: "sand,
 * N 9". */
export function described(material: Material, soil: string | null): string {
  return material.kind === "elastic"
    ? `Vs ${material.shear_velocity_m_per_s} m/s`
    : `${soil}, N ${material.coordination_number}`;
}

/** A soil's name: its type's, as sigpipe names it (`soils`, GET /modeling/soils; its type while
 * they load), or "own soil" for a soil of its own properties. */
export function soilName(soil: Soil, soils: readonly SoilChoice[] | null): string {
  if (typeof soil.soil !== "string") return "own soil";
  return soils?.find((one) => one.type === soil.soil)?.name ?? soil.soil;
}

export type Kind = Region["kind"];

/** The section's two curves, by the name of their field in its drawing. */
export type CurveName = "surface" | "water_table";

export type WaveletKind = Wavelet["kind"];

/** A receiver's x along the line (m), each: those placed, or a row from 0 at the spacing. */
export function receiverPositionsM(receivers: Receivers): number[] {
  return receivers.positions_m ?? Array.from({ length: receivers.count ?? 0 }, (_, i) => i * (receivers.spacing_m ?? 0));
}

/** Each receiver's depth below the surface where it stands (m): those given, or 0 each. */
export function receiverDepthsM(receivers: Receivers): number[] {
  return receivers.depths_m ?? receiverPositionsM(receivers).map(() => 0);
}

/** Each of the shots' depth below the surface where it stands (m), the shots at `positionsM` (as
 * the server places them): those given, or 0 each. */
export function shotDepthsM(shots: Shots, positionsM: number[]): number[] {
  return shots.depths_m ?? positionsM.map(() => 0);
}

/** The depth (m) at `xM` of `pointsM` (a layer's base or a curve, x increasing): through its
 * points, flat past its ends. */
export function baseDepthM(pointsM: number[][], xM: number): number {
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
  surfaceM === null ? 0 : baseDepthM(surfaceM, xM);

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

/** A shot's domain as the section draws it (x, depth below the section's top; m), its top the
 * surface as drawn (`surfaceM`; null: none, the section's top): its outline; under C-PML, its
 * absorbing bands between the outline and their inner edges, one shape (`bandsM`; null under
 * Stacey's condition); under Stacey's condition, the outline's edges that absorb, its sides and
 * its bottom (`edgesM`; null under C-PML); and its half-space, below its top. */
export interface DrawnDomain {
  outlineM: number[][];
  bandsM: number[][] | null;
  edgesM: number[][] | null;
  halfSpaceM: number[][];
}

/** How the section draws `domain` (DrawnDomain) under the surface as drawn (`surfaceM`): Stacey's
 * condition where its inner edges are its outline, as sigpipe gives them. */
export function drawnDomain(domain: ShotDomain, surfaceM: number[][] | null): DrawnDomain {
  const [leftM, rightM, bottomM] = [domain.left_m, domain.right_m, -domain.bottom_m];
  const [innerLeftM, innerRightM, innerBottomM] = [
    domain.absorbing_left_m,
    domain.absorbing_right_m,
    -domain.absorbing_bottom_m,
  ];
  const stacey = samePosition(innerLeftM, leftM) && samePosition(innerRightM, rightM) && samePosition(innerBottomM, bottomM);
  const corners: Point[] = [
    [rightM, bottomM],
    [leftM, bottomM],
  ];
  return {
    outlineM: [...curveFromM(surfaceM, leftM, rightM), ...corners],
    bandsM: stacey
      ? null
      : [
          ...curveFromM(surfaceM, innerLeftM, leftM),
          ...corners.toReversed(),
          ...curveFromM(surfaceM, rightM, innerRightM),
          [innerRightM, innerBottomM],
          [innerLeftM, innerBottomM],
        ],
    edgesM: stacey
      ? [[leftM, surfaceDepthM(surfaceM, leftM)], ...corners.toReversed(), [rightM, surfaceDepthM(surfaceM, rightM)]]
      : null,
    halfSpaceM: [...domain.half_space_top_m.map(([xM, elevationM]) => [xM, -elevationM]), ...corners],
  };
}

/** Whether a region of `drawn` is a soil: only soils read the water table. */
export function hasSoil(drawn: Drawing): boolean {
  return drawn.regions.some((region) => region.material.kind === "soil");
}

/** `curve` as drawn (x, depth; m): the server's sampled one (`sampledM`), the curve's own points
 * until it answers; null where the drawing has none, whatever the server last sampled. */
export function drawnCurve(curve: SectionCurve | null | undefined, sampledM: number[][] | null): number[][] | null {
  return curve == null ? null : (sampledM ?? curve.points_m);
}
