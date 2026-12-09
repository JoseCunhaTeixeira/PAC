// The drawing and what the server answers, as PAC's modeling routes send and take them
// (masw.api.routers.modeling), each field named as the server names it, its unit in it: x along
// the line and depth down from the section's top, in metres (a receiver's and a shot's depth from
// the surface where it stands).

export type Point = [number, number];

/** A region's material: elastic, its shear and compressional velocities (m/s) and density
 * (kg/m³); or a soil of one of sigpipe's types or of its own properties, its grains'
 * coordination number and the fraction of their contacts that do not slip, its values its rock
 * physics' under the water table. */
export interface Elastic {
  kind: "elastic";
  shear_velocity_m_per_s: number;
  compressional_velocity_m_per_s: number;
  density_kg_per_m3: number;
}
export type SoilType =
  | "clay"
  | "silt"
  | "clayloam"
  | "loam"
  | "loamysand"
  | "cleansand"
  | "sand"
  | "sandyclay"
  | "sandyclayloam"
  | "sandyloam";
/** A soil's grains and pores (sigpipe's SoilProperties): its grains' fractions of sand and clay
 * (the silt the rest), its porosity, van Genuchten's alpha (1/m) and n, and its residual water
 * content (a share of its volume). */
export interface SoilProperties {
  sand_fraction: number;
  clay_fraction: number;
  porosity: number;
  van_genuchten_alpha_per_m: number;
  van_genuchten_n: number;
  residual_water_content: number;
}
/** Each type's name, as the page shows it. */
export const SOIL_NAMES: Record<SoilType, string> = {
  clay: "Clay",
  silt: "Silt",
  clayloam: "Clay loam",
  loam: "Loam",
  loamysand: "Loamy sand",
  cleansand: "Clean sand",
  sand: "Sand",
  sandyclay: "Sandy clay",
  sandyclayloam: "Sandy clay loam",
  sandyloam: "Sandy loam",
};
/** Each type's properties, as the server sends them (GET /modeling/soils). */
export type Soils = Record<SoilType, SoilProperties>;
export interface Soil {
  kind: "soil";
  soil: SoilType | SoilProperties;
  coordination_number: number;
  non_slipping_fraction: number;
}
export type Material = Elastic | Soil;

/** `material` in a few words: "Vs 300 m/s", "Sand, N 9" or "Own soil, N 9". */
export function described(material: Material): string {
  return material.kind === "elastic"
    ? `Vs ${material.shear_velocity_m_per_s} m/s`
    : `${soilName(material)}, N ${material.coordination_number}`;
}

/** A soil's type's name, or "Own soil". */
export function soilName(soil: Soil): string {
  return typeof soil.soil === "string" ? SOIL_NAMES[soil.soil] : "Own soil";
}

interface Values {
  name: string;
  material: Material;
}

export interface Layer extends Values {
  kind: "layer";
  points_m: Point[];
  smooth: boolean;
}

export interface Body extends Values {
  kind: "body";
  points_m: Point[];
  smooth: boolean;
}

export interface Circle extends Values {
  kind: "circle";
  center_m: Point;
  radius_m: number;
}

export interface Ellipse extends Values {
  kind: "ellipse";
  center_m: Point;
  radii_m: [number, number];
  angle_degrees: number;
}

export interface Rectangle extends Values {
  kind: "rectangle";
  center_m: Point;
  size_m: [number, number];
  angle_degrees: number;
}

export type Region = Layer | Body | Circle | Ellipse | Rectangle;
export type Kind = Region["kind"];

/** A curve across the section, through its points (x, depth below the section's top; x increasing),
 * straight or smooth, flat past its ends: the surface or the water table. */
export interface Curve {
  points_m: Point[];
  smooth: boolean;
}

/** The section's two curves, by the name of their field in its shapes. */
export type CurveName = "surface" | "water_table";

export interface Shapes {
  span_m: [number, number];
  depth_m: number;
  cell_m: [number, number];
  background: { kind: "grid" | "section"; path: string } | null;
  regions: Region[];
  surface: Curve | null;
  water_table: Curve | null;
}

/** The receivers: placed, or a row from 0; each at its depth below the surface where it stands
 * (`depths_m`, m; null: each on the surface). */
export interface Receivers {
  positions_m: number[] | null;
  count: number;
  spacing_m: number;
  depths_m: number[] | null;
}

/** The shots: a rule's (every, between), or placed; each at its depth below the surface where it
 * stands (`depths_m`, m; null: each on the surface), given with their positions: a rule's shots
 * are drawn on the surface. */
export interface Shots {
  every: number | null;
  between: boolean;
  positions_m: number[] | null;
  times_s: number[] | null;
  depths_m: number[] | null;
}

/** What the receivers record: the ground's displacement, or its first or second derivative. */
export type MotionQuantity = "displacement" | "velocity" | "acceleration";

export interface Recording {
  duration_s: number;
  sampling_frequency_hz: number;
  quantity: MotionQuantity;
}

/** The source's wavelet (sigpipe.objects.forward.wavelet): a band's, the default (its arrivals at
 * its onset), or a zero-phase one (its arrivals at its peak), each its own parameters: a sinusoid
 * its frequency and its cycles, a file's its path (relative to the drawing's folder, where the
 * page keeps one: two columns, time (s) and amplitude, its time zero t = 0). */
export type Wavelet =
  | { kind: "band"; min_frequency_hz: number; max_frequency_hz: number }
  | { kind: "ricker"; peak_frequency_hz: number }
  | { kind: "sinusoid"; frequency_hz: number; cycle_count: number }
  | { kind: "file"; path: string }
  | {
      kind: "ormsby";
      rise_start_frequency_hz: number;
      rise_end_frequency_hz: number;
      fall_start_frequency_hz: number;
      fall_end_frequency_hz: number;
      pulse_duration_s: number;
    }
  | {
      kind: "klauder";
      start_frequency_hz: number;
      end_frequency_hz: number;
      sweep_duration_s: number;
      taper_duration_s: number;
      pulse_duration_s: number;
    };
export type WaveletKind = Wavelet["kind"];

export interface Source {
  wavelet: Wavelet;
}

/** A wavelet as the server samples it to be plotted (views' WaveletPlot): from its onset
 * (`times_s`, s from its time zero), its amplitude spectrum (peak 1) to past its top, its band
 * and edges (Hz) and its lead (s). */
export interface WaveletPlot {
  times_s: number[];
  samples: number[];
  frequencies_hz: number[];
  amplitudes: number[];
  min_frequency_hz: number;
  max_frequency_hz: number;
  lowest_frequency_hz: number;
  highest_frequency_hz: number;
  lead_time_s: number;
}

/** What a line adds to its records (sigpipe's LineNoise). */
export interface Noise {
  /** The white noise's signal-to-noise ratio (dB); null: no white noise. */
  snr_db: number | null;
  min_frequency_hz: number | null;
  max_frequency_hz: number | null;
  burst_count: number;
  spike_count: number;
  bad_traces: ["ringing" | "reversed" | "clipped" | "dead", number][];
  min_trigger_error_s: number;
  max_trigger_error_s: number;
  clean: boolean;
  draw: number;
}

/** A Par_file entry passed through: its name and its value. */
export type ParFileEntry = [string, string | number | boolean];

/** SPECFEM2D's settings (sigpipe.objects.forward.modeling.Specfem2D). */
export interface Specfem2D {
  geometry: "axisymmetric" | "plane_strain";
  absorbing_boundary: "c-pml" | "stacey";
  /** Qκ; null: the line's Q (an elastic line takes none). */
  bulk_quality_factor: number | null;
  standard_linear_solid_count: number;
  source_type: "vertical" | "horizontal" | "explosion";
  points_per_wavelength: number;
  time_step_s: number | null;
  pml_element_count: number;
  max_pml_stretching: number;
  pml_damping: number | null;
  par_file_entries: ParFileEntry[];
}

/** A line's description as sigpipe reads it (its LineDescription): the line's file. Its ground
 * is the drawing. */
export interface LineFile {
  ground: { kind: "drawing"; path: string };
  /** The ground's, the shear Q of every layer; null: an elastic line. */
  quality_factor: number | null;
  receivers: Receivers;
  shots: Shots;
  record: Recording;
  source: Source;
  noise: Noise;
  specfem2d: Specfem2D;
  seed: number;
}

/** A drawing as the page holds it: its shapes, its line and the shot (from 0) whose domain the
 * section draws and whose meshes the checks make. */
export interface Drawing {
  shapes: Shapes;
  line: LineFile;
  shot: number;
}

/** One of the painted grid's properties as a picture (views' GridPicture): a PNG of grey levels,
 * a pixel a cell, the surface on top, from `start_m` to `end_m` along the line and `depth_m` down,
 * grey from the property's least (black) to its greatest (white), transparent where a cell holds
 * none. Its kinds say which property, and its least and greatest (null: no cell holds one). */
export interface GridPicture {
  png: string;
  start_m: number;
  end_m: number;
  depth_m: number;
}
export interface ShearVelocityPicture extends GridPicture {
  min_shear_velocity_m_per_s: number | null;
  max_shear_velocity_m_per_s: number | null;
}
export interface CompressionalVelocityPicture extends GridPicture {
  min_compressional_velocity_m_per_s: number | null;
  max_compressional_velocity_m_per_s: number | null;
}
export interface DensityPicture extends GridPicture {
  min_density_kg_per_m3: number | null;
  max_density_kg_per_m3: number | null;
}

/** What the server draws of a drawing: its grid, each region's curve as sampled, the surface and
 * the water table as drawn (null: none), the receivers' and the shots' positions (m along the
 * line) and what the grid leaves empty. */
export interface Preview {
  grid: ShearVelocityPicture;
  curves_m: Point[][];
  surface_curve_m: Point[] | null;
  water_table_curve_m: Point[] | null;
  receiver_positions_m: number[];
  shot_positions_m: number[];
  empty: string | null;
}

export interface Check {
  name: string;
  found: string;
  holds: boolean;
}

/** Where a shot's mesh lies (views' ShotDomain), x along the line and elevations (m): its
 * outline from `left_m` to `right_m`, the surface its top and `bottom_m` its bottom; its absorbing
 * layers' inner edges (C-PML's; under Stacey's condition the outline, whose edges absorb); and
 * its half-space's top (x increasing, and elevation). */
export interface ShotDomain {
  left_m: number;
  right_m: number;
  bottom_m: number;
  absorbing_left_m: number;
  absorbing_right_m: number;
  absorbing_bottom_m: number;
  half_space_top_m: Point[];
}

/** SPECFEM2D's programs as sigpipe finds them (sigpipe's Programs): where (the folder
 * SIGPIPE_SPECFEM2D names, the install command's, the PATH's or the image), their release and
 * commit (null where unknown), whether they are built for NVIDIA's GPUs, and the build's name. */
export interface Programs {
  source: "variable" | "installed" | "path" | "image";
  folder: string | null;
  version: string | null;
  commit: string | null;
  cuda: boolean;
  build_name: string;
}

/** What this machine offers a line's making (PAC's Machine): its cores, SPECFEM2D's programs
 * (null: not found) and sigpipe's word on them, or on how to install them. */
export interface Machine {
  cores: number;
  specfem2d: Programs | null;
  specfem2d_check: string;
}

/** The drawings (the folders of the modeling folder holding one) and the files a drawing
 * begins from (a line's, a grid's or a section's), by name. */
export interface DrawingsAndStarts {
  drawings: string[];
  starts: string[];
}

/** A receiver's x along the line (m), each: those placed, or a row from 0 at the spacing. */
export function receiverPositionsM(receivers: Receivers): number[] {
  return receivers.positions_m ?? Array.from({ length: receivers.count }, (_, i) => i * receivers.spacing_m);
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
export function baseDepthM(pointsM: Point[], xM: number): number {
  if (xM <= pointsM[0][0]) return pointsM[0][1];
  for (let i = 1; i < pointsM.length; i++) {
    const [x0M, depth0M] = pointsM[i - 1];
    const [x1M, depth1M] = pointsM[i];
    if (xM <= x1M) return depth0M + ((xM - x0M) * (depth1M - depth0M)) / (x1M - x0M);
  }
  return pointsM[pointsM.length - 1][1];
}

/** The surface's depth (m) at `xM`, as drawn (`surfaceM`; null: none, the section's top). */
export const surfaceDepthM = (surfaceM: Point[] | null, xM: number) =>
  surfaceM === null ? 0 : baseDepthM(surfaceM, xM);

/** Where what stands `depthM` (m) below the surface at `xM` is, as the section draws it: its
 * depth below the section's top (m; its elevation minus that), the surface as drawn (`surfaceM`;
 * null: none, the section's top) then `depthM` down. */
export const standingDepthM = (surfaceM: Point[] | null, xM: number, depthM: number) =>
  surfaceDepthM(surfaceM, xM) + depthM;

/** A curve as drawn (`curveM`, x increasing: a layer's base, the surface; null: none, the
 * section's top) from `fromM` to `toM` (m along the line, either way): its depth at both and its
 * points between. */
export function curveFromM(curveM: Point[] | null, fromM: number, toM: number): Point[] {
  const [lowM, highM] = [Math.min(fromM, toM), Math.max(fromM, toM)];
  const pointsM: Point[] = [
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
  outlineM: Point[];
  bandsM: Point[] | null;
  edgesM: Point[] | null;
  halfSpaceM: Point[];
}

/** How the section draws `domain` (DrawnDomain) under the surface as drawn (`surfaceM`): Stacey's
 * condition where its inner edges are its outline, as sigpipe gives them. */
export function drawnDomain(domain: ShotDomain, surfaceM: Point[] | null): DrawnDomain {
  const [leftM, rightM, bottomM] = [domain.left_m, domain.right_m, -domain.bottom_m];
  const [innerLeftM, innerRightM, innerBottomM] = [
    domain.absorbing_left_m,
    domain.absorbing_right_m,
    -domain.absorbing_bottom_m,
  ];
  const stacey = innerLeftM === leftM && innerRightM === rightM && innerBottomM === bottomM;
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
    halfSpaceM: [...domain.half_space_top_m.map(([xM, elevationM]): Point => [xM, -elevationM]), ...corners],
  };
}

/** Whether a region of `shapes` is a soil: only soils read the water table. */
export function hasSoil(shapes: Shapes): boolean {
  return shapes.regions.some((region) => region.material.kind === "soil");
}

/** `curve` as drawn (x, depth; m): the server's sampled one (`sampledM`), the curve's own points
 * until it answers; null where the drawing has none, whatever the server last sampled. */
export function drawnCurve(curve: Curve | null, sampledM: Point[] | null): Point[] | null {
  return curve === null ? null : (sampledM ?? curve.points_m);
}
