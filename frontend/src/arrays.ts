// The answers holding sigpipe's arrays (numpy's), as the page reads them. The schema says such an
// array is an array alone (sigpipe's Array: {"type": "array"}, of any dimension), which the
// generated types give as unknown[]: each type here is the generated one, the numbers its arrays
// hold said (null: no value at that place), and the answers that hold one of them.

import type {
  SchemaComparisonGrids,
  SchemaDispersionCurve,
  SchemaDispersionImage,
  SchemaInversionCard,
  SchemaLineModel,
  SchemaLineSection,
  SchemaPetroGrid,
  SchemaPetroGridPlot,
  SchemaPreview,
  SchemaPseudoSection,
  SchemaRockPhysicsGrid,
  SchemaSectionWindow,
  SchemaShearVelocityProfile,
  SchemaShearVelocitySpread,
  SchemaShotDomain,
  SchemaTraceSpectra,
  SchemaVelocityGrid,
  SchemaWavefieldAxes,
  SchemaWavefieldFrame,
  SchemaWaveletPlot,
  SchemaWindowPicks,
} from "./schema";

/** `T`, its fields named in `Arrays` as they say. */
type Said<T, Arrays> = Omit<T, keyof Arrays> & Arrays;
/** A point of a section, m: x along the line and depth down from its top. */
export type Point = [number, number];
/** A grid of values (rows by columns), null where it holds none. */
type Grid = (number | null)[][];

export type DispersionCurve = Said<
  SchemaDispersionCurve,
  { frequencies_hz: number[]; velocities_m_per_s: number[]; velocity_stds_m_per_s: number[] | null }
>;
export type DispersionImage = Said<
  SchemaDispersionImage,
  { energies: number[][]; frequencies_hz: number[]; velocities_m_per_s: number[] }
>;
export type WindowPicks = Said<SchemaWindowPicks, { curves: DispersionCurve[] }>;
export type TraceSpectra = Said<
  SchemaTraceSpectra,
  { positions_m: number[]; frequencies_hz: number[]; amplitudes: number[][] }
>;
export type PseudoSection = Said<
  SchemaPseudoSection,
  {
    positions_m: number[];
    frequencies_hz: number[];
    phase_velocities_by_frequency_m_per_s: Grid;
    wavelengths_m: number[];
    phase_velocities_by_wavelength_m_per_s: Grid;
  }
>;
export type ComparisonGrids = Said<
  SchemaComparisonGrids,
  {
    positions_m: number[];
    frequencies_hz: number[];
    wavelengths_m: number[];
    observed_phase_velocities_by_frequency_m_per_s: Grid;
    predicted_phase_velocities_by_frequency_m_per_s: Grid;
    phase_velocity_residual_fractions_by_frequency: Grid;
    observed_phase_velocities_by_wavelength_m_per_s: Grid;
    predicted_phase_velocities_by_wavelength_m_per_s: Grid;
    phase_velocity_residual_fractions_by_wavelength: Grid;
  }
>;
export type VelocityGrid = Said<
  SchemaVelocityGrid,
  {
    positions_m: number[];
    elevations_m: number[];
    shear_velocities_m_per_s: Grid;
    ground_elevations_m: number[];
    floor_elevations_m: number[];
    shear_velocity_stds_m_per_s: Grid | null;
    compressional_velocities_m_per_s: Grid | null;
    densities_kg_per_m3: Grid | null;
  }
>;
export type LineSection = Said<
  SchemaLineSection,
  {
    grid: VelocityGrid;
    windows: SectionWindow[];
    informed_elevations_m: (number | null)[];
    interface_fractions: Grid;
    shear_velocity_uncertainties: Grid;
  }
>;
export type ShearVelocitySpread = Said<
  SchemaShearVelocitySpread,
  {
    depths_m: number[];
    low_shear_velocities_m_per_s: number[];
    median_shear_velocities_m_per_s: number[];
    high_shear_velocities_m_per_s: number[];
  }
>;
export type SectionWindow = Said<SchemaSectionWindow, { shear_velocity_spread?: ShearVelocitySpread | null }>;
export type ShearVelocityProfile = Said<
  SchemaShearVelocityProfile,
  {
    top_depths_m: number[];
    shear_velocities_m_per_s: number[];
    spread_depths_m: number[];
    spread_low_shear_velocities_m_per_s: number[];
    spread_high_shear_velocities_m_per_s: number[];
    relative_uncertainties: number[];
  }
>;
export type InversionCard = Said<SchemaInversionCard, { profile: ShearVelocityProfile | null }>;
export type PetroGrid = Said<
  SchemaPetroGrid,
  {
    positions_m: number[];
    elevations_m: number[];
    soil_names: string[][];
    coordination_numbers: Grid;
    water_table_elevations_m: number[];
  }
>;
export type PetroGridPlot = Said<SchemaPetroGridPlot, { grid: PetroGrid }>;
export type RockPhysicsGrid = Said<
  SchemaRockPhysicsGrid,
  { positions_m: number[]; elevations_m: number[]; values: Grid }
>;
/** A drawing's curves: each region's outline, the surface and the water table (null: none). */
interface Curves {
  curves_m: Point[][];
  surface_curve_m: Point[] | null;
  water_table_curve_m: Point[] | null;
}
export type Preview = Said<SchemaPreview, Curves>;
export type LineModel = Said<SchemaLineModel, Curves>;
export type ShotDomain = Said<SchemaShotDomain, { half_space_top_m: Point[] }>;
export type WaveletPlot = Said<
  SchemaWaveletPlot,
  { times_s: number[]; samples: number[]; frequencies_hz: number[]; amplitudes: number[] }
>;
export type WavefieldAxes = Said<
  SchemaWavefieldAxes,
  { positions_m: number[]; elevations_m: number[]; times_s: number[] }
>;
export type WavefieldFrame = Said<SchemaWavefieldFrame, { vertical_amplitudes: Grid; horizontal_amplitudes: Grid }>;
