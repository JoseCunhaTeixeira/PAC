// What Visualization reads of a run (src/pac/models/visualization.py): the runs, a run's card and
// line, each stage's units along the line, and the selected unit's card.

import type { ProfileRecords } from "../../api";
import type { AnyPrior, Sampling } from "../layers";
import type { VelocityType, WaveType } from "../modes";

// A unit's state, read from its measures against their limits (sigpipe's): within them (pass),
// beyond one (note), failed or left out (fail), without a result (none).
export type Status = "pass" | "note" | "fail" | "none";
// A sentence's badge: within the limits, a warning, a failure, or what was done, unjudged.
export type Mark = "pass" | "warn" | "fail" | "info";
// Who set a setting: the user (PAC's form, or their request), PACo's workflow, or the preset's
// default.
export type SetBy = "you" | "workflow" | "default";
export type StageKey = "records" | "dispersion" | "inversion" | "petro";
export type ModelName = "best" | "smooth_best" | "median" | "smooth_median" | "ensemble";

export interface RunEntry {
  folder: string;
  run_id: string | null;
  started_at: string | null; // null: a run to convert
  mode: string | null;
  window_count: number;
  /** Receivers per window; null: a run to convert. */
  window_receiver_count: number | null;
  /** A run from an earlier PAC, whose manifest does not read until it is converted. */
  to_convert: boolean;
}

export interface ProfileRuns {
  profile: string;
  record_kind: ProfileRecords | null; // null: they are gone
  runs: RunEntry[];
}

export interface Setting {
  key: string;
  label: string;
  value: string; // what to read first: "6 m"
  details: string[]; // its other parameters, a line each: "every 3 receivers"
  why: string;
  origin: SetBy | null; // null: no one to name (nothing made yet, or what a run left out)
}

export interface StageCount {
  key: StageKey;
  done: number;
  total: number;
}

export interface LineWindow {
  key: string;
  xmid_m: number;
  first_x_m: number;
  last_x_m: number;
}

export interface RunCard {
  folder: string;
  profile: string;
  run_id: string;
  mode: string;
  started_at: string;
  finished_at: string | null;
  record_kind: ProfileRecords | null; // its profile's; null: they are gone
  settings: Setting[];
  stages: StageCount[];
  // Its units saved without their report (a run from before its units' reports), and the
  // line's products not saved since its windows changed, in words: the Measure job saves them.
  unmeasured_count: number;
  unsaved: string[];
  receiver_positions_m: number[];
  source_positions_m: Record<string, number>;
  windows: LineWindow[];
  // The shots a window stacks: from, to this far from its middle (to null: any distance).
  reach_m: [number, number | null] | null;
}

export type Use = "used" | "part" | "excluded" | "failed" | "inside" | "near" | "far" | "traces";

export interface Shot {
  name: string;
  x_m: number;
  use: Use;
  why: string;
  receiver_count: number | null;
}

export interface Sentence {
  mark: Mark;
  text: string;
  detail?: string; // the whole of it, on hover, when the text is its short form
}

export interface WindowSources {
  key: string;
  xmid_m: number;
  first_x_m: number;
  last_x_m: number;
  receiver_count: number;
  passive: boolean;
  record_count: number;
  shots: Shot[];
  sentences: Sentence[];
}

/** A part of a unit said apart (a window's image, its curve): its state, or picked by hand. */
export type PartState = Status | "hand";

export interface Cell {
  key: string;
  x_m: number | null;
  status: Status;
  hover: string[];
  value: number | null;
  total: number | null;
  /** Its parts' states, top down, in the order of the overview's parts; none: `status`. */
  parts: PartState[];
  /** The modes picked in it (a window, the dispersion stage), by number, in order: 0, 1… */
  modes: number[];
}

/** What one of the cells' parts says: what it is, and each of its states present. */
export interface PartLegend {
  title: string;
  legend: Partial<Record<PartState, string>>;
}

export interface Track {
  label: string;
  short: string;
  kind: "value" | "depth";
  limit: number | null;
  bound: "min" | "max" | null;
}

export interface Overview {
  summary: string;
  legend: Partial<Record<PartState, string>>;
  cells: Cell[];
  /** The cells' parts, when they say them apart. */
  parts: PartLegend[];
  track: Track | null;
}

/** A measure against its limit (sigpipe's Measure). */
export interface Measure {
  name: string;
  value: number | null;
  threshold: number | null;
  bound: "min" | "max" | null;
  passed: boolean;
  unit: string;
  /** The thing it describes: signal, spectrum, selection, image, curve, fit, chains, model, soil. */
  of: string;
  /** What it covers: its traces, window, band. */
  over: string;
}

export interface Card {
  key: string;
  status: Status;
  title: string;
  sentences: Sentence[];
  /** Its measures against their limits, each saying what it describes (`of`). */
  measures: Measure[];
  /** Its parts said apart, as its cell's: for its badges. */
  parts: { label: string; state: PartState }[];
  settings: Setting[];
  /** Saved without its report: what its files hold shown, what only its report holds not (the
   * run's Measure saves it). */
  no_report: boolean;
}

export interface RecordCard extends Card {
  x_m: number | null;
  windows: string[];
  excluded_traces: number[];
}

export interface BandFit {
  wavelength_band_m: [number, number];
  point_count: number;
  misfit: number | null;
  residual: number | null;
}

export interface ModelFit {
  model: string;
  misfit: number | null;
  missing_point_count: number;
  bands: BandFit[];
  lowest_missing_frequency_hz: number | null;
}

export interface BoundFraction {
  parameter: string;
  bound: "min" | "max";
  value: number;
  fraction: number;
}

export interface ShearVelocityProfile {
  model: ModelName;
  top_depths_m: number[];
  shear_velocities_m_per_s: number[];
  // The kept models' 10th and 90th percentiles at each depth (none without them), and their
  // relative uncertainty U = (P90 - P10) / (2 P50).
  spread_depths_m: number[];
  spread_low_shear_velocities_m_per_s: number[];
  spread_high_shear_velocities_m_per_s: number[];
  relative_uncertainties: number[];
  // Per `interface_depth_step_m` from the surface down: the fraction of the kept models placing a
  // layer boundary there.
  interface_fractions: number[];
  interface_depth_step_m: number;
  max_depth_m: number;
  informed_depth_m: number | null;
  max_half_space_depth_m: number;
}

/** A window's picked curve and the one its model gives back: of one wave's mode, by its velocity
 * type. */
export interface FitCurve {
  wave_type: WaveType;
  velocity_type: VelocityType;
  mode: number;
  observed_frequencies_hz: number[];
  observed_velocities_m_per_s: number[];
  /** Empty without them. */
  observed_velocity_stds_m_per_s: number[];
  predicted_frequencies_hz: number[];
  predicted_velocities_m_per_s: number[];
  /** The kept models' curves at the picked frequencies: their 10th and 90th percentiles. Empty for an
   * older inversion, or a petrophysical one. */
  spread_frequencies_hz?: number[];
  spread_low_velocities_m_per_s?: number[];
  spread_high_velocities_m_per_s?: number[];
}

export interface Convergence {
  parameter: string;
  prior: [number, number] | null;
  median: number | null;
  low: number | null; // 10 % of the samples below
  high: number | null; // 10 % above
  rhat: number | null;
  ess: number | null;
  autocorrelation: number | null;
  step: number | null;
  fixed?: number | null; // the value, fixed: not sampled
  step_relative: boolean; // the step a fraction of the value (the layers chosen by the data), else in its unit
}

export type FigureName = "marginals" | "density_curves" | "dispersion_image" | "chains";

export interface InversionCard extends Card {
  inverted: boolean;
  prior: AnyPrior | null; // as run: the free layering's bounds found from the curves
  sampling: Sampling | null;
  acceptance_fractions: number[];
  /** When the data chose the layers: each move's acceptance and relative step, the chains'
   * medians, and the fraction of the exchanges between tempered copies accepted. */
  move_acceptance_fractions?: Record<string, number>;
  move_step_fractions?: Record<string, number>;
  exchange_fraction?: number | null;
  chain_sample_count: number;
  convergence: Convergence[];
  fits: ModelFit[];
  bound_fractions: BoundFraction[];
  profile: ShearVelocityProfile | null;
  curve: FitCurve | null;
  figures: FigureName[];
}

/** A series' samples along each chain, every `sample_step`-th kept: a row of `values` a chain. */
export interface ChainTraces {
  parameter: string;
  sample_step: number;
  values: number[][];
}

/** A series' samples per chain in bins between its prior's bounds: a row of `counts` a chain. */
export interface Marginal {
  parameter: string;
  min_value: number;
  max_value: number;
  counts: number[][];
}

export interface Chains {
  traces: ChainTraces[];
  marginals: Marginal[];
}

/** A window's soils, top down, the last a half-space (sigpipe's names), and each one's colour as
 * sigpipe's figures draw it (`soil_colors`). */
export interface SoilColumn {
  soils: string[];
  soil_colors: Record<string, string>;
  thicknesses_m: number[];
  coordination_numbers: number[];
  water_table_depth_m: number;
}

export interface PetroCard extends Card {
  model: string | null;
  column: SoilColumn | null;
  curve: FitCurve | null;
  fit: ModelFit | null;
  gaps: string[];
}
