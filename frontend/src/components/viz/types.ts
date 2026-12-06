// What Visualization reads of a run (src/masw/io/quality): the runs, a run's card and line, each
// stage's units along the line, and the selected unit's card.

import type { VelocityType, WaveType } from "../modes";

// A unit's state, read from its measures against their limits (sigpipe's): within them (pass),
// beyond one (note), failed or left out (fail), without a result (none).
export type Status = "pass" | "note" | "fail" | "none";
// A sentence's badge: within the limits, a warning, a failure, or what was done, unjudged.
export type Mark = "pass" | "warn" | "fail" | "info";
// Who set a setting: the user (PAC's form, or their request), or the preset's default.
export type SetBy = "you" | "default";
export type StageKey = "records" | "dispersion" | "inversion" | "petro";
export type ModelName = "best" | "smooth_best" | "median" | "smooth_median" | "ensemble";

export interface RunEntry {
  folder: string;
  run_id: string | null;
  started_at: string | null;
  mode: string | null;
  windows: number;
  /** Receivers per window; null: not said (the older layout). */
  window_length: number | null;
}

export interface ProfileRuns {
  profile: string;
  records: boolean;
  runs: RunEntry[];
}

export interface Setting {
  key: string;
  label: string;
  value: string; // what to read first: "6 m"
  detail: string; // what goes with it: "5 receivers"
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
  xmid: number;
  first: number;
  last: number;
}

export interface RunCard {
  folder: string;
  profile: string;
  run_id: string | null;
  mode: string | null;
  started_at: string | null;
  finished_at: string | null;
  records: boolean;
  settings: Setting[];
  stages: StageCount[];
  // Its units saved without their report (a run from before its units' reports), and the
  // line's products not saved since its windows changed, in words: the Measure job saves them.
  unmeasured: number;
  unsaved: string[];
  receivers: number[];
  sources: Record<string, number>;
  windows: LineWindow[];
  // The shots a window stacks: from, to this far from its middle (to null: any distance).
  reach: [number, number | null] | null;
}

export type Use = "used" | "part" | "excluded" | "failed" | "inside" | "near" | "far" | "traces";

export interface Shot {
  name: string;
  x: number;
  use: Use;
  why: string;
  receivers: number | null;
}

export interface Sentence {
  mark: Mark;
  text: string;
  detail?: string; // the whole of it, on hover, when the text is its short form
}

export interface WindowSources {
  key: string;
  xmid: number;
  first: number;
  last: number;
  receivers: number;
  passive: boolean;
  stacked: number;
  shots: Shot[];
  sentences: Sentence[];
}

/** A part of a unit said apart (a window's image, its curve): its state, or picked by hand. */
export type PartState = Status | "hand";

export interface Cell {
  key: string;
  x: number | null;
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
  x: number | null;
  windows: string[];
  excluded_traces: number[];
}

export interface VsLayer {
  vs_min: number;
  vs_max: number;
  vs_perturb_std: number;
  vs_fixed?: number | null; // fixed at this value: not sampled
}

export interface ThicknessLayer {
  thickness_min: number;
  thickness_max: number;
  thickness_perturb_std: number;
  thickness_fixed?: number | null; // fixed at this value: not sampled
}

export interface InversionParameters {
  layering?: "free" | "fixed"; // older runs: the layers given
  free?: {
    vs_min: number | null;
    vs_max: number | null;
    depth_min?: number | null;
    depth_max: number | null;
    max_layers: number;
  };
  max_vs_drop?: number;
  n_layers: number;
  vs_layers: VsLayer[];
  thickness_layers: ThicknessLayer[];
  n_iterations: number;
  n_burnin_iterations: number;
  n_chains: number;
}

export interface BandFit {
  wavelength_m: [number, number];
  n_points: number;
  misfit: number | null;
  residual: number | null;
}

export interface ModelFit {
  model: string;
  misfit: number | null;
  n_missing: number;
  bands: BandFit[];
  lowest_missing_hz: number | null;
}

export interface BoundShare {
  parameter: string;
  bound: "min" | "max";
  value: number;
  share: number;
}

export interface ShearVelocityProfile {
  model: ModelName;
  top_depths: number[];
  shear_velocities: number[];
  // The kept models' 10th and 90th percentiles at each depth (none without them), and their
  // relative uncertainty U = (P90 - P10) / (2 P50) (%).
  spread_depths: number[];
  spread_low_shear_velocities: number[];
  spread_high_shear_velocities: number[];
  shear_velocity_uncertainties: number[];
  // %, per `interface_depth_step` m from the surface down: the share of the kept models placing
  // a layer boundary there.
  interface_shares: number[];
  interface_depth_step: number;
  max_depth: number;
  informed_depth: number | null;
  max_half_space_depth: number;
}

/** A window's picked curve and the one its model gives back: of one wave's mode, by its velocity
 * type. */
export interface FitCurve {
  wave_type: WaveType;
  velocity_type: VelocityType;
  mode: number;
  observed_frequencies: number[];
  observed_velocities: number[];
  /** Empty without them. */
  observed_velocity_stds: number[];
  predicted_frequencies: number[];
  predicted_velocities: number[];
  /** The kept models' curves at the picked frequencies: their 10th and 90th percentiles. Empty for an
   * older inversion, or a petrophysical one. */
  spread_frequencies?: number[];
  spread_low_velocities?: number[];
  spread_high_velocities?: number[];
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
  step_unit?: string; // "%": relative to the value (the layers chosen by the data)
}

export type FigureName = "marginals" | "density_curves" | "dispersion_image" | "chains";

export interface InversionCard extends Card {
  inverted: boolean;
  parameters: InversionParameters | null;
  tuning: [number, number][];
  step_factor: number | null;
  acceptance: number[];
  /** When the data chose the layers: each move's acceptance (%) and relative step (%), the
   * chains' medians, and the exchanges between tempered copies (%). */
  moves?: Record<string, number>;
  move_steps?: Record<string, number>;
  exchanges?: number | null;
  samples_per_chain: number;
  convergence: Convergence[];
  fits: ModelFit[];
  at_bounds: BoundShare[];
  profile: ShearVelocityProfile | null;
  curve: FitCurve | null;
  figures: FigureName[];
}

export interface ChainTraces {
  parameter: string;
  step: number;
  chains: number[][];
}

export interface Marginal {
  parameter: string;
  low: number;
  high: number;
  counts: number[][];
}

export interface Chains {
  traces: ChainTraces[];
  marginals: Marginal[];
}

export interface SoilColumn {
  soils: string[];
  thicknesses_m: number[];
  ns: number[];
  water_table_m: number;
}

export interface PetroCard extends Card {
  model: string | null;
  column: SoilColumn | null;
  curve: FitCurve | null;
  fit: ModelFit | null;
  gaps: string[];
}
