import { num, pct, plural, POSITION_MARGIN_M } from "../../kit/numbers";
import { capitalized } from "../../kit/tips";
import type {
  SchemaMeasure as Measure,
  SchemaProfileRuns as ProfileRuns,
  SchemaRunEnd as RunEnd,
  SchemaRunEntry as RunEntry,
  SchemaStageKey as StageKey,
  SchemaStatus as Status,
} from "../../schema";

// How Visualization says things: the measures (a name a geophysicist reads, what it is on its
// hover, and the value in the unit it is judged in), dates, and who set a setting.

// Each measure's name, then what it is, a line each.
const METRICS: Record<string, [string, string]> = {
  // A record's signal
  dead_traces: ["Dead traces", "Traces with almost no signal"],
  clipped_traces: ["Clipped traces", "Traces cut at the recorder's maximum"],
  nan_traces: ["NaN traces", "Traces with not-a-number samples"],
  rms_outliers: [
    "Amplitude outliers",
    "Amplitude off the decay with distance\nReported only. Receivers are judged over the whole line",
  ],
  snr_db: [
    "Median SNR",
    "Surface waves against the noise after them\nMedian over the traces they reach, in the band the images use",
  ],
  usable_band_hz: ["Usable band width", "Frequencies where waves stand over the noise"],
  lateral_coherence: [
    "Trace coherence",
    "How alike neighboring traces are\nMedian correlation, 1 when identical",
  ],
  trigger_error_s: [
    "Trigger error",
    "Shot time from the first breaks\nAgainst time zero. Judged on muted records only",
  ],
  trigger_scatter_s: [
    "First-break scatter",
    "Distance of first breaks from a straight line\nLarge if the delay varies between traces",
  ],
  pulse_s: ["Shot pulse length", "How long the shot's energy lasts\nAfter the first break, on the nearest traces"],
  spectral_outliers: [
    "Spectrum outliers",
    "Spectrum unlike that of neighboring traces\nReported only. Receivers are judged over the whole line",
  ],
  // A dispersion image
  coherent_columns: ["Coherent frequencies", "Fraction of frequencies peaking over the background"],
  ridge_at_min_velocity_fraction: [
    "Lowest-velocity peaks",
    "Coherent frequencies peaking at the lowest velocity\nThe velocities may start too high",
  ],
  ridge_at_max_velocity_fraction: [
    "Highest-velocity peaks",
    "Coherent frequencies peaking at the highest velocity\nThe velocities may stop too low",
  ],
  band_at_min_frequency: [
    "Band at lowest frequency",
    "Coherent band reaches the lowest frequency\nIt may go on below it",
  ],
  band_at_max_frequency: [
    "Band at highest frequency",
    "Coherent band reaches the highest frequency\nIt may go on above it",
  ],
  competing_ridges: [
    "Competing ridges",
    "Coherent frequencies with a similar second peak\nA higher mode or another wave",
  ],
  background: ["Background level", "Image level away from the ridge\n0 when clean, 1 when as strong as the ridge"],
  stripes: ["Background stripes", "How much the level jumps between frequencies\n0 when even"],
  band_fraction_of_usable: [
    "Usable band coherent",
    "Fraction of the usable band where the image is coherent\nWithin the image's frequencies",
  ],
  // A passive window's segments, by its FK selection
  fk_segments: ["Segments judged", "Noise segments the FK selection judged"],
  stack_count: [
    "Stacks",
    "Stacked correlations in the window\nTwo when shots sit at different distances on each side",
  ],
  fk_kept: ["Segments kept", "Fraction of segments the FK selection kept"],
  fk_flipped: ["Segments flipped", "Segments turned before stacking\nTheir waves travel the other way"],
  // A curve
  sharpness: ["Sharpness", "How narrow the ridge is\nAgainst a plane wave's, 1 when as narrow"],
  prominence: ["Prominence", "How much the ridge stands out\nAt its frequency, against a plane wave"],
  on_data_fraction: [
    "On-ridge points",
    "Points within 10 % of their frequency's peak velocity\nMargin widens at long wavelengths, 25 % at most",
  ],
  constant_wavelength_fraction: [
    "Constant-wavelength points",
    "Points where velocity grows like frequency\nSet by the window, not by the ground",
  ],
  point_count: ["Points picked", "Pick points kept on the ridge"],
  aliased_fraction: [
    "Aliased points",
    "Points at wavelengths under twice the receiver spacing",
  ],
  beyond_reach_fraction: [
    "Points beyond reach",
    "Points at wavelengths beyond the window's reach",
  ],
  curve_points: ["Curve points", "Pick resampled by wavelength\nWhat the inversion fits"],
  wavelength_ratio: ["Wavelength ratio", "Longest over shortest wavelength of the curve"],
  max_jump: ["Largest step", "Largest relative velocity step between points\nA jump to another mode"],
  air_wave_fraction: ["Air-wave points", "Points near the air wave's 340 m/s"],
  trend: ["Normal dispersion", "Rank correlation of velocity with wavelength\nAbove 0 if velocity grows with wavelength"],
  uncertainty: ["Median uncertainty", "Median of velocity uncertainty over velocity"],
  near_offset_m: [
    "Nearest shot",
    "Distance from the window to its nearest shot\nUnder half the longest wavelength, long wavelengths may read slow (near field)",
  ],
  // A seismic model
  normalized_rms_short: ["Misfit, short wavelengths", "Model curve against the picks, shortest wavelengths\nIn uncertainties. Under 1 is within them"],
  normalized_rms_middle: ["Misfit, middle wavelengths", "Model curve against the picks, middle wavelengths\nIn uncertainties. Under 1 is within them"],
  normalized_rms_long: ["Misfit, long wavelengths", "Model curve against the picks, longest wavelengths\nIn uncertainties. Under 1 is within them"],
  residual_short: ["Residual, short wavelengths", "Median of (modeled − picked) / modeled"],
  residual_middle: ["Residual, middle wavelengths", "Median of (modeled − picked) / modeled"],
  residual_long: ["Residual, long wavelengths", "Median of (modeled − picked) / modeled"],
  normalized_rms_layered: ["Layered median misfit", "Layered median's curve against all picks"],
  rhat: ["Chain agreement (R-hat)", "How well the chains agree on Vs\n1 when they agree, at the worst depth watched"],
  acceptance: ["Moves accepted", "Median fraction of moves the chains accepted"],
  ess: ["Effective samples", "Independent samples the chains hold\nThe fewest over the depths watched"],
  autocorrelation: [
    "Lag-1 autocorrelation",
    "How much each sample repeats the one before\nThe most over the depths watched",
  ],
  sample_count_per_chain: ["Samples per chain", "Models each chain keeps after burn-in"],
  at_bound: [
    "Samples at a bound",
    "Samples at the edge of a parameter's range\nThe most over the parameters",
  ],
  informed_depth_m: ["Depth informed", ""],
  contrast: [
    "Least layer contrast",
    "Smallest Vs difference between adjacent layers\nOver their mean, in the layered median",
  ],
  // A soil column
  water_table_depth_m: ["Water table", "Depth to water in the soil column"],
  low_frequency_extension_hz: [
    "Low-frequency extension",
    "Pick extension down to the model's lowest frequency\nA straight line, as the model needs its whole band",
  ],
  high_frequency_extension_hz: [
    "High-frequency extension",
    "Pick extension up to the model's highest frequency\nA straight line, as the model needs its whole band",
  ],
};
// The inversion's models, as the figures name them.
/** What the depth informed is, as its hovers say it (sigpipe's informed_depth_m). */
export const DEPTH_INFORMED_TIP =
  "Down to where Vs uncertainty passes 25 %\n" +
  "Jumps at layer interfaces are ignored\n" +
  "Deeper, the model is veiled. The data no longer constrain Vs";

/** Whether the data inform a model only down to above its bottom (`bottomDepthM`, m): its depth
 * informed (`informedDepthM`, m; null: the whole model) shallower by more than POSITION_MARGIN_M. */
export const informedAbove = (informedDepthM: number | null, bottomDepthM: number): boolean =>
  informedDepthM !== null && informedDepthM < bottomDepthM - POSITION_MARGIN_M;

export const MODEL_LABELS: Record<string, string> = {
  ensemble: "median of the ensemble",
  median: "median, layered",
  smooth_median: "median, smooth",
  best: "best, layered",
  smooth_best: "best, smooth",
};

// The things measured, titled within a card's measures when it holds several; a window's signal
// is its stacked correlations (the virtual shot's).
const OBJECT_TITLES: Record<string, string> = {
  windows: "Windows",
  shots: "Shots",
  records: "Records",
  signal: "Signal",
  spectrum: "Spectrum",
  selection: "FK selection",
  image: "Image",
  curve: "Curve",
  fit: "Fit to the curve",
  chains: "Chains",
  model: "Model",
  soil: "Soil column",
  paco: "PACo's checks",
};
const STAGE_OBJECTS: Partial<Record<StageKey, Record<string, string>>> = {
  dispersion: { signal: "Stacked correlations", spectrum: "Their spectrum" },
};

/** A window's stack of correlations (or `what` of it a table measures), titled by its virtual
 * shot (`sourceM`, m; null: not said): where its correlations' source is (a passive-active
 * window's far stack on its last receiver). */
export function stackTitle(sourceM: number | null | undefined, what = "Stacked correlations"): string {
  return sourceM == null ? what : `${what} · virtual shot at ${num(sourceM)} m`;
}

// A mode's name, as sigpipe names it (mode_name: rayleigh_0), its curve's table titled by it.
const MODE_NAME = /^[a-z]+_\d+$/;

/** The title of the rows of one thing measured or said, at `stage`: a curve's, its mode's name. */
export function objectTitle(of: string, stage?: StageKey): string {
  if (MODE_NAME.test(of)) return of;
  return (stage ? STAGE_OBJECTS[stage]?.[of] : undefined) ?? OBJECT_TITLES[of] ?? capitalized(of);
}

function metricWords(name: string): [string, string] {
  return METRICS[name] ?? [name.replaceAll("_", " "), ""];
}

export function metricLabel(name: string): string {
  return metricWords(name)[0];
}

/** What a measure is, on its name's hover, a line a fact: its name is said beside it. */
export function metricTip(name: string): string {
  if (name === "informed_depth_m") return DEPTH_INFORMED_TIP;
  return metricWords(name)[1];
}

/** Whether a measure has a value to judge: measured, or all of it (a whole_model measure's
 * none: informed to the model's bottom). */
export function measured(metric: Measure): boolean {
  return metric.value != null || metric.kind === "whole_model";
}

/** A measure's value (or threshold) as it is judged, with its unit, read by its kind (sigpipe's):
 * a fraction as a percentage, a boolean (1 or 0) as yes or no. */
export function metricValue(metric: Measure, value: number | null = metric.value): string {
  if (value == null) return metric.kind === "whole_model" ? "the whole model" : "not measured";
  if (metric.kind === "boolean") return value ? "yes" : "no";
  // A fraction to two significant digits: whole percents from 10 %, a small one never 0 when some
  // are (the fk selection's 1 segment of 2736: 0.04 %).
  if (metric.kind === "fraction") return pct(value, 2);
  if (metric.unit === "s") return `${num(value * 1_000)} ms`;
  return metric.unit ? `${num(value)} ${metric.unit}` : num(value);
}

// A Checks row's limit where it has none (a measure reported only, a fact): the dash of PAC's
// tables for nothing.
export const NO_LIMIT = "—";

/** The metric's limit in words: "at most 1.1", "at least 400 m/s", "at most 0", "within
 * ±10 ms" (two_sided: judged by its size whichever its sign); NO_LIMIT when it is reported
 * only. */
export function metricLimit(metric: Measure): string {
  if (metric.threshold == null || metric.bound == null) return NO_LIMIT;
  if (metric.kind === "boolean") return "not allowed";
  const limit = metricValue(metric, metric.threshold);
  if (metric.kind === "two_sided") return `within ±${limit}`;
  return `${metric.bound === "max" ? "at most" : "at least"} ${limit}`;
}

// The chains' series, as sigpipe names them (sigpipe.objects.inversion.chains).
const DEPTH_SERIES_PREFIX = "shear_velocity_m_per_s_at_";
const LAYER_SHEAR_VELOCITY_PREFIX = "shear_velocity_m_per_s_of_layer_";
const LAYER_THICKNESS_PREFIX = "thickness_m_of_layer_";

/** An inversion parameter's name (a chains' series) as PAC's axes say it, its unit in
 * parentheses: shear_velocity_m_per_s_of_layer_1 as Vs1 (m/s), thickness_m_of_layer_1 as H1 (m). */
export function parameterLabel(name: string, unit = true): string {
  // Vs at a depth ("shear_velocity_m_per_s_at_2.5_m"), what the chains are judged on.
  if (name.startsWith(DEPTH_SERIES_PREFIX))
    return `Vs at ${name.slice(DEPTH_SERIES_PREFIX.length, -"_m".length)} m${unit ? " (m/s)" : ""}`;
  if (name.startsWith(LAYER_SHEAR_VELOCITY_PREFIX))
    return `Vs${name.slice(LAYER_SHEAR_VELOCITY_PREFIX.length)}${unit ? " (m/s)" : ""}`;
  if (name.startsWith(LAYER_THICKNESS_PREFIX)) return `H${name.slice(LAYER_THICKNESS_PREFIX.length)}${unit ? " (m)" : ""}`;
  if (name === "layer_count") return "Layers";
  if (name === "noise_factor") return "Noise factor";
  return name;
}

// The chains' moves when the data chose the layers, as the sampler names them (sigpipe's core),
// then what each is, a line.
const MOVES: Record<string, [string, string]> = {
  birth: ["Birth", "A layer added"],
  death: ["Death", "A layer removed"],
  interface: ["Interface", "An interface's own move"],
  relocate: ["Relocate", "An interface redrawn between its neighbors"],
  shear_velocity: ["Vs", "A layer's own Vs"],
  noise_factor: ["Noise factor", "The factor on the picks' uncertainties"],
  shift: ["Shift", "Every Vs together"],
  stretch: ["Stretch", "Every depth together"],
};

/** A move of the chains in words, then what it is; one the sampler names otherwise, its name. */
export function moveWords(move: string): [string, string] {
  return MOVES[move] ?? [move, ""];
}

// A step past its parameter's whole range, on its hover: what it means.
export const WHOLE_RANGE_TIP = "Past its whole range\nIts draws as good as uniform there";

/** The sampler's step: "Whole range" where it spans its parameter's (`wholeRange`), a percent
 * where it is a fraction of the value (`relative`), else in the parameter's unit. */
export function stepText(step: number | null | undefined, relative: boolean, wholeRange: boolean): string {
  if (wholeRange) return "Whole range";
  return relative && step != null ? pct(step) : num(step);
}

/** The half-space's own series among the layers given (`layerCount` of them, the half-space
 * the last): its Vs. */
export const halfSpaceSeries = (layerCount: number) => `${LAYER_SHEAR_VELOCITY_PREFIX}${layerCount}`;

export const STATUS_LABELS: Record<Status, string> = {
  pass: "Within limits",
  beyond: "Beyond limits",
  refused: "Refused",
  failed: "Failed",
  hand: "Picked by hand",
  none: "—",
};

/** A run's start, as its selector and header show it: "26 Sep 2026, 15:13"; to the second with
 * `seconds` ("26 Sep 2026, 15:13:05"). */
export function runDate(iso: string, seconds = false): string {
  const date = new Date(iso);
  return date.toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    ...(seconds && { second: "2-digit" }),
  });
}

/** A run's state in words where it is not one that completed: being computed, stopped, failed,
 * or ended without a word (its end never written, nothing computing it: its process killed). */
export function runState(beingComputed: boolean, ended: RunEnd | null | undefined): string | null {
  if (beingComputed) return "being computed";
  return ended === "completed" ? null : (ended ?? "ended unexpectedly");
}

/** A run in a selector: when (to the second with `seconds`), how many windows, its state where it
 * did not complete (runState), whether the AI agent's line replaced it; a run being computed, its
 * windows so far (its folder alone until its run.json is written). */
export function runLabel(run: RunEntry, seconds = false): string {
  if (run.being_computed && run.started_at === null) return `${run.folder} · being computed`;
  if (run.to_convert || run.started_at === null) return `${run.folder} · from an earlier PAC, to convert`;
  const windows = `${plural(run.window_count, "window")} of ${run.window_receiver_count} receivers${run.being_computed ? " so far" : ""}`;
  const state = runState(run.being_computed, run.ended);
  return `${runDate(run.started_at, seconds)} · ${windows}${state ? ` · ${state}` : ""}${run.replaced ? " · replaced" : ""}`;
}

/** The runs of a selector, each its runLabel; to the second where two read the same to the minute. */
export function runLabels(runs: RunEntry[]): string[] {
  const labels = runs.map((run) => runLabel(run));
  const twice = (label: string) => labels.filter((one) => one === label).length > 1;
  return runs.map((run, i) => (twice(labels[i]) ? runLabel(run, true) : labels[i]));
}

/** How a run that did not complete ended (`ended`, its manifest's: null, its end never written;
 * `error`, a failed run's), its finished windows kept; null for one that completed. Not for a
 * run being computed, whose end is not yet. */
export function runEnded(ended: RunEnd | null, error: string | null | undefined): string | null {
  if (ended === "completed") return null;
  const how =
    ended === "failed"
      ? `Failed${error ? ` (${error})` : ""}`
      : ended === "stopped"
        ? "Stopped before its end"
        : "Ended unexpectedly. Its process was killed";
  return `${how}. The windows that finished are kept.`;
}

/** The newest run of `profiles`, a run to convert never; undefined without one. */
// A profile's records shown alone, no run of it chosen.
export const RECORDS_ONLY = "";

export function newestRun(profiles: ProfileRuns[]): RunEntry | undefined {
  const readable = (run: RunEntry): run is RunEntry & { started_at: string } =>
    !run.to_convert && run.started_at !== null;
  return profiles
    .flatMap((one) => one.runs)
    .filter(readable)
    .sort((a, b) => b.started_at.localeCompare(a.started_at))[0];
}

/** The run a page works on: `folder` once chosen, listed or not (one erased since is said so on
 * its page, none other opened), else the newest run (none: undefined). */
export function chosenOrNewest(profiles: ProfileRuns[], folder: string): string | undefined {
  return folder || newestRun(profiles)?.folder;
}

/** What Visualization shows once run `folder` is erased: its profile's next run, else its
 * records alone (a profile with records), else, the profile leaving the list, the newest run of
 * the others (none: the first one's records). */
export function afterErasing(profiles: ProfileRuns[], folder: string): { profile: string; run: string } {
  const owner = profiles.find((one) => one.runs.some((run) => run.folder === folder));
  const next = owner?.runs.find((run) => run.folder !== folder);
  if (owner && (next || owner.record_kind !== null)) return { profile: owner.profile, run: next?.folder ?? RECORDS_ONLY };
  const others = profiles.filter((one) => one !== owner);
  const newest = newestRun(others);
  const shown = others.find((one) => newest !== undefined && one.runs.includes(newest)) ?? others[0];
  return { profile: shown?.profile ?? "", run: newest?.folder ?? RECORDS_ONLY };
}
