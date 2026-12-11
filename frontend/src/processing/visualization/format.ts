import { num, pct, plural, POSITION_MARGIN_M } from "../../kit/numbers";
import type {
  SchemaMeasure as Measure,
  SchemaProfileRuns as ProfileRuns,
  SchemaRunEnd as RunEnd,
  SchemaRunEntry as RunEntry,
  SchemaSetBy as SetBy,
  SchemaStageKey as StageKey,
  SchemaStatus as Status,
} from "../../schema";

// How Visualization says things: the measures (a name a geophysicist reads, what it is on its
// hover, and the value in the unit it is judged in), dates, and who set a setting.

// Each measure's name, then what it is, a line each.
const METRICS: Record<string, [string, string]> = {
  // A record's signal
  dead_traces: ["Dead traces", "Traces with almost no signal"],
  clipped_traces: ["Clipped traces", "Traces cut at the recorder's largest value"],
  nan_traces: ["Traces with NaN samples", "Traces holding samples that are not numbers"],
  rms_outliers: [
    "Traces too weak or too loud",
    "Amplitude off the decay with distance from the shot\nReported only: the receivers are judged over the whole line",
  ],
  snr_db: [
    "Median SNR",
    "The surface waves against the noise after them\nThe median over the traces the waves reach\nIn the band the dispersion images use",
  ],
  usable_band_hz: ["Usable band width", "The frequencies where the surface waves stand clearly over the noise"],
  lateral_coherence: [
    "Coherence of neighbouring traces",
    "How alike neighbouring traces are where the surface waves arrive\nTheir median correlation: 1 when identical",
  ],
  trigger_error_s: [
    "Trigger error",
    "The shot time read from the first breaks, against the record's time zero\nJudged on a muted record only: its mute starts at time zero",
  ],
  trigger_scatter_s: [
    "Scatter of the first breaks",
    "How far the first breaks stray from a straight line\nLarge when the delay differs from trace to trace",
  ],
  pulse_s: ["Shot pulse length", "How long the shot's energy lasts after its first break\nOn the traces nearest the shot"],
  spectral_outliers: [
    "Traces with an unusual spectrum",
    "A spectrum unlike their neighbours': a gain, a response or a dead band of their own\nReported only: the receivers are judged over the whole line",
  ],
  // A dispersion image
  coherent_columns: ["Coherent frequencies", "The share of the image's frequencies whose peak stands over the background"],
  ridge_at_min_velocity_fraction: [
    "Peaks at the lowest velocity",
    "The share of the coherent frequencies peaking at the image's lowest velocity\nIts velocities may start too high",
  ],
  ridge_at_max_velocity_fraction: [
    "Peaks at the highest velocity",
    "The share of the coherent frequencies peaking at the image's highest velocity\nIts velocities may stop too low",
  ],
  band_at_min_frequency: [
    "Coherent band at the lowest frequency",
    "The coherent band reaches the image's lowest frequency\nIt may go on below it",
  ],
  band_at_max_frequency: [
    "Coherent band at the highest frequency",
    "The coherent band reaches the image's highest frequency\nIt may go on above it",
  ],
  competing_ridges: [
    "Frequencies with a second ridge",
    "The share of the coherent frequencies with a second peak of similar strength\nA higher mode or another wave",
  ],
  background: ["Background level", "The image away from its ridge, against the ridge's peak\n0 when clean, 1 as strong as the ridge"],
  stripes: ["Background stripes", "How much that level jumps from a frequency to the next\n0 when even"],
  band_fraction_of_usable: [
    "Coherent band / usable band",
    "The coherent band's width over the records' usable band, within the image's frequencies",
  ],
  // A passive window's segments, by its FK selection
  fk_segments: ["Segments judged", "The window's noise segments the FK selection judged"],
  stack_count: [
    "Stacks",
    "The window's stacked correlations: one, or two where its shots are not at the same distances on its two sides (each on its own virtual shot)",
  ],
  fk_kept: ["Segments kept", "The share of the segments the FK selection kept"],
  fk_flipped: ["Segments flipped", "Segments whose waves travel the other way, turned before stacking"],
  // A curve
  sharpness: ["Sharpness", "How narrow the ridge is, against a plane wave's through the window\n1 when as narrow"],
  prominence: ["Prominence", "How much the ridge stands over the rest of its frequency, against a plane wave's"],
  on_data_fraction: ["Points on the ridge's top", "The share of the picked points at their frequency's brightest value, within 10 %"],
  constant_wavelength_fraction: [
    "Points at constant wavelength",
    "The share of the points where velocity grows like frequency\nA wavelength set by the window, not by the ground",
  ],
  point_count: ["Points picked", "The points of the pick kept on its ridge"],
  aliased_fraction: [
    "Points in the aliasing zone",
    "The share of the curve's points at wavelengths under twice the receiver spacing",
  ],
  beyond_reach_fraction: [
    "Points beyond the window's reach",
    "The share of the curve's points at wavelengths over three window lengths",
  ],
  curve_points: ["Points of the curve", "The pick resampled by wavelength: what the inversion fits"],
  wavelength_ratio: ["Longest / shortest wavelength", "How wide a range of wavelengths the curve spans"],
  max_jump: ["Largest step", "The largest velocity step from a point to the next, relative\nA jump to another mode"],
  air_wave_fraction: ["Points at the air wave's speed", "The share of the points near 340 m/s: the air wave, not the ground"],
  trend: ["Normal dispersion", "The rank correlation of velocity with wavelength\nAbove 0 when velocity grows with wavelength"],
  uncertainty: ["Median uncertainty", "The points' velocity uncertainty over their velocity, the median"],
  near_offset_m: [
    "Nearest shot",
    "The distance from the window's receivers to its nearest shot\nNearer than half the longest wavelength, the long wavelengths may read slow (near field)",
  ],
  // A seismic model
  normalized_rms_short: ["Misfit, short wavelengths", "The model's curve against the picked points at the shortest wavelengths\nIn uncertainties: under 1 within them"],
  normalized_rms_middle: ["Misfit, middle wavelengths", "The model's curve against the picked points at the middle wavelengths\nIn uncertainties: under 1 within them"],
  normalized_rms_long: ["Misfit, long wavelengths", "The model's curve against the picked points at the longest wavelengths\nIn uncertainties: under 1 within them"],
  residual_short: ["Residual, short wavelengths", "(modeled − picked) / modeled, the median over those points"],
  residual_middle: ["Residual, middle wavelengths", "(modeled − picked) / modeled, the median over those points"],
  residual_long: ["Residual, long wavelengths", "(modeled − picked) / modeled, the median over those points"],
  normalized_rms_layered: ["Misfit of the layered median", "The layered median's curve against every picked point"],
  rhat: ["Chains' agreement (R-hat)", "How well the chains agree on Vs at the depths watched: 1 when they agree\nThe worst over those depths"],
  acceptance: ["Moves accepted", "The share of the moves the chains accepted, the median"],
  ess: ["Effective samples", "The independent samples the chains hold, the fewest over the depths watched"],
  autocorrelation: [
    "Lag-1 autocorrelation",
    "How much each sample repeats the one before it, the most over the depths watched",
  ],
  sample_count_per_chain: ["Samples per chain", "The models each chain keeps after its burn-in"],
  at_bound: [
    "Samples at a bound",
    "The share of a parameter's samples at the edge of its allowed range, the most over the parameters",
  ],
  informed_depth_m: ["Depth informed", ""],
  contrast: [
    "Least contrast between layers",
    "The smallest Vs difference between adjacent layers of the layered median, over their mean",
  ],
  // A soil column
  water_table_depth_m: ["Water table", "The depth to water in the soil column"],
  low_frequency_extension_hz: [
    "Pick extended at low frequencies",
    "How far the pick was extended by a straight line down to the Silex model's lowest frequency\nThe model takes a curve over its whole band",
  ],
  high_frequency_extension_hz: [
    "Pick extended at high frequencies",
    "How far the pick was extended by a straight line up to the Silex model's highest frequency\nThe model takes a curve over its whole band",
  ],
};
// The inversion's models, as the figures name them.
/** What the depth informed is, as its hovers say it (sigpipe's informed_depth_m). */
export const DEPTH_INFORMED_TIP =
  "From the surface down to where the models' Vs uncertainty goes over 25 %\n" +
  "The jumps at the layers' interfaces aside\n" +
  "Deeper, veiled: the data no longer constrain Vs";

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
  signal: "Signal",
  spectrum: "Spectrum",
  selection: "FK selection",
  image: "Image",
  curve: "Curve",
  fit: "Fit to the curve",
  chains: "Chains",
  model: "Model",
  soil: "Soil column",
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

/** The title of the measures of one thing measured, at `stage`. */
export function objectTitle(of: string, stage?: StageKey): string {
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

/** The metric's limit in words: "at most 1.1", "at least 400 m/s", "at most 0", "within
 * ±10 ms" (two_sided: judged by its size whichever its sign); "no limit" when it is reported
 * only. */
export function metricLimit(metric: Measure): string {
  if (metric.threshold == null || metric.bound == null) return "no limit";
  if (metric.kind === "boolean") return "not allowed";
  const limit = metricValue(metric, metric.threshold);
  if (metric.kind === "two_sided") return `within ±${limit}`;
  return `${metric.bound === "max" ? "at most" : "at least"} ${limit}`;
}

// The chains' series, as sigpipe names them (sigpipe.objects.inversion.chains).
const DEPTH_SERIES_PREFIX = "shear_velocity_m_per_s_at_";
const LAYER_SHEAR_VELOCITY_PREFIX = "shear_velocity_m_per_s_of_layer_";
const LAYER_THICKNESS_PREFIX = "thickness_m_of_layer_";

/** An inversion parameter's name (a chains' series) as the figures say it:
 * shear_velocity_m_per_s_of_layer_1 as Vs1, thickness_m_of_layer_1 as H1. */
export function parameterLabel(name: string, unit = true): string {
  // Vs at a depth ("shear_velocity_m_per_s_at_2.5_m"), what the chains are judged on.
  if (name.startsWith(DEPTH_SERIES_PREFIX))
    return `Vs at ${name.slice(DEPTH_SERIES_PREFIX.length, -"_m".length)} m${unit ? " [m/s]" : ""}`;
  if (name.startsWith(LAYER_SHEAR_VELOCITY_PREFIX))
    return `Vs${name.slice(LAYER_SHEAR_VELOCITY_PREFIX.length)}${unit ? " [m/s]" : ""}`;
  if (name.startsWith(LAYER_THICKNESS_PREFIX)) return `H${name.slice(LAYER_THICKNESS_PREFIX.length)}${unit ? " [m]" : ""}`;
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
  relocate: ["Relocate", "An interface drawn anew between its neighbours"],
  shear_velocity: ["Vs", "A layer's own Vs"],
  noise_factor: ["Noise factor", "The factor on the picks' uncertainties"],
  shift: ["Shift", "Every Vs together"],
  stretch: ["Stretch", "Every depth together"],
};

/** A move of the chains in words, then what it is; one the sampler names otherwise, its name. */
export function moveWords(move: string): [string, string] {
  return MOVES[move] ?? [move, ""];
}

/** The half-space's own series among the layers given (`layerCount` of them, the half-space
 * the last): its Vs. */
export const halfSpaceSeries = (layerCount: number) => `${LAYER_SHEAR_VELOCITY_PREFIX}${layerCount}`;

// Who set a setting, as the card tags it.
export const ORIGIN_LABELS: Record<SetBy, string> = { you: "User", workflow: "Workflow", default: "Default" };

export const STATUS_LABELS: Record<Status, string> = {
  pass: "within limits",
  note: "beyond limits",
  fail: "not used",
  none: "—",
};

/** A run's start, as its selector and header show it: "26 Sep 2026, 15:13". */
export function runDate(iso: string): string {
  const date = new Date(iso);
  return date.toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

/** A run's state in words where it is not one that completed: being computed, stopped, failed,
 * or ended without a word (its end never written, nothing computing it: its process killed). */
export function runState(beingComputed: boolean, ended: RunEnd | null | undefined): string | null {
  if (beingComputed) return "being computed";
  return ended === "completed" ? null : (ended ?? "ended without a word");
}

/** A run in a selector: when, how many windows, its state where it did not complete (runState);
 * a run being computed, its windows so far (its folder alone until its run.json is written). */
export function runLabel(run: RunEntry): string {
  if (run.being_computed && run.started_at === null) return `${run.folder} · being computed`;
  if (run.to_convert || run.started_at === null) return `${run.folder} · from an earlier PAC, to convert`;
  const windows = `${plural(run.window_count, "window")} of ${run.window_receiver_count} receivers${run.being_computed ? " so far" : ""}`;
  const state = runState(run.being_computed, run.ended);
  return `${runDate(run.started_at)} · ${windows}${state ? ` · ${state}` : ""}`;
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
        : "Ended without a word, its process killed before it said how";
  return `${how}: the windows that finished are kept.`;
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

/** The run a page works on: `folder` while it is listed, else (none chosen yet, or erased since)
 * the newest run (none: undefined). */
export function listedOrNewest(profiles: ProfileRuns[], folder: string): string | undefined {
  return profiles.some((one) => one.runs.some((run) => run.folder === folder)) ? folder : newestRun(profiles)?.folder;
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

export function capitalized(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}
