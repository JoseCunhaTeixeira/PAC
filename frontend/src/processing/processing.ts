import { API, type Dispersion, type Muting } from "../api";
import { bound, sameTime } from "../kit/numbers";
import { useJson } from "../kit/useJson";
import type {
  SchemaLineProcessing as LineProcessing,
  SchemaPreset as Preset,
  SchemaWindowing as Windowing,
} from "../schema";

// sigpipe's processing of a line, as the computing form edits it: its mode, its windowing and two
// pipelines of typed steps, the records' (run once on each whole record) and the windows' (run on
// each window's records). A step is its kind (`step`) and its settings; a form's stage switches
// between the kinds of one of them (a filter, a stacking) and keeps the values of every kind. The
// form offers the stages its mode's preset holds, and a run's own (see stagesOf).

export type Step = LineProcessing["records"]["steps"][number];

/** `mode`'s preset (GET /presets/{mode}): null while it loads; `error` what failed. */
export function usePreset(mode: string) {
  const { data, error } = useJson<Preset>(`${API}/presets/${mode}`);
  return { preset: data, error };
}

/** A stage's form state: the kind of step it is on (`step`, "none" when off) and the values of all
 * its kinds, so that switching kind changes `step` alone and keeps them. */
export type StageState = { step: string };

// A bound may be empty (null, or NaN in its field): none, no stand-in value.
export type MutingState = StageState & Muting;
// Empty (null, or NaN once emptied): 0, no shift.
export interface TriggerState extends StageState { trigger_time_s: number | null; }
// A top left empty (null, or NaN once emptied) is sigpipe's own: the filter's, the whitening's.
export interface FilteringState extends StageState { min_frequency_hz: number; max_frequency_hz: number | null; order: number; }
export interface StackingState extends StageState { coherence_power: number; root_order: number; }
export interface SelectionState extends StageState { threshold: number; min_velocity_m_per_s: number | null; max_velocity_m_per_s: number | null; flip_negatives: boolean; }
export interface WhiteningState extends StageState { min_frequency_hz: number; max_frequency_hz: number | null; taper_bandwidth_hz: number; }
export interface SlicingState extends StageState { segment_duration_s: number; segment_step_s: number | null; }
export type DispersionState = StageState & Dispersion;

/** Each stage's state, by the stage's name. */
export interface StageStates {
  shift: TriggerState;
  muting: MutingState;
  filtering: FilteringState;
  slicing: SlicingState;
  selection: SelectionState;
  whitening: WhiteningState;
  normalization: StageState;
  stacking: StackingState;
  imageStacking: StackingState;
  dispersion: DispersionState;
}

/** The kinds of step each stage switches between. The records' stages come first, in the order a
 * preset lacking them gets them (see processingOf). */
export const STAGES: Record<keyof StageStates, readonly string[]> = {
  shift: ["Shift"],
  muting: ["Mute"],
  filtering: ["FilterIIR"],
  slicing: ["SliceSegments"],
  selection: ["SelectionFK"],
  whitening: ["WhitenOnebit", "WhitenOnebitApodized"],
  normalization: ["NormalizeOnebit"],
  stacking: ["StackLinear", "StackPhaseWeighted", "StackRoot"],
  imageStacking: ["StackImagesLinear", "StackImagesRoot"],
  dispersion: ["DispersionPhaseShift"],
};

/** The first step of the processing (the records', then the windows') that is of one of `kinds`. */
function heldStep(processing: LineProcessing, kinds: readonly string[]): Step | undefined {
  return [...processing.records.steps, ...processing.windows.steps].find(({ step }) => kinds.includes(step));
}

/** A stage's form state from the preset: the defaults of all its kinds, overlaid with the preset's
 * own step of the stage. It is on that step's kind, or "none" when the preset holds none. */
export function stageOf<Stage extends keyof StageStates>(preset: Preset, stage: Stage): StageStates[Stage] {
  const kinds = STAGES[stage];
  const held = heldStep(preset.processing, kinds);
  const defaults = Object.assign({}, ...kinds.map((kind) => preset.steps[kind]));
  return { ...defaults, ...held, step: held?.step ?? "none" } as StageStates[Stage];
}

// What a field left empty is sent as, by kind of step: none (null) for a bound, a pulse of one
// sample and a band's top, which sigpipe leaves open or derives; 0 for the trigger's shift and a
// taper. Any other field is to be filled: its field says so, and the run waits for it.
const EMPTY: Record<string, Record<string, number | null>> = {
  Shift: { trigger_time_s: 0 },
  Mute: { min_time_s: null, max_time_s: null, min_velocity_m_per_s: null, max_velocity_m_per_s: null, pulse_duration_s: null, taper_sample_count: 0 },
  FilterIIR: { max_frequency_hz: null },
  SelectionFK: { min_velocity_m_per_s: null, max_velocity_m_per_s: null },
  WhitenOnebitApodized: { max_frequency_hz: null },
};

/** The step a stage's state gives: null when it is "none", else its kind with its own fields only,
 * the defaults' and the preset's step's (SelectionFK's threshold has no default). */
export function stepOf(preset: Preset, state: StageState): Step | null {
  const kind = state.step;
  if (kind === "none") return null;
  const own = heldStep(preset.processing, [kind]);
  const fields = new Set(["step", ...Object.keys(preset.steps[kind] ?? {}), ...Object.keys(own ?? {})]);
  const values: Record<string, unknown> = state;
  const empty = EMPTY[kind] ?? {};
  const sent = (field: string) =>
    field in empty && bound(values[field] as number | null) === null ? empty[field] : values[field];
  return Object.fromEntries([...fields].map((field) => [field, sent(field)])) as Step;
}

/** The stages a mode's form offers, in their order (STAGES'): a run's own (the muting with the
 * trigger's shift, where the records are shots; the filter, always), and each stage its preset
 * holds; the images stacked only where they are the shots' own (no correlation stacked the shots
 * into one virtual shot first). */
export function stagesOf(preset: Preset, shots: boolean): (keyof StageStates)[] {
  const held = (stage: keyof StageStates) => heldStep(preset.processing, STAGES[stage]) !== undefined;
  return (Object.keys(STAGES) as (keyof StageStates)[]).filter((stage) =>
    stage === "shift" || stage === "muting"
      ? shots
      : stage === "filtering"
        ? true
        : stage === "imageStacking"
          ? held(stage) && !held("stacking")
          : held(stage),
  );
}

/** A mode's form as it opens on its preset: each stage it offers (see stagesOf) on the preset's
 * step (see stageOf), a slicing's step left empty (the segment's length) when its segments are
 * end to end. */
export function formStages(preset: Preset, shots: boolean): Partial<StageStates> {
  const stages: Partial<StageStates> = Object.fromEntries(stagesOf(preset, shots).map((stage) => [stage, stageOf(preset, stage)]));
  const { slicing } = stages;
  if (slicing && slicing.segment_step_s !== null && sameTime(slicing.segment_step_s, slicing.segment_duration_s))
    stages.slicing = { ...slicing, segment_step_s: null };
  return stages;
}

/** The stages a form sends (see processingOf): the trigger's shift on and off with the muting, a
 * slicing's empty step the segment's length. */
export function sentStages(stages: Partial<StageStates>): Partial<StageStates> {
  const { shift, muting, slicing } = stages;
  return {
    ...stages,
    ...(shift && muting && mutingStages(shift, muting)),
    ...(slicing && { slicing: { ...slicing, segment_step_s: bound(slicing.segment_step_s) ?? slicing.segment_duration_s } }),
  };
}

/** The high cut sigpipe's FilterIIR keeps when none is given, as a fraction of Nyquist. */
export const IIR_MAX_FREQUENCY_NYQUIST_FRACTION = 0.95;

/** Whether the muting row keeps everything, as sigpipe refuses it: its Mute on with no time nor
 * velocity, and no record moved by its trigger (`triggerTimeS` given, else each file's in
 * `fileTriggersS`, 0 when it says none). */
export function mutesNothing(muting: MutingState, triggerTimeS: number | null, fileTriggersS: (number | null)[]): boolean {
  if (muting.step !== "Mute") return false;
  const bounds = [muting.min_time_s, muting.max_time_s, muting.min_velocity_m_per_s, muting.max_velocity_m_per_s];
  if (bounds.some((bound) => bound != null && Number.isFinite(bound))) return false;
  const given = triggerTimeS != null && Number.isFinite(triggerTimeS) ? triggerTimeS : null;
  return fileTriggersS.every((fileS) => sameTime(given ?? fileS ?? 0, 0));
}

/** The muting row's two stages, on and off together: the mute, and the trigger's shift with it. */
export function mutingStages(trigger: TriggerState, muting: MutingState): Pick<StageStates, "shift" | "muting"> {
  return { shift: { ...trigger, step: muting.step === "none" ? "none" : "Shift" }, muting };
}

/** A windowing as sigpipe takes it: a shot distance left empty is none. */
export function windowingOf(windowing: Windowing): Windowing {
  return { ...windowing, min_distance_m: bound(windowing.min_distance_m), max_distance_m: bound(windowing.max_distance_m) };
}

/** The processing a form sends: the preset's, with the form's windowing and the step each stage
 * gives. A stage the preset holds replaces its step in place, or removes it when it is "none", so
 * that a stage switched off then on goes back to its place (the preset is always the template,
 * never an edited processing). A stage the preset does not hold (a run's own: the muting, the
 * filter) is inserted in the records, the shift first, the others just before the first Save,
 * after the detrends. */
export function processingOf(preset: Preset, windowing: Windowing, states: Partial<StageStates>): LineProcessing {
  const { processing } = preset;
  const stages = (Object.keys(STAGES) as (keyof StageStates)[]).flatMap((name) => {
    const state = states[name];
    return state ? [{ kinds: STAGES[name], step: stepOf(preset, state) }] : [];
  });
  const replaced = (steps: Step[]) =>
    steps.flatMap((held) => {
      const stage = stages.find(({ kinds }) => kinds.includes(held.step));
      return stage === undefined ? [held] : stage.step === null ? [] : [stage.step];
    });

  let records = replaced(processing.records.steps);
  for (const { kinds, step } of stages) {
    if (step === null || heldStep(processing, kinds)) continue;
    const save = records.findIndex(({ step: kind }) => kind === "Save");
    const at = step.step === "Shift" ? 0 : save === -1 ? records.length : save;
    records = [...records.slice(0, at), step, ...records.slice(at)];
  }

  return {
    ...processing,
    windowing: windowingOf(windowing),
    records: { ...processing.records, steps: records },
    windows: { ...processing.windows, steps: replaced(processing.windows.steps) },
  };
}

/** The band a filter or a tapered whitening keeps: its low and high cuts, when the state is on
 * `kind` and both are numbers. A top left empty is sigpipe's own, not known here. */
export function bandOf(
  state: { step: string; min_frequency_hz: number; max_frequency_hz: number | null },
  kind: string,
): [number, number] | undefined {
  const highFrequencyHz = bound(state.max_frequency_hz);
  return state.step === kind && Number.isFinite(state.min_frequency_hz) && highFrequencyHz !== null && highFrequencyHz > state.min_frequency_hz
    ? [state.min_frequency_hz, highFrequencyHz]
    : undefined;
}
