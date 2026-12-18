import { describe, expect, it } from "vitest";
import { bandOf, formStages, mutesNothing, mutingStages, processingOf, sentStages, stageOf, stagesOf, stepOf, windowingOf, type Step } from "./processing";
import type { SchemaLineProcessing as LineProcessing, SchemaPreset as Preset } from "../schema";

// GET /presets/{mode}, as sigpipe answers it: the defaults of each kind of step a form may switch
// to (a field without a default is absent: SelectionFK's threshold), and the mode's processing.
const steps: Preset["steps"] = {
  Shift: { step: "Shift", trigger_time_s: null },
  Mute: { step: "Mute", min_time_s: null, max_time_s: null, min_velocity_m_per_s: null, max_velocity_m_per_s: null, pulse_duration_s: null, taper_sample_count: 0 },
  FilterIIR: { step: "FilterIIR", min_frequency_hz: 0.0, max_frequency_hz: null, order: 4 },
  SelectionFK: { step: "SelectionFK", min_velocity_m_per_s: null, max_velocity_m_per_s: null, flip_negatives: false },
  WhitenOnebit: { step: "WhitenOnebit" },
  WhitenOnebitApodized: { step: "WhitenOnebitApodized", min_frequency_hz: 0.0, max_frequency_hz: null, taper_bandwidth_hz: 5.0 },
  NormalizeOnebit: { step: "NormalizeOnebit" },
  StackLinear: { step: "StackLinear" },
  StackPhaseWeighted: { step: "StackPhaseWeighted", coherence_power: 2 },
  StackRoot: { step: "StackRoot", root_order: 2 },
  StackImagesLinear: { step: "StackImagesLinear" },
  StackImagesRoot: { step: "StackImagesRoot", root_order: 2 },
};

const windowing = { receiver_count: 5, receiver_step: 1, min_distance_m: null, max_distance_m: null };
// No muting, no filter in a preset's records: those are a run's own.
const records: LineProcessing["records"] = {
  steps: [{ step: "DetrendConstant" }, { step: "DetrendLinear" }, { step: "Save" }, { step: "Plot", normalize: null }],
};
const dispersion: Step = {
  step: "DispersionPhaseShift",
  wave_type: "rayleigh",
  min_frequency_hz: 0.0,
  max_frequency_hz: 100.0,
  min_velocity_m_per_s: 1.0,
  max_velocity_m_per_s: 1_000.0,
  velocity_count: 1_000,
};

const active: Preset = {
  processing: {
    mode: "active",
    windowing,
    records,
    windows: { steps: [dispersion, { step: "StackImagesLinear" }, { step: "Plot", normalize: true }, { step: "Save" }] },
  },
  steps,
};

const passive: Preset = {
  processing: {
    mode: "passive",
    windowing,
    records,
    windows: {
      steps: [
        { step: "SliceSegments", segment_duration_s: 1.0, segment_step_s: 1.0 },
        { step: "SelectionFK", threshold: 0.2, min_velocity_m_per_s: null, max_velocity_m_per_s: null, flip_negatives: true },
        { step: "WhitenOnebit" },
        { step: "NormalizeOnebit" },
        { step: "ApodizeHanning", taper_fraction: 0.1 },
        { step: "CorrelateCross", virtual_source_index: 0, part: "causal" },
        { step: "StackPhaseWeighted", coherence_power: 2 },
        { step: "Save" },
        { step: "Plot", normalize: null },
        dispersion,
        { step: "StackImagesLinear" },
        { step: "Plot", normalize: true },
        { step: "Save" },
      ],
    },
  },
  steps,
};

const passiveActive: Preset = {
  processing: {
    mode: "passive-active",
    windowing,
    records,
    windows: {
      steps: [
        { step: "ApodizeHanning", taper_fraction: 0.1 },
        { step: "CorrelateActiveShot" },
        { step: "StackPhaseWeighted", coherence_power: 2 },
        { step: "Save" },
        { step: "Plot", normalize: null },
        dispersion,
        { step: "StackImagesLinear" },
        { step: "Plot", normalize: true },
        { step: "Save" },
      ],
    },
  },
  steps,
};

// Each stage of a form as it opens on the preset.
const activeStages = () => ({
  ...mutingStages(stageOf(active, "shift"), stageOf(active, "muting")),
  filtering: stageOf(active, "filtering"),
  dispersion: stageOf(active, "dispersion"),
  imageStacking: stageOf(active, "imageStacking"),
});
const passiveStages = () => ({
  filtering: stageOf(passive, "filtering"),
  slicing: stageOf(passive, "slicing"),
  selection: stageOf(passive, "selection"),
  whitening: stageOf(passive, "whitening"),
  normalization: stageOf(passive, "normalization"),
  stacking: stageOf(passive, "stacking"),
  dispersion: stageOf(passive, "dispersion"),
});

const kinds = (pipeline: { steps: Step[] }) => pipeline.steps.map(({ step }) => step);

describe("a mode's form", () => {
  it("offers the run's own stages and each one its preset holds", () => {
    // The muting with its trigger where there are shots, the filter always: a run's own.
    expect(stagesOf(active, true)).toEqual(["shift", "muting", "filtering", "imageStacking", "dispersion"]);
    expect(stagesOf(passiveActive, true)).toEqual(["shift", "muting", "filtering", "stacking", "dispersion"]);
    expect(stagesOf(passive, false)).toEqual(["filtering", "slicing", "selection", "whitening", "normalization", "stacking", "dispersion"]);
  });

  it("offers no stage its preset does not hold", () => {
    const steps = passive.processing.windows.steps.filter(({ step }) => step !== "SelectionFK");
    const unselected = { ...passive, processing: { ...passive.processing, windows: { steps } } };
    expect(stagesOf(unselected, false)).not.toContain("selection");
  });

  it("stacks the shots' images, and leaves the stacked correlations' images as the preset stacks them", () => {
    expect(stagesOf(active, true)).toContain("imageStacking");
    expect(stagesOf(passiveActive, true)).not.toContain("imageStacking");
    expect(stagesOf(passive, false)).not.toContain("imageStacking");
  });

  it("opens on its preset, a slicing's step left empty when the segments are end to end", () => {
    expect(formStages(active, true)).toEqual(activeStages());
    expect(formStages(passive, false)).toEqual({ ...passiveStages(), slicing: { step: "SliceSegments", segment_duration_s: 1, segment_step_s: null } });
  });

  it("sends its preset as it opens, the slicing's empty step the segment's length", () => {
    for (const [preset, shots] of [[active, true], [passiveActive, true], [passive, false]] as const)
      expect(processingOf(preset, windowing, sentStages(formStages(preset, shots)))).toEqual(preset.processing);
  });

  it("sends the trigger's shift with the muting on", () => {
    const stages = { ...formStages(active, true), muting: { ...stageOf(active, "muting"), step: "Mute" } };
    expect(sentStages(stages).shift?.step).toBe("Shift");
    expect(sentStages(formStages(active, true)).shift?.step).toBe("none");
  });
});

describe("a stage's state", () => {
  it("opens on the preset's step, over the defaults of every kind", () => {
    expect(stageOf(passive, "stacking")).toEqual({ step: "StackPhaseWeighted", coherence_power: 2, root_order: 2 });
    // The preset's values win over the defaults'.
    expect(stageOf(passive, "selection")).toEqual({
      step: "SelectionFK",
      threshold: 0.2,
      min_velocity_m_per_s: null,
      max_velocity_m_per_s: null,
      flip_negatives: true,
    });
    // A stage the preset holds nowhere is off, with its kinds' defaults.
    expect(stageOf(active, "muting")).toMatchObject({ step: "none", min_time_s: null, taper_sample_count: 0 });
  });

  it("keeps coherence_power when stacking switches to root and back", () => {
    const stacking = { ...stageOf(passive, "stacking"), coherence_power: 3 };
    const root = { ...stacking, step: "StackRoot" };
    expect(stepOf(passive, root)).toEqual({ step: "StackRoot", root_order: 2 });
    expect(stepOf(passive, { ...root, step: "StackPhaseWeighted" })).toEqual({ step: "StackPhaseWeighted", coherence_power: 3 });
  });

  it("gives no step when it is none", () => {
    expect(stepOf(passive, { ...stageOf(passive, "whitening"), step: "none" })).toBeNull();
  });

  it("sends WhitenOnebitApodized its own fields and no other kind's", () => {
    const whitening = { ...stageOf(passive, "whitening"), step: "WhitenOnebitApodized", min_frequency_hz: 5, max_frequency_hz: 40, coherence_power: 2 };
    expect(stepOf(passive, whitening)).toEqual({
      step: "WhitenOnebitApodized",
      min_frequency_hz: 5,
      max_frequency_hz: 40,
      taper_bandwidth_hz: 5,
    });
  });
});

describe("the processing sent", () => {
  it("is the preset's, with the form as it opens", () => {
    expect(processingOf(active, windowing, activeStages())).toEqual(active.processing);
    expect(processingOf(passive, windowing, passiveStages())).toEqual(passive.processing);
  });

  it("leaves neither Shift nor Mute in the records with the muting off", () => {
    const { shift, muting } = mutingStages(stageOf(active, "shift"), { ...stageOf(active, "muting"), step: "none" });
    const sent = processingOf(active, windowing, { ...activeStages(), shift, muting });
    expect(kinds(sent.records)).toEqual(["DetrendConstant", "DetrendLinear", "Save", "Plot"]);
  });

  it("puts the muting and the filter in the records, the detrends first", () => {
    const stages = {
      ...activeStages(),
      ...mutingStages(stageOf(active, "shift"), { ...stageOf(active, "muting"), step: "Mute" }),
      filtering: { ...stageOf(active, "filtering"), step: "FilterIIR" },
    };
    const sent = processingOf(active, windowing, stages);
    expect(kinds(sent.records)).toEqual(["Shift", "DetrendConstant", "DetrendLinear", "Mute", "FilterIIR", "Save", "Plot"]);
    // The windows are the preset's.
    expect(sent.windows).toEqual(active.processing.windows);
  });

  it("sends the trigger typed, 0 when left empty", () => {
    const muting = { ...stageOf(active, "muting"), step: "Mute" };
    const shiftWith = (triggerTimeS: number | null) => {
      const trigger = { ...stageOf(active, "shift"), trigger_time_s: triggerTimeS };
      return processingOf(active, windowing, { ...activeStages(), ...mutingStages(trigger, muting) }).records.steps[0];
    };
    expect(shiftWith(0.05)).toEqual({ step: "Shift", trigger_time_s: 0.05 });
    expect(shiftWith(null)).toEqual({ step: "Shift", trigger_time_s: 0 });
    expect(shiftWith(Number.NaN)).toEqual({ step: "Shift", trigger_time_s: 0 });
  });

  it("sends the mute's bounds and pulse empty as none, its taper as 0", () => {
    const muting = { ...stageOf(active, "muting"), step: "Mute", min_time_s: Number.NaN, max_velocity_m_per_s: 600, pulse_duration_s: Number.NaN, taper_sample_count: Number.NaN };
    expect(stepOf(active, muting)).toEqual({
      step: "Mute",
      min_time_s: null,
      max_time_s: null,
      min_velocity_m_per_s: null,
      max_velocity_m_per_s: 600,
      pulse_duration_s: null,
      taper_sample_count: 0,
    });
  });

  it("sends a band's top left empty as none, sigpipe's own, and a number as it is", () => {
    const open = { ...stageOf(active, "filtering"), step: "FilterIIR", min_frequency_hz: 2, max_frequency_hz: Number.NaN };
    expect(stepOf(active, open)).toEqual({ step: "FilterIIR", min_frequency_hz: 2, max_frequency_hz: null, order: 4 });
    const closed = { ...open, max_frequency_hz: 30 };
    expect(stepOf(active, closed)).toEqual({ step: "FilterIIR", min_frequency_hz: 2, max_frequency_hz: 30, order: 4 });
  });

  it("leaves a field to fill as it is, for the run to wait for", () => {
    const dispersion = { ...stageOf(active, "dispersion"), max_frequency_hz: Number.NaN };
    expect(stepOf(active, dispersion)).toMatchObject({ max_frequency_hz: Number.NaN });
  });

  it("removes the whitening when it is none, and puts it back in its place", () => {
    const whitening = stageOf(passive, "whitening");
    const off = processingOf(passive, windowing, { ...passiveStages(), whitening: { ...whitening, step: "none" } });
    expect(kinds(off.windows)).not.toContain("WhitenOnebit");
    expect(kinds(off.windows).slice(0, 3)).toEqual(["SliceSegments", "SelectionFK", "NormalizeOnebit"]);

    const on = processingOf(passive, windowing, { ...passiveStages(), whitening: { ...whitening, step: "WhitenOnebit" } });
    expect(kinds(on.windows).slice(1, 4)).toEqual(["SelectionFK", "WhitenOnebit", "NormalizeOnebit"]);
    expect(on.windows).toEqual(passive.processing.windows);
  });

  it("switches the whitening to its other kind in place", () => {
    const whitening = { ...stageOf(passive, "whitening"), step: "WhitenOnebitApodized" };
    const sent = processingOf(passive, windowing, { ...passiveStages(), whitening });
    expect(kinds(sent.windows)).toEqual(kinds(passive.processing.windows).map((kind) => (kind === "WhitenOnebit" ? "WhitenOnebitApodized" : kind)));
  });

  it("takes the preset as its template, whatever was sent before, and leaves it as it is", () => {
    const before = structuredClone(passive);
    processingOf(passive, windowing, { ...passiveStages(), whitening: { ...stageOf(passive, "whitening"), step: "none" } });
    processingOf(passive, windowing, { ...passiveStages(), filtering: { ...stageOf(passive, "filtering"), step: "FilterIIR" } });
    expect(passive).toEqual(before);
  });

  it("sends the form's windowing, a shot distance left empty as none", () => {
    const sent = processingOf(active, { receiver_count: 7, receiver_step: 2, min_distance_m: Number.NaN, max_distance_m: 40 }, activeStages());
    expect(sent.windowing).toEqual({ receiver_count: 7, receiver_step: 2, min_distance_m: null, max_distance_m: 40 });
    expect(windowingOf({ receiver_count: 7, receiver_step: 2, min_distance_m: 10, max_distance_m: Number.NaN })).toEqual({
      receiver_count: 7,
      receiver_step: 2,
      min_distance_m: 10,
      max_distance_m: null,
    });
  });
});

describe("the band a step keeps", () => {
  const filtering = { ...stageOf(active, "filtering"), step: "FilterIIR", min_frequency_hz: 5, max_frequency_hz: 40 };

  it("is its two cuts, when the state is of the kind and both are numbers", () => {
    expect(bandOf(filtering, "FilterIIR")).toEqual([5, 40]);
  });

  it("is none with the kind off, a cut empty or the cuts reversed", () => {
    expect(bandOf({ ...filtering, step: "none" }, "FilterIIR")).toBeUndefined();
    expect(bandOf({ ...filtering, max_frequency_hz: null }, "FilterIIR")).toBeUndefined();
    expect(bandOf({ ...filtering, max_frequency_hz: Number.NaN }, "FilterIIR")).toBeUndefined();
    expect(bandOf({ ...filtering, min_frequency_hz: Number.NaN }, "FilterIIR")).toBeUndefined();
    expect(bandOf({ ...filtering, max_frequency_hz: 2 }, "FilterIIR")).toBeUndefined();
  });
});

describe("mutesNothing", () => {
  const muting = { ...stageOf(active, "muting"), step: "Mute" };

  it("is a Mute on with no time nor velocity, no record moved by its trigger: sigpipe refuses it", () => {
    expect(mutesNothing(muting, null, [null, 0])).toBe(true);
    expect(mutesNothing({ ...muting, min_time_s: Number.NaN }, Number.NaN, [null])).toBe(true);
  });

  it("is not with a bound, a trigger given or a file's, nor with the muting off", () => {
    expect(mutesNothing({ ...muting, max_velocity_m_per_s: 600 }, null, [null])).toBe(false);
    expect(mutesNothing(muting, 0.01, [null])).toBe(false);
    expect(mutesNothing(muting, null, [null, 0.002])).toBe(false);
    // A trigger given counts over the files'.
    expect(mutesNothing(muting, 0, [0.002])).toBe(true);
    expect(mutesNothing({ ...muting, step: "none" }, null, [null])).toBe(false);
  });
});
