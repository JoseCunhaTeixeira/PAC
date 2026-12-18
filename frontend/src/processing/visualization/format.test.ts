import { describe, expect, it } from "vitest";
import {
  stepText,
  afterErasing,
  chosenOrNewest,
  informedAbove,
  metricLabel,
  metricLimit,
  metricTip,
  metricValue,
  moveWords,
  newestRun,
  objectTitle,
  parameterLabel,
  RECORDS_ONLY,
  runEnded,
  runLabel,
  runLabels,
  stackTitle,
} from "./format";
import { POSITION_MARGIN_M } from "../../kit/numbers";
import type { SchemaMeasure as Measure, SchemaRunEntry as RunEntry } from "../../schema";

const measure = (changes: Partial<Measure>): Measure => ({
  name: "snr_db",
  kind: "number",
  value: 12,
  threshold: 6,
  bound: "min",
  passed: true,
  unit: "dB",
  of: "signal",
  over: "",
  ...changes,
});

describe("a measure", () => {
  it("is named and told on its hover", () => {
    expect(metricLabel("snr_db")).toBe("Median SNR");
    expect(metricTip("trigger_error_s")).toContain("first breaks");
  });

  it("is named by its key alone where the page has no name for it", () => {
    expect(metricLabel("some_new_measure")).toBe("some new measure");
    expect(metricTip("some_new_measure")).toBe("");
  });

  it("is read under its present name alone: the runs are converted", () => {
    expect(metricLabel("trigger_shift_s")).toBe("trigger shift s");
    expect(metricLimit(measure({ name: "trigger_shift_s", unit: "s", threshold: 0.01, bound: "max" }))).toBe(
      "at most 10 ms",
    );
  });

  it("is named by its id in words, a window's stacks and the fits' misfits among them", () => {
    expect(metricLabel("stack_count")).toBe("Stacks");
    expect(metricLabel("fk_segments")).toBe("Segments judged");
    expect(metricLabel("normalized_rms_short")).toBe("Misfit, short wavelengths");
    expect(metricLabel("normalized_rms_layered")).toBe("Layered median misfit");
  });

  it("titles a window's stack, or what of it a table measures, by its virtual shot", () => {
    expect(stackTitle(47.5)).toBe("Stacked correlations · virtual shot at 47.5 m");
    expect(stackTitle(null)).toBe("Stacked correlations");
    expect(stackTitle(0, "Their spectrum")).toBe("Their spectrum · virtual shot at 0 m");
  });

  it("has its value in the unit it is judged in", () => {
    expect(metricValue(measure({}))).toBe("12 dB");
    expect(metricValue(measure({ name: "trigger_error_s", value: 0.0042, unit: "s" }))).toBe("4.2 ms");
    expect(metricValue(measure({ name: "coherent_columns", kind: "fraction", value: 0.83, unit: "" }))).toBe("83 %");
    expect(metricValue(measure({ name: "fk_kept", kind: "fraction", value: 1 / 2_736, unit: "" }))).toBe("0.037 %");
    expect(metricValue(measure({ name: "band_at_min_frequency", kind: "boolean", value: 1, unit: "" }))).toBe("yes");
    // Read by the kind sigpipe says it is, whatever its name: one the page never listed too.
    expect(metricValue(measure({ name: "a_new_fraction", kind: "fraction", value: 0.5, unit: "" }))).toBe("50 %");
    expect(metricValue(measure({ name: "coherent_columns", kind: "number", value: 0.5, unit: "" }))).toBe("0.5");
    expect(metricValue(measure({ value: null }))).toBe("not measured");
    expect(metricValue(measure({ name: "a_new_depth_m", kind: "whole_model", value: null, unit: "m" }))).toBe(
      "the whole model",
    );
  });

  it("has its limit in words", () => {
    expect(metricLimit(measure({}))).toBe("at least 6 dB");
    expect(metricLimit(measure({ name: "max_jump", value: 0.2, threshold: 0.3, bound: "max", unit: "" }))).toBe(
      "at most 0.3",
    );
    expect(
      metricLimit(measure({ name: "trigger_error_s", kind: "two_sided", unit: "s", threshold: 0.01, bound: "max" })),
    ).toBe("within ±10 ms");
    expect(
      metricLimit(measure({ name: "band_at_max_frequency", kind: "boolean", unit: "", threshold: 0, bound: "max" })),
    ).toBe("not allowed");
    expect(metricLimit(measure({ threshold: null, bound: null }))).toBe("—");
  });
});

describe("a soil column's measures", () => {
  it("say how far its pick was extended to the Silex model's band at each end, in Hz", () => {
    const extension = (name: string, value: number | null) =>
      measure({ name, kind: "number", value, threshold: null, bound: null, unit: "Hz", of: "soil" });

    expect(metricLabel("low_frequency_extension_hz")).toBe("Low-frequency extension");
    expect(metricLabel("high_frequency_extension_hz")).toBe("High-frequency extension");
    expect(metricTip("low_frequency_extension_hz")).toMatch(/^Pick extension down to the model's lowest frequency\n/);
    expect(metricValue(extension("high_frequency_extension_hz", 3))).toBe("3 Hz");
    expect(metricValue(extension("low_frequency_extension_hz", null))).toBe("not measured");
  });
});

describe("an inversion's parameter", () => {
  it("is named as PAC's axes say it (units in parentheses), from sigpipe's series names", () => {
    expect(parameterLabel("shear_velocity_m_per_s_at_2.5_m")).toBe("Vs at 2.5 m (m/s)");
    expect(parameterLabel("shear_velocity_m_per_s_of_layer_2")).toBe("Vs2 (m/s)");
    expect(parameterLabel("thickness_m_of_layer_1", false)).toBe("H1");
    expect(parameterLabel("layer_count")).toBe("Layers");
    expect(parameterLabel("noise_factor")).toBe("Noise factor");
  });

  it("names the chains' moves as the sampler names them, a move it does not know by its name", () => {
    expect(moveWords("shear_velocity")).toEqual(["Vs", "A layer's own Vs"]);
    expect(moveWords("noise_factor")).toEqual(["Noise factor", "The factor on the picks' uncertainties"]);
    expect(moveWords("birth")[0]).toBe("Birth");
    expect(moveWords("leap")).toEqual(["leap", ""]);
  });

  it("says a step past its parameter's whole range as such, a relative one as a percent, else in its unit", () => {
    expect(stepText(82.9, true, true)).toBe("Whole range");
    expect(stepText(0.25, true, false)).toBe("25 %");
    expect(stepText(12.5, false, false)).toBe("12.5");
    expect(stepText(null, false, false)).toBe("—");
  });
});

// A run whose manifest an earlier PAC wrote: listed, to convert.
const earlier: RunEntry = {
  folder: "line/run_0",
  run_id: "run_0",
  started_at: null,
  mode: null,
  window_count: 3,
  window_receiver_count: null,
  to_convert: true,
  being_computed: false,
  replaced: false,
};
const run = (folder: string, started_at: string): RunEntry => ({
  folder,
  run_id: folder.split("/")[1],
  started_at,
  mode: "active",
  window_count: 3,
  window_receiver_count: 6,
  to_convert: false,
  being_computed: false,
  replaced: false,
});

describe("a run in a selector", () => {
  it("says how many windows, of how many receivers", () => {
    const label = runLabel({
      folder: "line/run_1",
      run_id: "run_1",
      started_at: "2026-09-26T12:00:00Z",
      mode: "active",
      window_count: 12,
      window_receiver_count: 24,
      to_convert: false,
      being_computed: false,
      ended: "completed",
      replaced: false,
    });
    expect(label).toMatch(/^26 Sept? 2026, \d\d:\d\d · 12 windows of 24 receivers$/);
  });

  it("says a run being computed, its windows so far, and how a run ended short", () => {
    // Being computed, its run.json not yet written: its folder alone; then as it grows.
    const starting = { ...earlier, folder: "line/20261210-030844-d5b0", window_count: 0, to_convert: false, being_computed: true };
    expect(runLabel(starting)).toBe("line/20261210-030844-d5b0 · being computed");
    const run = { ...earlier, started_at: "2026-09-26T12:00:00Z", window_receiver_count: 24, to_convert: false };
    expect(runLabel({ ...run, window_count: 1, being_computed: true, ended: null })).toMatch(
      /^26 Sept? 2026, \d\d:\d\d · 1 window of 24 receivers so far · being computed$/,
    );
    expect(runLabel({ ...run, ended: "stopped" })).toMatch(/ · 3 windows of 24 receivers · stopped$/);
    expect(runLabel({ ...run, ended: "failed" })).toMatch(/ · failed$/);
    // Its end never written, nothing computing it: its process killed.
    expect(runLabel({ ...run, ended: null })).toMatch(/ · 3 windows of 24 receivers · ended unexpectedly$/);
  });

  it("tells apart, by their seconds, runs that read the same to the minute", () => {
    const one = { ...earlier, started_at: "2026-09-26T12:00:05Z", window_receiver_count: 24, to_convert: false, ended: "completed" as const };
    const labels = runLabels([
      one,
      { ...one, folder: "line/run_2", started_at: "2026-09-26T12:00:41Z" },
      { ...one, folder: "line/run_3", started_at: "2026-09-26T12:07:00Z" },
    ]);
    expect(labels[0]).toMatch(/^26 Sept? 2026, \d\d:\d\d:05 · 3 windows of 24 receivers$/);
    expect(labels[1]).toMatch(/^26 Sept? 2026, \d\d:\d\d:41 · 3 windows of 24 receivers$/);
    expect(labels[2]).toMatch(/^26 Sept? 2026, \d\d:\d\d · 3 windows of 24 receivers$/);
  });

  it("says a run the AI agent's line replaced", () => {
    const run = { ...earlier, started_at: "2026-09-26T12:00:00Z", window_receiver_count: 24, to_convert: false };
    expect(runLabel({ ...run, ended: "completed", replaced: true })).toMatch(/ · 3 windows of 24 receivers · replaced$/);
    expect(runLabel({ ...run, ended: "stopped", replaced: true })).toMatch(/ · stopped · replaced$/);
  });

  it("says how a run that did not complete ended, its finished windows kept", () => {
    expect(runEnded("completed", null)).toBeNull();
    expect(runEnded("stopped", null)).toBe("Stopped before its end. The windows that finished are kept.");
    expect(runEnded("failed", "MemoryError: out of memory")).toBe(
      "Failed (MemoryError: out of memory). The windows that finished are kept.",
    );
    expect(runEnded(null, null)).toBe(
      "Ended unexpectedly. Its process was killed. The windows that finished are kept.",
    );
  });

  it("says a run from an earlier PAC is to convert", () => {
    expect(runLabel(earlier)).toBe("line/run_0 · from an earlier PAC, to convert");
  });

  it("chooses the newest run, a run to convert never", () => {
    const runs = [run("line/run_1", "2026-09-26T12:00:00Z"), earlier, run("line/run_2", "2026-09-27T08:00:00Z")];

    expect(newestRun([{ profile: "line", record_kind: null, runs }])?.folder).toBe("line/run_2");
    expect(newestRun([{ profile: "line", record_kind: null, runs: [earlier] }])).toBeUndefined();
  });

  it("keeps the run a page works on, listed or not (an erased one is said so), else takes the newest", () => {
    const profiles = [
      { profile: "line", record_kind: null, runs: [run("line/run_2", "2026-09-27T08:00:00Z"), run("line/run_1", "2026-09-26T12:00:00Z")] },
    ];

    expect(chosenOrNewest(profiles, "line/run_1")).toBe("line/run_1");
    expect(chosenOrNewest(profiles, "line/erased")).toBe("line/erased");
    expect(chosenOrNewest(profiles, "")).toBe("line/run_2");
    expect(chosenOrNewest([], "")).toBeUndefined();
  });

  it("shows, once a run is erased, its profile's next run, else its records, else the newest run left", () => {
    const [second, first, other] = [
      run("a/run_2", "2026-09-27T08:00:00Z"),
      run("a/run_1", "2026-09-26T12:00:00Z"),
      run("b/run_3", "2026-09-28T08:00:00Z"),
    ];
    const a = { profile: "a", record_kind: "field" as const, runs: [second, first] };
    const b = { profile: "b", record_kind: null, runs: [other] };

    expect(afterErasing([a, b], "a/run_2")).toEqual({ profile: "a", run: "a/run_1" });
    expect(afterErasing([{ ...a, runs: [first] }, b], "a/run_1")).toEqual({ profile: "a", run: RECORDS_ONLY });
    // b's records gone, its last run erased: b leaves the list.
    expect(afterErasing([a, b], "b/run_3")).toEqual({ profile: "a", run: "a/run_2" });
    expect(afterErasing([b], "b/run_3")).toEqual({ profile: "", run: RECORDS_ONLY });
  });
});

describe("Visualization's words", () => {
  it("title a thing measured, at its stage where it is named so", () => {
    expect(objectTitle("signal")).toBe("Signal");
    expect(objectTitle("signal", "dispersion")).toBe("Stacked correlations");
    expect(objectTitle("unknown_thing")).toBe("Unknown_thing");
  });

  it("title a curve's rows by its mode's name, as it is, and a window's shots as Shots", () => {
    expect(objectTitle("rayleigh_0", "dispersion")).toBe("rayleigh_0");
    expect(objectTitle("rayleigh_12")).toBe("rayleigh_12");
    expect(objectTitle("shots", "dispersion")).toBe("Shots");
    expect(objectTitle("windows", "records")).toBe("Windows");
  });
});

describe("a model's depth informed", () => {
  it("is its bottom where it is there to a float's rounding, above it a margin and more up", () => {
    expect(informedAbove(null, 30)).toBe(false);
    expect(informedAbove(30, 30)).toBe(false);
    // Its bottom summed a float's rounding past 0.3 (as 0.1 + 0.2 is): there.
    expect(informedAbove(0.3, 0.1 + 0.2)).toBe(false);
    expect(informedAbove(0.3 - 2 * POSITION_MARGIN_M, 0.3)).toBe(true);
  });
});
