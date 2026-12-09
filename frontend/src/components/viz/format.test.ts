import { describe, expect, it } from "vitest";
import {
  capitalized,
  metricLabel,
  metricLimit,
  metricTip,
  metricValue,
  newestRun,
  num,
  objectTitle,
  ORIGIN_LABELS,
  pct,
  range,
  runLabel,
  stackTitle,
} from "./format";
import type { SchemaMeasure as Measure, SchemaRunEntry as RunEntry } from "../../schema";

const measure = (changes: Partial<Measure>): Measure => ({
  name: "snr_db",
  value: 12,
  threshold: 6,
  bound: "min",
  passed: true,
  unit: "dB",
  of: "signal",
  over: "",
  ...changes,
});

describe("a number as Visualization writes it", () => {
  it("keeps about three significant digits, without trailing zeros", () => {
    expect(num(0.5)).toBe("0.5");
    expect(num(3.14159)).toBe("3.14");
    expect(num(0.012345)).toBe("0.0123");
    expect(num(103.5, 4)).toBe("103.5");
    expect(num(0)).toBe("0");
  });

  it("groups its thousands as SI writes them", () => {
    expect(num(12_499.6)).toBe("12 500");
  });

  it("writes a dash for none", () => {
    expect(num(null)).toBe("—");
    expect(num(undefined)).toBe("—");
    expect(num(Number.NaN)).toBe("—");
  });

  it("writes fractions in percents and ranges with their unit", () => {
    expect(pct(0.25)).toBe("25 %");
    expect(pct(null)).toBe("—");
    expect(range([5, 40], "Hz")).toBe("5–40 Hz");
    expect(range(null, "Hz")).toBe("—");
  });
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
    expect(metricLabel("normalized_rms_layered")).toBe("Misfit of the layered median");
  });

  it("titles a window's stack by its virtual shot", () => {
    const stack = { name: "Stream_0001.hdf5", positions_m: [0, 1], time_step_s: 0.001, traces: [], excluded: [] };
    expect(stackTitle({ ...stack, source_position_m: 47.5 })).toBe("Stacked correlations · virtual shot at 47.5 m");
    expect(stackTitle({ ...stack, source_position_m: null })).toBe("Stacked correlations");
  });

  it("has its value in the unit it is judged in", () => {
    expect(metricValue(measure({}))).toBe("12 dB");
    expect(metricValue(measure({ name: "trigger_error_s", value: 0.0042, unit: "s" }))).toBe("4.2 ms");
    expect(metricValue(measure({ name: "coherent_columns", value: 0.83, unit: "" }))).toBe("83 %");
    expect(metricValue(measure({ name: "fk_kept", value: 1 / 2_736, unit: "" }))).toBe("0.037 %");
    expect(metricValue(measure({ name: "band_at_min_frequency", value: 1, unit: "" }))).toBe("yes");
    // Each fraction of sigpipe's measures (their ids since S2) as a percentage.
    for (const name of [
      "on_data_fraction",
      "aliased_fraction",
      "beyond_reach_fraction",
      "ridge_at_min_velocity_fraction",
      "ridge_at_max_velocity_fraction",
    ])
      expect(metricValue(measure({ name, value: 0.5, unit: "" }))).toBe("50 %");
    expect(metricValue(measure({ value: null }))).toBe("not measured");
    expect(metricValue(measure({ name: "depth_informed_m", value: null, unit: "m" }))).toBe("the whole model");
  });

  it("has its limit in words", () => {
    expect(metricLimit(measure({}))).toBe("at least 6 dB");
    expect(metricLimit(measure({ name: "max_jump", value: 0.2, threshold: 0.3, bound: "max", unit: "" }))).toBe(
      "at most 0.3",
    );
    expect(metricLimit(measure({ name: "trigger_error_s", unit: "s", threshold: 0.01, bound: "max" }))).toBe(
      "within ±10 ms",
    );
    expect(metricLimit(measure({ name: "band_at_max_frequency", unit: "", threshold: 0, bound: "max" }))).toBe(
      "not allowed",
    );
    expect(metricLimit(measure({ threshold: null, bound: null }))).toBe("no limit");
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
};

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
    });
    expect(label).toMatch(/^26 Sept? 2026, \d\d:\d\d · 12 windows of 24 receivers$/);
  });

  it("says a run from an earlier PAC is to convert", () => {
    expect(runLabel(earlier)).toBe("line/run_0 · from an earlier PAC, to convert");
  });

  it("chooses the newest run, a run to convert never", () => {
    const run = (folder: string, started_at: string): RunEntry => ({
      folder,
      run_id: folder.split("/")[1],
      started_at,
      mode: "active",
      window_count: 3,
      window_receiver_count: 6,
      to_convert: false,
    });
    const runs = [run("line/run_1", "2026-09-26T12:00:00Z"), earlier, run("line/run_2", "2026-09-27T08:00:00Z")];

    expect(newestRun([{ profile: "line", record_kind: null, runs }])?.folder).toBe("line/run_2");
    expect(newestRun([{ profile: "line", record_kind: null, runs: [earlier] }])).toBeUndefined();
  });
});

describe("who set a setting", () => {
  it("names the workflow", () => {
    expect(ORIGIN_LABELS.workflow).toBe("Workflow");
  });
});

describe("Visualization's words", () => {
  it("title a thing measured, at its stage where it is named so", () => {
    expect(objectTitle("signal")).toBe("Signal");
    expect(objectTitle("signal", "dispersion")).toBe("Stacked correlations");
    expect(objectTitle("unknown_thing")).toBe("Unknown_thing");
  });

  it("begin a sentence with a capital", () => {
    expect(capitalized("picked by hand")).toBe("Picked by hand");
    expect(capitalized("")).toBe("");
  });
});
