import { describe, expect, it } from "vitest";
import { dataEnd, ownTrigger, recordTime } from "./records";
import type { SchemaProfile as Profile } from "../schema";

// A profile of shots whose files are each [its length, the trigger it says (null: none)], s.
const shots = (...files: [number, number | null][]): Profile => ({
  name: "shots",
  kind: "active",
  records: files.map(([durationS, triggerTimeS], i) => ({
    name: `${i + 1}.sg2`,
    trace_count: 12,
    sampling_frequency_hz: 1_000,
    duration_s: durationS,
    source: { x_m: 0, y_m: 0, z_m: 0 },
    trigger_time_s: triggerTimeS,
  })),
  receivers: [],
  trace_indices: [],
});

describe("recordTime", () => {
  it("says a record's time to a tenth of a millisecond, as every page shows it", () => {
    expect(recordTime(1.998)).toBe(1.998);
    expect(recordTime(0.39800000000000002)).toBe(0.398);
    expect(recordTime(2)).toBe(2);
    expect(recordTime(0.12345678)).toBe(0.1235);
  });
});

describe("dataEnd", () => {
  it("is where the records' data end first once moved by the trigger typed, left empty each by its file's", () => {
    const profile = shots([1, 0.3], [0.8, null]);
    expect(dataEnd(profile, 0.05)).toBeCloseTo(0.75, 9);
    // Left empty (null, or NaN once emptied): each record moved by its file's own trigger (none
    // said, not moved), as sigpipe's Shift moves it: the first record's data end first.
    expect(dataEnd(profile, null)).toBeCloseTo(0.7, 9);
    expect(dataEnd(profile, Number.NaN)).toBeCloseTo(0.7, 9);
  });
});

describe("ownTrigger", () => {
  it("says what a trigger left empty takes: the files' one trigger, 0 where none says one, else per file", () => {
    expect(ownTrigger(shots([1, 0.02], [1, 0.02]))).toBe("0.02");
    expect(ownTrigger(shots([1, null], [1, null]))).toBe("0");
    expect(ownTrigger(shots([1, 0.02], [1, 0.03]))).toBe("per file");
    // A file saying none: its record not moved, the others by theirs.
    expect(ownTrigger(shots([1, 0.02], [1, null]))).toBe("per file");
  });
});
