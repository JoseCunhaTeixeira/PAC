import { describe, expect, it } from "vitest";
import { profileExtent } from "./line";
import type { SchemaProfile as Profile } from "../schema";

const at = (positionM: number) => ({ x_m: positionM, y_m: 0, z_m: 0 });
const record = (name: string, sourceM: number | null) => ({
  name,
  trace_count: 24,
  sampling_frequency_hz: 1_000,
  duration_s: 1,
  source: sourceM === null ? null : at(sourceM),
  trigger_time_s: null,
});

describe("a profile's extent along the line", () => {
  it("holds its receivers and its records' shots, a margin around", () => {
    const profile: Profile = {
      name: "made",
      kind: "active",
      records: [record("1.mseed", 24), record("2.mseed", 74)],
      receivers: Array.from({ length: 24 }, (_, i) => at(26 + 2 * i)),
      trace_indices: Array.from({ length: 24 }, (_, i) => i),
    };
    const [startM, endM] = profileExtent(profile);
    expect(startM).toBeCloseTo(23.25, 9);
    expect(endM).toBeCloseTo(74.75, 9);
  });

  it("holds its receivers alone where its records have no shot", () => {
    const profile: Profile = {
      name: "noise",
      kind: "passive",
      records: [record("1.mseed", null)],
      receivers: [at(0), at(100)],
      trace_indices: [0, 1],
    };
    const [startM, endM] = profileExtent(profile);
    expect(startM).toBeCloseTo(-1.5, 9);
    expect(endM).toBeCloseTo(101.5, 9);
  });
});
