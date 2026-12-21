import { describe, expect, it } from "vitest";
import { profileExtent, profileGeometry } from "./profile";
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

describe("a profile's geometry, as a run's card holds one", () => {
  it("is its receivers and each record's shot by the record's name, no window and no reach yet", () => {
    const profile: Profile = {
      name: "modeled",
      kind: "active",
      records: [record("1.mseed", 24), record("noise.mseed", null), record("2.mseed", 74)],
      receivers: [at(26), at(28), at(30)],
      trace_indices: [0, 1, 2],
    };
    expect(profileGeometry(profile)).toEqual({
      receiver_positions_m: [26, 28, 30],
      source_positions_m: { "1.mseed": 24, "2.mseed": 74 },
      windows: [],
      reach_m: null,
    });
  });
});

describe("a profile's extent along the profile", () => {
  it("holds its receivers and its records' shots, a margin around", () => {
    const profile: Profile = {
      name: "modeled",
      kind: "active",
      records: [record("1.mseed", 24), record("2.mseed", 74)],
      receivers: Array.from({ length: 24 }, (_, i) => at(26 + 2 * i)),
      trace_indices: Array.from({ length: 24 }, (_, i) => i),
    };
    const [startM, endM] = profileExtent(profileGeometry(profile));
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
    const [startM, endM] = profileExtent(profileGeometry(profile));
    expect(startM).toBeCloseTo(-1.5, 9);
    expect(endM).toBeCloseTo(101.5, 9);
  });
});
