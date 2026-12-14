import { describe, expect, it } from "vitest";
import { muteOverlay } from "./muting";

describe("a record's mute over its gather", () => {
  it("is its card's, each bound it leaves out none", () => {
    const muting = {
      min_time_s: null,
      max_time_s: null,
      min_velocity_m_per_s: 150,
      max_velocity_m_per_s: null,
      pulse_duration_s: 0.02,
      taper_duration_s: 0.01,
    };
    expect(muteOverlay(muting, [2, 3, 4])).toEqual({
      offsetsM: [2, 3, 4],
      minTimeS: 0,
      maxTimeS: Infinity,
      minVelocityMPerS: 150,
      maxVelocityMPerS: 0,
      pulseDurationS: 0.02,
      taperDurationS: 0.01,
    });
  });

  it("keeps its times and its fastest arrival, on the record as shown (no shift)", () => {
    const muting = {
      min_time_s: 0.05,
      max_time_s: 0.8,
      min_velocity_m_per_s: 100,
      max_velocity_m_per_s: 800,
      pulse_duration_s: 0.001,
      taper_duration_s: 0,
    };
    const overlay = muteOverlay(muting, [10]);
    expect([overlay.minTimeS, overlay.maxTimeS, overlay.maxVelocityMPerS]).toEqual([0.05, 0.8, 800]);
    expect(overlay.shift).toBeUndefined();
  });
});
