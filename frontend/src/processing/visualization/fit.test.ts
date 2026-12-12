import { describe, expect, it } from "vitest";
import type { SchemaFitCurve as FitCurve } from "../../schema";
import { fitMarks } from "./fit";

const COLOURS = { picked: "blue", modeled: "red", spread: "pink" };

/** A curve of mode `mode` picked at 10 and 20 Hz, the model's 1 m/s faster, their spread ±10 m/s. */
function curve(mode: number, velocitiesMPerS: number[]): FitCurve {
  return {
    wave_type: "rayleigh",
    velocity_type: "phase",
    mode,
    observed_frequencies_hz: [10, 20],
    observed_velocities_m_per_s: velocitiesMPerS,
    observed_velocity_stds_m_per_s: [5, 5],
    predicted_frequencies_hz: [10, 20],
    predicted_velocities_m_per_s: velocitiesMPerS.map((velocityMPerS) => velocityMPerS + 1),
    spread_frequencies_hz: [10, 20],
    spread_low_velocities_m_per_s: velocitiesMPerS.map((velocityMPerS) => velocityMPerS - 10),
    spread_high_velocities_m_per_s: velocitiesMPerS.map((velocityMPerS) => velocityMPerS + 10),
  };
}

describe("a fit plot's marks", () => {
  it("are every curve inverted: its picks, the model's curve and their spread, each named by its mode", () => {
    const { series, areas } = fitMarks([curve(0, [200, 180]), curve(1, [400, 350])], "frequency", COLOURS);
    expect(series.map((one) => one.label)).toEqual(["Picked rayleigh_0", "Modeled rayleigh_0", "Picked rayleigh_1", "Modeled rayleigh_1"]);
    expect(series[2].points).toEqual([
      [10, 400],
      [20, 350],
    ]);
    expect(series[3].points).toEqual([
      [10, 401],
      [20, 351],
    ]);
    expect(areas).toHaveLength(2);
  });

  it("are along the wavelength (m) on that axis: each velocity over its frequency", () => {
    const { series } = fitMarks([curve(0, [200, 180])], "wavelength", COLOURS);
    expect(series[0].points).toEqual([
      [20, 200],
      [9, 180],
    ]);
  });
});
