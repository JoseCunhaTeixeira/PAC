import { modeName } from "../../plots/modes";
import type { PlotArea, PlotSeries } from "../../plots/LinePlot";
import type { SchemaFitCurve as FitCurve } from "../../schema";

// A window's fit plot's marks: each curve its inversion inverted against the curve its model gives
// back.

export type CurveAxis = "frequency" | "wavelength";

/** A fit plot's marks: each curve in `curves`, its picks (`colours.picked`, ± their uncertainty),
 * the curve its model gives back (`colours.modeled`, dashed) and the kept models' spread around it
 * (`colours.spread`: up their 90th percentile, back along their 10th, as the saved density figure
 * draws it), each named by its mode; along the frequency or the wavelength (velocity over
 * frequency). */
export function fitMarks(
  curves: readonly FitCurve[],
  axis: CurveAxis,
  colours: { picked: string; modeled: string; spread: string },
): { series: PlotSeries[]; areas: PlotArea[] } {
  const along = (frequencyHz: number, velocityMPerS: number) => (axis === "frequency" ? frequencyHz : velocityMPerS / frequencyHz);
  const series: PlotSeries[] = [];
  const areas: PlotArea[] = [];
  for (const curve of curves) {
    const mode = modeName(curve.wave_type, curve.mode);
    series.push(
      {
        label: `Picked ${mode}`,
        color: colours.picked,
        points: curve.observed_frequencies_hz.map((frequencyHz, i) => [
          along(frequencyHz, curve.observed_velocities_m_per_s[i]),
          curve.observed_velocities_m_per_s[i],
        ]),
        errors: curve.observed_velocity_stds_m_per_s.length ? curve.observed_velocity_stds_m_per_s : undefined,
        dots: true,
        line: false,
      },
      {
        label: `Modeled ${mode}`,
        color: colours.modeled,
        points: curve.predicted_frequencies_hz.map((frequencyHz, i) => [
          along(frequencyHz, curve.predicted_velocities_m_per_s[i]),
          curve.predicted_velocities_m_per_s[i],
        ]),
        dash: [6, 4],
        width: 2,
      },
    );
    const spreadFrequenciesHz = curve.spread_frequencies_hz ?? [];
    const lowVelocitiesMPerS = curve.spread_low_velocities_m_per_s ?? [];
    const highVelocitiesMPerS = curve.spread_high_velocities_m_per_s ?? [];
    const order = spreadFrequenciesHz.map((_, i) => i).sort((a, b) => spreadFrequenciesHz[a] - spreadFrequenciesHz[b]);
    if (order.length) {
      areas.push({
        color: colours.spread,
        polygon: [
          ...order.map((i): [number, number] => [along(spreadFrequenciesHz[i], highVelocitiesMPerS[i]), highVelocitiesMPerS[i]]),
          ...[...order].reverse().map((i): [number, number] => [along(spreadFrequenciesHz[i], lowVelocitiesMPerS[i]), lowVelocitiesMPerS[i]]),
        ],
      });
    }
  }
  return { series, areas };
}
