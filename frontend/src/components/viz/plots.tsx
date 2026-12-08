import { useTheme } from "../../theme";
import { useState, type ReactNode } from "react";
import { PlotBox } from "../kit";
import { modeName, VELOCITY_AXES } from "../modes";
import type { Range } from "../useZoom";
import { LinePlot, type PlotArea, type PlotRef, type PlotSeries } from "./LinePlot";
import { DEPTH_INFORMED_TIP, MODEL_LABELS, num } from "./format";
import { vizPalette } from "./palette";
import type { FitCurve, ShearVelocityProfile, SoilColumn } from "./types";
import { PlotHead } from "./ui";

// The plots of a selected window's card: its model's Vs against depth, with the depth its data
// inform; its picked curve against the one its model gives back; its soil column.

/** Points of a step profile: each layer's value from its top to the next one's, the last down
 * to `bottom`. */
function steps(tops: number[], values: number[], bottom: number): [number, number][] {
  const points: [number, number][] = [];
  tops.forEach((top, i) => {
    const next = i + 1 < tops.length ? tops[i + 1] : bottom;
    points.push([values[i], top], [values[i], next]);
  });
  return points;
}

export function ShearVelocityProfilePlot({ profile }: { profile: ShearVelocityProfile }) {
  const palette = vizPalette(useTheme());
  const bottomDepthM = Math.max(profile.max_depth_m, profile.top_depths_m[profile.top_depths_m.length - 1] ?? 0);
  const {
    spread_depths_m: depthsM,
    spread_low_shear_velocities_m_per_s: lowShearVelocitiesMPerS,
    spread_high_shear_velocities_m_per_s: highShearVelocitiesMPerS,
  } = profile;
  const shearVelocitiesMPerS = [...lowShearVelocitiesMPerS, ...highShearVelocitiesMPerS, ...profile.shear_velocities_m_per_s];
  const minShearVelocityMPerS = Math.min(...shearVelocitiesMPerS);
  const maxShearVelocityMPerS = Math.max(...shearVelocitiesMPerS);
  // One zoom in depth for the profile and its uncertainty beside it, back to all of it with
  // another window.
  const [depthView, setDepthView] = useState<{ key: ShearVelocityProfile; y: Range | null }>({ key: profile, y: null });
  const depthLink = {
    y: depthView.key === profile ? depthView.y : null,
    setY: (y: Range | null) => setDepthView({ key: profile, y }),
  };
  // The kept models' 10-90 %, as the curve's band: down along the 90th, back up the 10th.
  const areas: PlotArea[] = depthsM.length
    ? [
        {
          color: palette.seriesSoft,
          polygon: [
            ...depthsM.map((depthM, i): [number, number] => [highShearVelocitiesMPerS[i], depthM]),
            ...depthsM.map((depthM, i): [number, number] => [lowShearVelocitiesMPerS[i], depthM]).reverse(),
          ],
        },
      ]
    : [];
  const refs: PlotRef[] = [];
  const veils: PlotArea[] = [];
  const informedDepthM = profile.informed_depth_m;
  if (informedDepthM !== null && informedDepthM < bottomDepthM) {
    // Below the depth the data inform, the kept models' Vs uncertainty over the limit.
    const veil = (low: number, high: number): PlotArea => ({
      color: palette.selected,
      polygon: [
        [low, informedDepthM],
        [high, informedDepthM],
        [high, bottomDepthM * 1.1],
        [low, bottomDepthM * 1.1],
      ],
    });
    areas.push(veil(minShearVelocityMPerS - (maxShearVelocityMPerS - minShearVelocityMPerS), maxShearVelocityMPerS + (maxShearVelocityMPerS - minShearVelocityMPerS)));
    veils.push(veil(-1_000, 1_000));
    refs.push({
      axis: "y",
      at: informedDepthM,
      label: informedDepthM > 0 ? `informed to ${num(informedDepthM)} m` : "not informed",
      color: palette.warn,
    });
  }
  const series: PlotSeries[] = [
    {
      label: MODEL_LABELS[profile.model] ?? profile.model,
      color: palette.series,
      points: steps(profile.top_depths_m, profile.shear_velocities_m_per_s, bottomDepthM),
      width: 2.2,
    },
  ];
  // Their relative uncertainty U, in percents.
  const uncertaintyPercents = profile.relative_uncertainties.map((uncertainty) => 100 * uncertainty);
  const uncertain = depthsM.map((depthM, i): [number, number] => [uncertaintyPercents[i], depthM]);
  const maxUncertaintyPercent = Math.max(10, ...uncertaintyPercents);
  const unlabelled = refs.map((ref) => ({ ...ref, label: "" }));
  const uncertaintyColour = palette.uncertainty;
  // Where they place layer boundaries: the fraction of them per interface_depth_step_m, as steps.
  const interfacePercents = profile.interface_fractions.map((fraction) => 100 * fraction);
  const boundaries = interfacePercents.flatMap((percent, k): [number, number][] => [
    [percent, k * profile.interface_depth_step_m],
    [percent, (k + 1) * profile.interface_depth_step_m],
  ]);
  const maxInterfacePercent = Math.max(10, ...interfacePercents);
  const interfaceColour = palette.interfaces;
  return (
    <PlotBox>
      <div>
        <PlotHead title="Vs profile" />
        <div className="viz-profile-pair">
          <LinePlot
            series={series}
            areas={areas}
            refs={refs}
            xLabel="Vs (m/s)"
            yLabel="Depth (m)"
            yDown
            height={320}
            xRange={[Math.max(0, minShearVelocityMPerS - (maxShearVelocityMPerS - minShearVelocityMPerS) * 0.08), maxShearVelocityMPerS + (maxShearVelocityMPerS - minShearVelocityMPerS) * 0.08]}
            yRange={[0, bottomDepthM * 1.04]}
            resetKey={profile}
            depthLink={depthLink}
          />
          {uncertain.length > 0 && (
            <LinePlot
              series={[{ label: "uncertainty", color: uncertaintyColour, points: uncertain, width: 1.8 }]}
              areas={veils}
              refs={unlabelled}
              xLabel="Uncertainty (%)"
              yLabel="Depth (m)"
              yDown
              height={320}
              xRange={[0, maxUncertaintyPercent * 1.08]}
              yRange={[0, bottomDepthM * 1.04]}
              resetKey={profile}
              minWidth={90}
              depthLink={depthLink}
              yAxis={false}
            />
          )}
          {boundaries.length > 0 && (
            <LinePlot
              series={[{ label: "interfaces", color: interfaceColour, points: boundaries, width: 1.6 }]}
              areas={veils}
              refs={unlabelled}
              xLabel="Interfaces (%)"
              yLabel="Depth (m)"
              yDown
              height={320}
              xRange={[0, maxInterfacePercent * 1.08]}
              yRange={[0, bottomDepthM * 1.04]}
              resetKey={profile}
              minWidth={90}
              depthLink={depthLink}
              yAxis={false}
            />
          )}
        </div>
        {/* Two lines: the models, then what is read from them. */}
        <div className="viz-legend-rows">
          <div className="viz-legend-inline">
            <span style={{ color: palette.series }}>
              <i />
              {MODEL_LABELS[profile.model] ?? profile.model}
            </span>
            {depthsM.length > 0 && (
              <span>
                <i className="area" style={{ background: palette.seriesSoft }} />
                10–90 % of the models
              </span>
            )}
          </div>
          <div className="viz-legend-inline">
            {uncertain.length > 0 && (
              <span
                style={{ color: uncertaintyColour }}
                data-tip="U = (P90 − P10) / (2 P50) of the kept models"
              >
                <i />
                uncertainty
              </span>
            )}
            {boundaries.length > 0 && (
              <span
                style={{ color: interfaceColour }}
                data-tip={
                  "The share of the kept models placing a layer boundary in each " +
                  `${profile.interface_depth_step_m} m\nA peak: where they agree one lies; low and flat: anywhere`
                }
              >
                <i />
                interfaces
              </span>
            )}
            {informedDepthM !== null && informedDepthM < bottomDepthM && (
              <span data-tip={DEPTH_INFORMED_TIP}>
                <i className="area" style={{ background: palette.selected, outline: `1px solid ${palette.faint}` }} />
                not informed by the data
              </span>
            )}
          </div>
        </div>
      </div>
    </PlotBox>
  );
}

export type CurveAxis = "frequency" | "wavelength";

export function CurveFitPlot({
  curve,
  axis,
  modelled,
  aside,
}: {
  curve: FitCurve;
  axis: CurveAxis;
  modelled: string;
  /** On the title's line, at the right: the axis's switch. */
  aside?: ReactNode;
}) {
  const palette = vizPalette(useTheme());
  const along = (frequencyHz: number, velocityMPerS: number) => (axis === "frequency" ? frequencyHz : velocityMPerS / frequencyHz);
  const observed: PlotSeries = {
    label: `Picked ${modeName(curve.wave_type, curve.mode)}`,
    color: palette.series,
    points: curve.observed_frequencies_hz.map((frequencyHz, i) => [
      along(frequencyHz, curve.observed_velocities_m_per_s[i]),
      curve.observed_velocities_m_per_s[i],
    ]),
    errors: curve.observed_velocity_stds_m_per_s.length ? curve.observed_velocity_stds_m_per_s : undefined,
    dots: true,
    line: false,
  };
  const predicted: PlotSeries = {
    label: modelled,
    color: palette.status.fail,
    points: curve.predicted_frequencies_hz.map((frequencyHz, i) => [
      along(frequencyHz, curve.predicted_velocities_m_per_s[i]),
      curve.predicted_velocities_m_per_s[i],
    ]),
    dash: [6, 4],
    width: 2,
  };
  // The kept models' spread, as the saved density figure draws it: up along their 90th percentile,
  // back along their 10th.
  const spreadFrequenciesHz = curve.spread_frequencies_hz ?? [];
  const lowVelocitiesMPerS = curve.spread_low_velocities_m_per_s ?? [];
  const highVelocitiesMPerS = curve.spread_high_velocities_m_per_s ?? [];
  const order = spreadFrequenciesHz.map((_, i) => i).sort((a, b) => spreadFrequenciesHz[a] - spreadFrequenciesHz[b]);
  const areas: PlotArea[] = order.length
    ? [
        {
          color: palette.modelledSoft,
          polygon: [
            ...order.map((i): [number, number] => [along(spreadFrequenciesHz[i], highVelocitiesMPerS[i]), highVelocitiesMPerS[i]]),
            ...[...order].reverse().map((i): [number, number] => [along(spreadFrequenciesHz[i], lowVelocitiesMPerS[i]), lowVelocitiesMPerS[i]]),
          ],
        },
      ]
    : [];
  return (
    <PlotBox>
      <div>
        <PlotHead title="Picked and modelled curve">{aside}</PlotHead>
        <LinePlot
          series={[observed, predicted]}
          areas={areas}
          xLabel={axis === "frequency" ? "Frequency (Hz)" : "Wavelength (m)"}
          yLabel={VELOCITY_AXES[curve.velocity_type]}
          height={320}
          resetKey={`${axis}-${curve.mode}`}
        />
        {/* Two lines: the picks, then the models. */}
        <div className="viz-legend-rows">
          <div className="viz-legend-inline">
            <span style={{ color: palette.series }}>● picked, ± its uncertainty</span>
          </div>
          <div className="viz-legend-inline">
            <span style={{ color: palette.status.fail }}>
              <i className="dashed" />
              {modelled}
            </span>
            {areas.length > 0 && (
              <span>
                <i className="area" style={{ background: palette.modelledSoft }} />
                10–90 % of the models
              </span>
            )}
          </div>
        </div>
      </div>
    </PlotBox>
  );
}

// Soils in the colours geologists draw them with; any other a neutral tone.
const SOIL_COLOURS: [RegExp, string][] = [
  [/clay/i, "#c9a27e"],
  [/silt/i, "#d8c49a"],
  [/sand/i, "#eed98f"],
  [/gravel/i, "#c7b9a4"],
  [/peat|organic/i, "#8f7a5a"],
  [/rock|bedrock|marl|chalk|lime/i, "#a7adb5"],
  [/fill|made/i, "#b9b0c9"],
];

function soilColour(soil: string): string {
  return SOIL_COLOURS.find(([pattern]) => pattern.test(soil))?.[1] ?? "#cfd4da";
}

export function SoilColumnView({ column }: { column: SoilColumn }) {
  const height = 280;
  const totalThicknessM = column.thicknesses_m.reduce((a, b) => a + b, 0) || 1;
  // Each layer as tall as its thickness, at least a label's height; the half-space a fifth
  // more; all scaled into the column.
  const wanted = column.soils.map((_, i) => {
    const thicknessM = column.thicknesses_m[i];
    return Math.max(20, ((thicknessM ?? totalThicknessM * 0.2) / (totalThicknessM * 1.2)) * height);
  });
  const scale = height / wanted.reduce((a, b) => a + b, 0);
  const boxes = wanted.map((wantedHeightPx) => wantedHeightPx * scale);
  const tops = boxes.map((_, i) => boxes.slice(0, i).reduce((a, b) => a + b, 0));
  // The water table in the box of the layer it lies in.
  let water: number | null = null;
  let depthM = 0;
  for (let i = 0; i < column.soils.length; i++) {
    const thicknessM = column.thicknesses_m[i] ?? Infinity;
    if (column.water_table_depth_m <= depthM + thicknessM || i === column.soils.length - 1) {
      const within = Number.isFinite(thicknessM) ? (column.water_table_depth_m - depthM) / thicknessM : 0;
      water = tops[i] + Math.min(1, Math.max(0, within)) * boxes[i];
      break;
    }
    depthM += thicknessM;
  }
  return (
    <div>
      <div className="viz-row viz-plot-head">
        <p className="viz-plot-title">Soil column</p>
      </div>
      <div className="viz-column-wrap" style={{ height }}>
        <div className="viz-column" style={{ height }}>
          {column.soils.map((soil, i) => (
            <div key={i} style={{ background: soilColour(soil), height: boxes[i] }}>
              <span>{soil}</span>
              <span>
                {column.thicknesses_m[i] !== undefined ? `${num(column.thicknesses_m[i])} m` : "below"}
                {column.coordination_numbers[i] !== undefined ? ` · N ${column.coordination_numbers[i]}` : ""}
              </span>
            </div>
          ))}
        </div>
        {water !== null && (
          <div className="viz-water" style={{ top: water }}>
            <span>water table {num(column.water_table_depth_m)} m</span>
          </div>
        )}
      </div>
    </div>
  );
}
