import { useTheme } from "../../theme";
import { useMemo, useState, type ReactNode } from "react";
import { Plot, PlotBox, PlotHead } from "../../kit/kit";
import { VELOCITY_AXES } from "../../plots/modes";
import type { Range } from "../../plots/useZoom";
import { LinePlot, type PlotArea, type PlotRef, type PlotSeries } from "../../plots/LinePlot";
import { DEPTH_INFORMED_TIP, informedAbove, MODEL_LABELS } from "./format";
import { fitMarks, type CurveAxis } from "./fit";
import { soilColumnMarks, steps } from "./layers";
import { num } from "../../kit/numbers";
import { capitalized } from "../../kit/tips";
import { vizPalette } from "../../plots/palette";
import type {
  SchemaFitCurve as FitCurve,
  SchemaShearVelocityProfile as ShearVelocityProfile,
  SchemaSoilColumn as SoilColumn,
} from "../../schema";
import { AXES, WATER_TABLE_COLOUR } from "../../plots/plotDraw";

// The plots of a selected window's card: its model's Vs against depth, with the depth its data
// inform; its picked curve against the one its model gives back; its soil column.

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
  const veiled = informedAbove(informedDepthM, bottomDepthM);
  if (informedDepthM !== null && veiled) {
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
      label: informedDepthM > 0 ? `Informed to ${num(informedDepthM)} m` : "Not informed",
      color: palette.warn,
    });
  }
  const series: PlotSeries[] = [
    {
      label: capitalized(MODEL_LABELS[profile.model] ?? profile.model),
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
  // Where they place layer boundaries: the fraction of them per interface_depth_step_m, as steps
  // (none drawn where not known: no report).
  const interfacePercents = (profile.interface_fractions ?? []).map((fraction) => 100 * fraction);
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
        <Plot
          legend={
            <>
              <span>
                <i style={{ color: palette.series }} />
                {capitalized(MODEL_LABELS[profile.model] ?? profile.model)}
              </span>
              {depthsM.length > 0 && (
                <span>
                  <i className="area" style={{ background: palette.seriesSoft }} />
                  10–90 % of the models
                </span>
              )}
              {/* The panels beside the profile, named on one line together. */}
              {(uncertain.length > 0 || boundaries.length > 0) && (
                <div className="legend-group">
                  {uncertain.length > 0 && (
                    <span data-tip="U = (P90 − P10) / (2 P50) of the kept models">
                      <i style={{ color: uncertaintyColour }} />
                      Uncertainty
                    </span>
                  )}
                  {boundaries.length > 0 && (
                    <span
                      data-tip={
                        "Fraction of the kept models with a boundary in each " +
                        `${profile.interface_depth_step_m} m\nA peak means the models agree. Low and flat means they do not`
                      }
                    >
                      <i style={{ color: interfaceColour }} />
                      Interfaces
                    </span>
                  )}
                </div>
              )}
              {veiled && (
                <span data-tip={DEPTH_INFORMED_TIP}>
                  <i className="area" style={{ background: palette.selected, outline: `1px solid ${palette.faint}` }} />
                  Not informed by the data
                </span>
              )}
            </>
          }
        >
          <div className="viz-profile-pair">
            <LinePlot
              series={series}
              areas={areas}
              refs={refs}
              xLabel={AXES.shearVelocity}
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
                series={[{ label: "Uncertainty", color: uncertaintyColour, points: uncertain, width: 1.8 }]}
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
                series={[{ label: "Interfaces", color: interfaceColour, points: boundaries, width: 1.6 }]}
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
        </Plot>
      </div>
    </PlotBox>
  );
}

export function CurveFitPlot({
  curves,
  axis,
  modeled,
  aside,
}: {
  /** Each curve inverted, in their order. */
  curves: readonly FitCurve[];
  axis: CurveAxis;
  modeled: string;
  /** On the title's line, at the right: the axis's switch. */
  aside?: ReactNode;
}) {
  const palette = vizPalette(useTheme());
  const { series, areas } = fitMarks(curves, axis, { picked: palette.series, modeled: palette.fail, spread: palette.modeledSoft });
  const [first] = curves;
  // Their velocities' kind, as they share it (a run made by sigpipe can hold both).
  const velocityAxis = curves.every((curve) => curve.velocity_type === first.velocity_type) ? VELOCITY_AXES[first.velocity_type] : "Velocity (m/s)";
  return (
    <PlotBox>
      <div>
        <PlotHead title={curves.length > 1 ? "Picked and modeled curves" : "Picked and modeled curve"}>{aside}</PlotHead>
        <LinePlot
          series={series}
          areas={areas}
          xLabel={axis === "frequency" ? "Frequency (Hz)" : "Wavelength (m)"}
          yLabel={velocityAxis}
          height={320}
          resetKey={[axis, ...curves.map((curve) => `${curve.velocity_type}-${curve.mode}`)].join(" ")}
          legend={
            <>
              <span>
                <i className="dot" style={{ background: palette.series }} />
                Picked, ± its uncertainty
              </span>
              <span>
                <i className="dashed" style={{ color: palette.fail }} />
                {capitalized(modeled)}
              </span>
              {areas.length > 0 && (
                <span>
                  <i className="area" style={{ background: palette.modeledSoft }} />
                  10–90 % of the models
                </span>
              )}
            </>
          }
        />
      </div>
    </PlotBox>
  );
}

// A soil column's width, its bands across it: no axis.
const COLUMN_ACROSS: Range = [0, 1];

/** A window's soil column against depth, as sigpipe's figure draws it (soilColumnMarks): each
 * layer in its soil's colour, its soil, thickness and N written in it and under the pointer; the
 * water table dashed; no axis across. As tall as the fit plot beside it. */
export function SoilColumnView({ column }: { column: SoilColumn }) {
  const marks = useMemo(() => soilColumnMarks(column), [column]);
  return (
    <PlotBox>
      <div>
        <PlotHead title="Soil column" />
        <LinePlot
          series={[]}
          areas={marks.areas}
          refs={marks.refs}
          xLabel=""
          xAxis={false}
          yLabel={AXES.depth}
          yDown
          height={320}
          xRange={COLUMN_ACROSS}
          yRange={marks.depthRangeM}
          resetKey={column}
          legend={
            <>
              {[...new Set(column.soils)].map((soil) => (
                <span key={soil}>
                  <i className="area" style={{ background: column.soil_colors[soil] }} />
                  {soil}
                </span>
              ))}
              <span>
                <i className="dashed" style={{ color: WATER_TABLE_COLOUR }} />
                Water table, {num(column.water_table_depth_m)} m
              </span>
            </>
          }
        />
      </div>
    </PlotBox>
  );
}
