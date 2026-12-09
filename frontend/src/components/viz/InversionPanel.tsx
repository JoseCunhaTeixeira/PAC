import { useState } from "react";
import { API } from "../../api";
import { written } from "../numbers";
import { canvasPalette, useTheme } from "../../theme";
import { afmhotR, purples, terrain } from "../colormaps";
import { LayersIcon, StrataIcon } from "../icons";
import { BoxTools, Card, PlotBox, Segmented } from "../kit";
import { ModeHead } from "../PseudoSectionCanvas";
import { PseudoSectionComparisonCanvas, type ComparisonGrids } from "../PseudoSectionComparisonCanvas";
import { useZoomLink } from "../useZoom";
import {
  VelocitySectionCanvas,
  type InformedOverlay,
  type SectionWindow,
} from "../VelocitySectionCanvas";
import { ChainLegend, ChainTracesCanvas, MarginalsGrid } from "./ChainPlots";
import { DEPTH_INFORMED_TIP, MODEL_LABELS, num, parameterLabel } from "./format";
import { MeasureCallout } from "./Measure";
import { UnitCard } from "./panel";
import { CurveFitPlot, ShearVelocityProfilePlot, type CurveAxis } from "./plots";
import type { Chains, InversionCard, ModelName, Overview } from "./types";
import { runFigures, useRunFigures } from "./runFigures";
import {
  Empty,
  ErrorBox,
  Fold,
  PlotHead,
  SavedFigures,
  Skeleton,
  SmoothingSwitch,
} from "./ui";
import { nearestCell } from "./cells";
import type { ModeCount } from "../modes";
import { useJson } from "./useJson";

// The seismic inversion stage: the display settings, the selected window's card (how deep its
// data inform its model, its fit, its chains, what it ran with), its
// model against depth beside its curve against the model's, and along the line, the Vs section
// and its spread, and the picked curves against the models'.

const at = (folder: string) => encodeURIComponent(folder);

// The interfaces' shares, mostly under a third where the models agree only roughly: coloured by
// their square root, so that those show too (the colour bar keeps the shares).
const interfaceColours = (t: number) => purples(Math.sqrt(t));
// A fraction in the percents the colour bars and hovers of shares and uncertainties write.
const formatPercents = (fraction: number) => (100 * fraction).toFixed(0);

// The model shown, the only one: at each depth, the kept models' median Vs. The inversion saves
// the others too (sigpipe's measures read the layered median).
const MODEL: ModelName = "ensemble";

/** sigpipe's VelocityGrid: the shear velocities by position and elevation (a cell outside a
 * column null), each column's ground and floor. The answer leaves out the velocities' stds, which
 * no page draws. */
interface VelocityGrid {
  positions_m: number[];
  elevations_m: number[];
  shear_velocities_m_per_s: (number | null)[][];
  ground_elevations_m: number[];
  floor_elevations_m: number[]; // per column, the elevation its models end at
  compressional_velocities_m_per_s: (number | null)[][] | null;
  densities_kg_per_m3: (number | null)[][] | null;
}

/** sigpipe's LineSection: the windows' models as a section, and what the data inform of it. */
interface LineSection {
  grid: VelocityGrid;
  // Each window's column, how deep its data inform it as its inversion measured.
  windows: SectionWindow[];
  // Per column: the elevation down to which the data inform it, smoothed as the section.
  informed_elevations_m: (number | null)[];
  // The fraction of the kept models with an interface (null: not known).
  interface_fractions: (number | null)[][];
  // The kept models' relative uncertainty of their shear velocities, U = (P90 - P10) / (2 P50),
  // a fraction (null: not known): the depth informed read from it.
  shear_velocity_uncertainties: (number | null)[][];
}

/** The legend's swatch of the veil: the Vs colours seen through it. */
function veiled(veil: string): string {
  const stops = [0.15, 0.5, 0.85].map((t) => `rgb(${terrain(t).join(", ")})`);
  return `linear-gradient(${veil}, ${veil}), linear-gradient(90deg, ${stops.join(", ")})`;
}

// The chains as their result holds them (their count, exchanges, moves); what their report
// measured (samples kept, acceptance, convergence, steps, bounds, fits) only with it.
function ModelTable({ card }: { card: InversionCard }) {
  // The half-space's own row, when the layers were given.
  const layerCount = card.prior?.layering === "fixed" ? card.prior.layers.length : 0;
  return (
    <div className="viz-section">
      <ul className="viz-step-lines viz-model-facts">
        <li>
          {card.sampling?.chain_count} chains
          {card.chain_sample_count > 0 && `, ${written(card.chain_sample_count)} samples each kept`}
        </li>
        {card.acceptance_fractions.length > 0 && (
          <li>Moves accepted by each chain: {card.acceptance_fractions.map((acceptanceFraction) => `${num(100 * acceptanceFraction)} %`).join(" · ")}</li>
        )}
        {card.exchange_fraction != null && <li>Exchanges between tempered copies: {num(100 * card.exchange_fraction)} %</li>}
      </ul>
      {card.convergence.length > 0 && (
        <div className="viz-table-wrap">
          <table className="viz-table">
            <thead>
              <tr>
                <th>Parameter</th>
                <th className="num" data-tip={"Prior\nThe range the chains could sample"}>Prior</th>
                <th className="num" data-tip={"Median\nOf every chain's models"}>Median</th>
                <th className="num" data-tip={"10–90 %\nWhere 80 % of the models lie"}>10–90 %</th>
                <th className="num" data-tip={"R-hat\nHow well the chains agree: 1 when they agree"}>R-hat</th>
                <th className="num" data-tip={"Effective samples\nThe independent samples the chains hold"}>Effective samples</th>
                <th className="num" data-tip={"Lag-1 autocorrelation\nHow much each sample repeats the one before it"}>Lag-1 autocorrelation</th>
                <th className="num" data-tip={"Step\nThe sampler's typical move"}>Step</th>
              </tr>
            </thead>
            <tbody>
              {card.convergence.map((row) => (
                <tr key={row.parameter}>
                  <td>
                    {parameterLabel(row.parameter)}
                    {row.parameter === `vs${layerCount}` ? " (half-space)" : ""}
                  </td>
                  <td className="num">
                    {row.fixed != null ? (
                      <span className="faint" data-tip="Not sampled">
                        fixed
                      </span>
                    ) : row.prior ? (
                      `${num(row.prior[0])}–${num(row.prior[1])}`
                    ) : (
                      "—"
                    )}
                  </td>
                  <td className="num">
                    <b>{num(row.median)}</b>
                  </td>
                  <td className="num">{row.low !== null && row.high !== null ? `${num(row.low)}–${num(row.high)}` : "—"}</td>
                  <td className="num">{num(row.rhat)}</td>
                  <td className="num">{num(row.ess)}</td>
                  <td className="num">{num(row.autocorrelation)}</td>
                  <td className="num">
                    {row.step_relative && row.step != null ? `${num(100 * row.step)} %` : num(row.step)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <MovesTable card={card} />
      <BoundsTable card={card} />
      <FitsTable card={card} />
    </div>
  );
}

// The moves of the chains when the data chose the layers, as the sampler names them.
const MOVES: Record<string, [string, string]> = {
  birth: ["Birth", "A layer added"],
  death: ["Death", "A layer removed"],
  interface: ["Interface", "An interface's own move"],
  relocate: ["Relocate", "An interface drawn anew between its neighbours"],
  vs: ["Vs", "A layer's own Vs"],
  noise: ["Noise factor", "The factor on the picks' uncertainties"],
  shift: ["Shift", "Every Vs together"],
  stretch: ["Stretch", "Every depth together"],
};

function MovesTable({ card }: { card: InversionCard }) {
  const moves = Object.entries(card.move_acceptance_fractions ?? {});
  if (!moves.length) return null;
  return (
    <div className="viz-table-wrap">
      <table className="viz-table">
        <thead>
          <tr>
            <th data-tip={"How the chains moved\nMedian of the chains"}>Move</th>
            <th className="num">Accepted</th>
            <th className="num" data-tip="Relative to the value moved">Step</th>
          </tr>
        </thead>
        <tbody>
          {moves.map(([move, acceptanceFraction]) => {
            const [label, tip] = MOVES[move] ?? [move, ""];
            const stepFraction = card.move_step_fractions?.[move];
            return (
              <tr key={move}>
                <td data-tip={tip || undefined}>{label}</td>
                <td className="num">{num(100 * acceptanceFraction)} %</td>
                <td className="num">{stepFraction != null ? `${num(100 * stepFraction)} %` : "—"}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

// The parameters the bounds are watched on when the data chose the layers.
const BOUND_LABELS: Record<string, string> = {
  top_vs: "Top Vs [m/s]",
  half_space_vs: "Half-space Vs [m/s]",
  deepest_interface: "Deepest interface [m]",
  layers: "Layers",
};

function BoundsTable({ card }: { card: InversionCard }) {
  const piled = card.bound_fractions.filter((bound) => bound.fraction > 0);
  if (!piled.length) return null;
  return (
    <div className="viz-table-wrap">
      <table className="viz-table">
        <thead>
          <tr>
            <th data-tip={"Samples at a prior's bound\nThe data would go further"}>At a bound</th>
            <th className="num">Bound</th>
            <th className="num">Samples</th>
          </tr>
        </thead>
        <tbody>
          {piled.map((bound) => (
            <tr key={`${bound.parameter}-${bound.bound}`}>
              <td>{BOUND_LABELS[bound.parameter] ?? parameterLabel(bound.parameter)}</td>
              <td className="num">
                {bound.bound} {num(bound.value)}
              </td>
              <td className="num">{num(100 * bound.fraction)} %</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const BAND_LABELS = ["Short", "Middle", "Long"];

function FitsTable({ card }: { card: InversionCard }) {
  if (!card.fits.length) return null;
  const bands = card.fits[0].bands;
  return (
    <div className="viz-table-wrap">
      <table className="viz-table">
        <thead>
          <tr>
            <th data-tip={"Each model's curve against the picks\nIn uncertainties"}>Fit</th>
            <th className="num">Misfit</th>
            {bands.map((band, i) => (
              <th key={i} className="num" data-tip={`Wavelengths ${num(band.wavelength_band_m[0])}–${num(band.wavelength_band_m[1])} m`}>
                {bands.length === 3 ? BAND_LABELS[i] : `Band ${i + 1}`}
              </th>
            ))}
            <th className="num" data-tip="Picks the model has no fundamental mode at">Missing</th>
          </tr>
        </thead>
        <tbody>
          {card.fits.filter((fit) => fit.model === MODEL).map((fit) => (
            <tr key={fit.model}>
              <td>{MODEL_LABELS[fit.model] ?? fit.model}</td>
              <td className="num">{num(fit.misfit)}</td>
              {fit.bands.map((band, i) => (
                <td key={i} className="num">
                  {num(band.misfit)}
                </td>
              ))}
              <td className="num">{fit.missing_point_count}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** The window's chains as its inversion saved them, read again once the run is `measured`. */
function ChainsView({ folder, xmidM, measured }: { folder: string; xmidM: number; measured: number }) {
  const chains = useJson<Chains>(`${API}/quality/inversion/chains/${at(folder)}/${xmidM}`, measured);
  const [parameter, setParameter] = useState<string | null>(null);
  const data = chains.shown;
  if (chains.needsMeasuring) return <MeasureCallout>{chains.error}</MeasureCallout>;
  if (chains.error) return <Empty>{chains.error}</Empty>;
  if (!data) return <Skeleton height={200} />;
  const traces = data.traces.find((one) => one.parameter === parameter) ?? data.traces[0];
  const marginal = data.marginals.find((one) => one.parameter === traces?.parameter);
  return (
    <div className={chains.loading ? "viz-stale" : undefined}>
      <PlotBox>
        <div className="viz-toolbar boxed" style={{ marginTop: 8 }}>
          <label className="viz-field">
            Parameter
            <select value={traces?.parameter ?? ""} onChange={(e) => setParameter(e.target.value)}>
              {data.traces.map((one) => (
                <option key={one.parameter} value={one.parameter}>
                  {parameterLabel(one.parameter)}
                </option>
              ))}
            </select>
          </label>
          <span className="viz-small viz-muted">
            <ChainLegend chainCount={traces?.values.length ?? 0} />
          </span>
          <BoxTools />
        </div>
        {traces && <ChainTracesCanvas traces={traces} prior={marginal ? [marginal.min_value, marginal.max_value] : undefined} />}
      </PlotBox>
      <PlotBox>
        <div style={{ marginTop: 12 }}>
          <PlotHead title="Marginals within the priors (dashed: a flat posterior)" />
        </div>
        <MarginalsGrid marginals={data.marginals} />
      </PlotBox>
    </div>
  );
}

export function InversionPanel({
  folder,
  selected,
  xmidM,
  measured,
  done,
  overview,
  onSelect,
}: {
  folder: string;
  selected: string | null;
  /** The selected window's middle (m), as the run's card sends it with its key. */
  xmidM: number | null;
  /** Bumped once the run is measured again: its card reads its report again, the line its
   * section and comparisons, the window its chains. */
  measured: number;
  /** The windows holding an inversion, measured or not (the run card's count). */
  done: number;
  overview: Overview | null;
  onSelect: (key: string) => void;
}) {
  const model = MODEL;
  // The section smoothed along the line unless switched off.
  const [smoothing, setSmoothing] = useState(true);
  // The depth each window's data inform, over the sections.
  const [informed, setInformed] = useState(true);
  const colours = canvasPalette(useTheme());
  const [vsMin, setVsMin] = useState("");
  const [vsMax, setVsMax] = useState("");
  const [curveAxis, setCurveAxis] = useState<CurveAxis>("frequency");
  const [chainsOpen, setChainsOpen] = useState(false);
  // The picked and modeled pseudo-sections' vertical axis.
  const [comparisonAxis, setComparisonAxis] = useState<"frequency" | "wavelength">("frequency");
  const zoomLink = useZoomLink(folder);
  const card = useJson<InversionCard>(
    xmidM !== null ? `${API}/quality/inversion/card/${at(folder)}/${xmidM}?model=${model}` : null,
    measured,
  );
  const section = useJson<LineSection>(
    `${API}/inversion/velocity_section/${at(folder)}?lateral_smoothing=${smoothing}`,
    measured,
  );
  // Smoothed or not, the last section stays until the next is made.
  const sectioned = section.shown;
  const overlay: InformedOverlay | undefined =
    informed && sectioned
      ? {
          informed_elevations_m: sectioned.informed_elevations_m,
          windows: sectioned.windows,
          floor_elevations_m: sectioned.grid.floor_elevations_m,
        }
      : undefined;
  const counts = useJson<ModeCount[]>(`${API}/dispersion_image_modes/${at(folder)}`);
  const modes = (counts.data ?? []).map(({ mode }) => mode);
  const saved = useRunFigures(folder);
  const modelLabel = MODEL_LABELS[model] ?? model;
  const inverted = done > 0;
  const pick = (positionM: number) => {
    const cell = nearestCell(overview?.cells ?? [], positionM);
    if (cell) onSelect(cell.key);
  };
  const range = {
    min: vsMin === "" ? undefined : Number(vsMin),
    max: vsMax === "" ? undefined : Number(vsMax),
  };

  const inversionCard = card.shown;
  return (
    <>
      {!inverted ? (
        <section className="viz-section viz-card">
          <Empty>No window inverted yet: invert them in Seismic inversion.</Empty>
        </section>
      ) : (
        <>
          {selected && (
            <div className="viz-section">
              <UnitCard
                stage="inversion"
                card={inversionCard}
                error={card.error}
                selected={selected}
                loading={card.loading}
                cells={overview?.cells ?? []}
                onSelect={onSelect}
                details={
                  inversionCard?.inverted && (
                    <>
                      <Fold title="Model and sampling">
                        <ModelTable card={inversionCard} />
                      </Fold>
                      <Fold title="Chains and marginals" open={chainsOpen} onToggle={setChainsOpen}>
                        {chainsOpen && xmidM !== null && <ChainsView folder={folder} xmidM={xmidM} measured={measured} />}
                      </Fold>
                      <SavedFigures
                        figures={inversionCard.figures.map((name) => ({
                          name: name.replaceAll("_", " "),
                          url: `${API}/quality/inversion/figure/${at(folder)}/${xmidM}/${name}`,
                        }))}
                      />
                    </>
                  )
                }
              >
                {inversionCard?.inverted && (
                  <div className="viz-plots-2">
                    {inversionCard.profile ? (
                      <ShearVelocityProfilePlot profile={inversionCard.profile} />
                    ) : (
                      <Empty>No model saved.</Empty>
                    )}
                    {inversionCard.curve ? (
                      <div>
                        <CurveFitPlot
                          curve={inversionCard.curve}
                          axis={curveAxis}
                          modeled={`modeled (${modelLabel})`}
                          aside={
                            <Segmented
                              size="sm"
                              label="Along"
                              value={curveAxis}
                              onChange={setCurveAxis}
                              options={[
                                { value: "frequency", label: "Frequency" },
                                { value: "wavelength", label: "Wavelength" },
                              ]}
                            />
                          }
                        />
                      </div>
                    ) : (
                      <Empty>No picked curve.</Empty>
                    )}
                  </div>
                )}
              </UnitCard>
            </div>
          )}
          <Card
            className="viz-section"
            icon={<LayersIcon size={17} />}
            title="Vs, uncertainty and interface sections"
            plots
            hint={
              "Of the kept models\nVs: their median at each depth, P50\n" +
              "Vs uncertainty: (P90 − P10) / (2 P50), %\n" +
              "Interfaces: the share placing a layer boundary there"
            }
            aside={
              <div className="viz-toolbar" style={{ margin: 0 }}>
                <div
                  className="viz-field"
                  data-tip={DEPTH_INFORMED_TIP}
                >
                  Depth informed
                  <Segmented
                    size="sm"
                    label="Depth informed"
                    value={informed ? "on" : "off"}
                    onChange={(one) => setInformed(one === "on")}
                    options={[
                      { value: "off", label: "Off" },
                      { value: "on", label: "On" },
                    ]}
                  />
                </div>
                <SmoothingSwitch on={smoothing} onChange={setSmoothing} />
                <div className="viz-field center">
                  Vs range (m/s)
                  <div className="viz-range">
                    <input type="number" placeholder="Min" value={vsMin} onChange={(e) => setVsMin(e.target.value)} />
                    <span className="viz-muted">–</span>
                    <input type="number" placeholder="Max" value={vsMax} onChange={(e) => setVsMax(e.target.value)} />
                  </div>
                </div>
              </div>
            }
          >
            {sectioned ? (
              <>
                <VelocitySectionCanvas
                  positionsM={sectioned.grid.positions_m}
                  elevationsM={sectioned.grid.elevations_m}
                  values={sectioned.grid.shear_velocities_m_per_s}
                  colorLabel="Vs (m/s)"
                  colormap={terrain}
                  height={200}
                  link={zoomLink}
                  colorRange={range}
                  marker={xmidM ?? undefined}
                  onPick={pick}
                  informed={overlay}
                />
                <VelocitySectionCanvas
                  positionsM={sectioned.grid.positions_m}
                  elevationsM={sectioned.grid.elevations_m}
                  values={sectioned.shear_velocity_uncertainties}
                  colorLabel="Vs uncertainty (%)"
                  formatValue={formatPercents}
                  colormap={afmhotR}
                  height={200}
                  link={zoomLink}
                  marker={xmidM ?? undefined}
                  onPick={pick}
                  informed={overlay}
                />
                {sectioned.interface_fractions.some((row) => row.some((value) => value !== null)) ? (
                  <VelocitySectionCanvas
                    positionsM={sectioned.grid.positions_m}
                    elevationsM={sectioned.grid.elevations_m}
                    values={sectioned.interface_fractions}
                    colorLabel="Interfaces (%)"
                    formatValue={formatPercents}
                    colormap={interfaceColours}
                    colorRange={{ min: 0 }}
                    height={200}
                    link={zoomLink}
                    marker={xmidM ?? undefined}
                    onPick={pick}
                    informed={overlay}
                  />
                ) : (
                  <Empty>Interfaces: invert again to see them.</Empty>
                )}
                {overlay?.windows.some((one) => one.informed_depth_m !== null) && (
                  <div className="viz-legend-inline">
                    <span style={{ color: colours.informed }} data-tip={DEPTH_INFORMED_TIP}>
                      <i className="dashed" style={{ borderTopWidth: 1 }} />
                      depth informed
                    </span>
                    <span data-tip={DEPTH_INFORMED_TIP}>
                      <i className="area" style={{ background: veiled(colours.veil) }} />
                      not informed by the data
                    </span>
                  </div>
                )}
              </>
            ) : section.needsMeasuring ? (
              <MeasureCallout>{section.error}</MeasureCallout>
            ) : section.missing ? (
              <Empty>{section.error}</Empty>
            ) : section.error ? (
              <ErrorBox message={`Not loaded: ${section.error}`} />
            ) : (
              <Skeleton height={640} />
            )}
            <SavedFigures
              figures={runFigures(folder, saved, ["SeismicInversion_VelocitySection", "SeismicInversion_LineSummary"])}
            />
          </Card>
          {modes.length > 0 && (
            <Card
              className="viz-section"
              icon={<StrataIcon size={17} />}
              title="Picked and modeled pseudo-sections"
              plots
              aside={
                <Segmented
                  size="sm"
                  label="Vertical axis"
                  value={comparisonAxis}
                  onChange={setComparisonAxis}
                  options={[
                    { value: "frequency", label: "Frequency" },
                    { value: "wavelength", label: "Wavelength" },
                  ]}
                />
              }
            >
              <div className="stack">
                {modes.map((mode) => (
                  <ComparedSection
                    key={mode}
                    folder={folder}
                    mode={mode}
                    axis={comparisonAxis}
                    windows={overview?.cells.length ?? 0}
                    measured={measured}
                    marker={xmidM ?? undefined}
                    onPick={pick}
                  />
                ))}
              </div>
              <SavedFigures figures={runFigures(folder, saved, "SeismicInversion_PseudoSectionComparison")} />
            </Card>
          )}
        </>
      )}
    </>
  );
}

/** One mode's picked curves against the model's along the line (rayleigh_0, rayleigh_1…), as the picking page
 * heads them: the windows holding both, as the line was saved, read again once the run is
 * `measured`. */
function ComparedSection({
  folder,
  mode,
  axis,
  windows,
  measured,
  marker,
  onPick,
}: {
  folder: string;
  mode: number;
  axis: "frequency" | "wavelength";
  windows: number;
  measured: number;
  marker?: number;
  onPick: (positionM: number) => void;
}) {
  const comparison = useJson<ComparisonGrids>(
    `${API}/inversion/pseudo_section_comparison/${at(folder)}/${mode}`,
    measured,
  );
  return (
    <div>
      <ModeHead mode={mode} count={comparison.data?.positions_m.length} total={windows} unit="windows" />
      {comparison.data ? (
        <PseudoSectionComparisonCanvas
          comparison={comparison.data}
          velocityLabel="Phase velocity (m/s)"
          mode={axis}
          marker={marker}
          onPick={onPick}
        />
      ) : comparison.needsMeasuring ? (
        <MeasureCallout>{comparison.error}</MeasureCallout>
      ) : comparison.missing ? (
        <p className="faint">{comparison.error}</p>
      ) : comparison.error ? (
        <ErrorBox message={`Not loaded: ${comparison.error}`} />
      ) : (
        <Skeleton height={420} />
      )}
    </div>
  );
}
