import { useState } from "react";
import { API } from "../../api";
import { bound, num, pct, written } from "../../kit/numbers";
import { canvasPalette, useTheme } from "../../theme";
import { COLOR_MAPS } from "../../plots/colormaps";
import { LayersIcon, StrataIcon } from "../../kit/icons";
import {
  Card,
  Empty,
  Failed,
  Loading,
  NumberField,
  PlotBox,
  PlotHead,
  Segmented,
  SelectField,
  Toggle,
} from "../../kit/kit";
import { ModeHead } from "../../plots/PseudoSectionCanvas";
import { PseudoSectionComparisonCanvas } from "../../plots/PseudoSectionComparisonCanvas";
import { useZoomLink } from "../../plots/useZoom";
import {
  VelocitySectionCanvas,
  type InformedOverlay,
} from "../../plots/VelocitySectionCanvas";
import { ChainTracesCanvas, MarginalsGrid } from "./ChainPlots";
import { DEPTH_INFORMED_TIP, halfSpaceSeries, MODEL_LABELS, moveWords, parameterLabel, stepText, WHOLE_RANGE_TIP } from "./format";
import { MeasureCallout } from "./Measure";
import { UnitCard } from "./panel";
import { type CurveAxis } from "./fit";
import { CurveFitPlot, ShearVelocityColumnPlot } from "./plots";
import { runFigures, useRunFigures } from "./runFigures";
import { Fold, SavedFigures, SmoothingSwitch } from "./ui";
import { ModelSectionPopup } from "./ModelSectionPopup";
import { holdSaid, type RunState } from "../../components/runHold";
import { nearestCell } from "./cells";
import { useJson } from "../../kit/useJson";
import type {
  SchemaChains as Chains,
  SchemaComparisonGrids as ComparisonGrids,
  SchemaInversionCard as InversionCard,
  SchemaProfileSection as ProfileSection,
  SchemaModeCount as ModeCount,
  SchemaModelName as ModelName,
  SchemaOverview as Overview,
} from "../../schema";
import { AXES } from "../../plots/plotDraw";

// The seismic inversion stage: the display settings, the selected window's card (how deep its
// data inform its model, its fit, its chains, what it ran with), its
// model against depth beside its curve against the model's, and along the profile, the Vs section
// and its spread, and the picked curves against the models'.

const at = (folder: string) => encodeURIComponent(folder);

// The interfaces' shares, mostly under a third where the models agree only roughly: coloured by
// their square root, so that those show too (the colour bar keeps the shares).
const interfaceColours = (t: number) => COLOR_MAPS.interface_fraction(Math.sqrt(t));
// A fraction in the percents the colour bars and hovers of shares and uncertainties write.
const formatPercents = (fraction: number) => num(100 * fraction, 2);

// The model shown, the only one: at each depth, the kept models' median Vs. The inversion saves
// the others too (sigpipe's measures read the layered median).
const MODEL: ModelName = "ensemble";

/** The legend's swatch of the veil: the Vs colours seen through it. */
function veiled(veil: string): string {
  // The Vs scale greyed (its luminosity, which the sections' veil keeps), under the veil.
  const stops = [0.15, 0.5, 0.85].map((t) => {
    const [r, g, b] = COLOR_MAPS.shear_velocity(t);
    const grey = Math.round(0.3 * r + 0.59 * g + 0.11 * b);
    return `rgb(${grey}, ${grey}, ${grey})`;
  });
  return `linear-gradient(${veil}, ${veil}), linear-gradient(90deg, ${stops.join(", ")})`;
}

// The chains as their result holds them (their count, exchanges, moves); what their report
// measured (samples kept, acceptance, convergence, steps, bounds, fits) only with it.
function ModelTable({ card }: { card: InversionCard }) {
  // The half-space's own row, when the layers were given.
  const layerCount = card.prior?.kind === "fixed" ? card.prior.layers.length : 0;
  return (
    <div className="viz-section">
      <ul className="viz-step-lines viz-model-facts">
        <li>
          {card.sampling?.chain_count} chains
          {card.chain_sample_count > 0 && `, ${written(card.chain_sample_count)} samples kept per chain`}
        </li>
        {card.acceptance_fractions.length > 0 && (
          <li>Moves accepted by each chain: {card.acceptance_fractions.map((acceptanceFraction) => pct(acceptanceFraction)).join(" · ")}</li>
        )}
        {card.exchange_fraction != null && <li>Exchanges between tempered copies: {pct(card.exchange_fraction)}</li>}
      </ul>
      {card.convergence.length > 0 && (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Parameter</th>
                <th className="num" data-tip={"Prior\nThe range the chains could sample"}>Prior</th>
                <th className="num" data-tip={"Median\nOf every chain's models"}>Median</th>
                <th className="num" data-tip={"10–90 %\nWhere 80 % of the models lie"}>10–90 %</th>
                <th className="num" data-tip={"R-hat\n1 when the chains agree"}>R-hat</th>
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
                    {row.parameter === halfSpaceSeries(layerCount) ? " (half-space)" : ""}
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
                  <td className="num" data-tip={row.step_whole_range ? WHOLE_RANGE_TIP : undefined}>
                    {stepText(row.step, row.step_relative, row.step_whole_range)}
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

function MovesTable({ card }: { card: InversionCard }) {
  const moves = Object.entries(card.move_acceptance_fractions ?? {});
  if (!moves.length) return null;
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th data-tip={"How the chains moved\nMedian of the chains"}>Move</th>
            <th className="num">Accepted</th>
            <th className="num" data-tip="Relative to the value moved">Step</th>
          </tr>
        </thead>
        <tbody>
          {moves.map(([move, acceptanceFraction]) => {
            const [label, tip] = moveWords(move);
            const stepFraction = card.move_step_fractions?.[move];
            const wholeRange = card.whole_range_moves.includes(move);
            return (
              <tr key={move}>
                <td data-tip={tip || undefined}>{label}</td>
                <td className="num">{pct(acceptanceFraction)}</td>
                <td className="num" data-tip={wholeRange ? WHOLE_RANGE_TIP : undefined}>
                  {stepText(stepFraction, true, wholeRange)}
                </td>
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
  shear_velocity_m_per_s_of_top_layer: "Top Vs (m/s)",
  shear_velocity_m_per_s_of_half_space: "Half-space Vs (m/s)",
  depth_m_of_deepest_interface: "Deepest interface (m)",
  layer_count: "Layers",
};

function BoundsTable({ card }: { card: InversionCard }) {
  const piled = card.bound_fractions.filter((bound) => bound.fraction > 0);
  if (!piled.length) return null;
  return (
    <div className="table-wrap">
      <table>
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
              <td className="num">{pct(bound.fraction)}</td>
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
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th data-tip={"Each model's curve against the picks\nIn uncertainties"}>Fit</th>
            <th className="num">Misfit</th>
            {bands.map((band, i) => (
              <th key={i} className="num" data-tip={`Wavelengths ${num(band.wavelength_band_m[0])}–${num(band.wavelength_band_m[1])} m`}>
                {bands.length === 3 ? BAND_LABELS[i] : `Band ${i + 1}`}
              </th>
            ))}
            <th className="num" data-tip="Picks with no modeled fundamental mode">Missing</th>
          </tr>
        </thead>
        <tbody>
          {card.fits.filter((fit) => fit.model === MODEL).map((fit) => (
            <tr key={fit.model}>
              <td>{MODEL_LABELS[fit.model] ?? fit.model}</td>
              <td className="num">{num(fit.normalized_rms)}</td>
              {fit.bands.map((band, i) => (
                <td key={i} className="num">
                  {num(band.normalized_rms)}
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
  const chains = useJson<Chains>(`${API}/visualization/${at(folder)}/inversion/${xmidM}/chains`, measured);
  const [parameter, setParameter] = useState<string | null>(null);
  const data = chains.shown;
  if (chains.needsMeasuring) return <MeasureCallout>{chains.error}</MeasureCallout>;
  if (chains.missing) return <Empty title={chains.error} />;
  if (chains.error) return <Failed title="The chains could not be read">{chains.error}</Failed>;
  if (!data) return <Loading what="Reading the window's chains…" height={200} />;
  const traces = data.traces.find((one) => one.parameter === parameter) ?? data.traces[0];
  const marginal = data.marginals.find((one) => one.parameter === traces?.parameter);
  return (
    <div className={chains.loading ? "stale" : undefined}>
      <PlotBox>
        <PlotHead title="Samples along each chain">
          <SelectField
            label="Parameter"
            value={traces?.parameter ?? ""}
            onChange={setParameter}
          >
            {data.traces.map((one) => (
              <option key={one.parameter} value={one.parameter}>
                {parameterLabel(one.parameter)}
              </option>
            ))}
          </SelectField>
        </PlotHead>
        {traces && <ChainTracesCanvas traces={traces} prior={marginal ? [marginal.min_value, marginal.max_value] : undefined} />}
      </PlotBox>
      <PlotBox>
        <PlotHead title="Marginals within the priors (dashed: a flat posterior)" />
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
  held,
  onSelect,
}: {
  folder: string;
  selected: string | null;
  /** The selected window's middle (m), as the run's card sends it with its key. */
  xmidM: number | null;
  /** Bumped once the run is measured again: its card reads its report again, the profile its
   * section and comparisons, the window its chains. */
  measured: number;
  /** The windows holding an inversion, measured or not (the run card's count). */
  done: number;
  overview: Overview | null;
  /** What holds the run (null: nothing): its section made a drawing once it ends. */
  held: RunState | null;
  onSelect: (key: string) => void;
}) {
  const model = MODEL;
  // The section smoothed along the profile unless switched off.
  const [smoothing, setSmoothing] = useState(true);
  // The depth each window's data inform, over the sections.
  const [informed, setInformed] = useState(true);
  const colours = canvasPalette(useTheme());
  // The Vs the section's colours span, each end empty (NaN) where the section's own.
  const [vsMinMPerS, setVsMinMPerS] = useState(Number.NaN);
  const [vsMaxMPerS, setVsMaxMPerS] = useState(Number.NaN);
  const [curveAxis, setCurveAxis] = useState<CurveAxis>("frequency");
  const [chainsOpen, setChainsOpen] = useState(false);
  // The section made a Modeling drawing, in a popup.
  const [modeling, setModeling] = useState(false);
  // The picked and modeled pseudo-sections' vertical axis.
  const [comparisonAxis, setComparisonAxis] = useState<"frequency" | "wavelength">("frequency");
  const zoomLink = useZoomLink(folder);
  const card = useJson<InversionCard>(
    xmidM !== null ? `${API}/visualization/${at(folder)}/inversion/${xmidM}/card?model=${model}` : null,
    measured,
  );
  const section = useJson<ProfileSection>(
    `${API}/inversion/${at(folder)}/velocity_section?lateral_smoothing=${smoothing}`,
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
  // Under each section drawing it: the depth the data inform, and the veil below it.
  const informedLegend = overlay?.windows.some((one) => one.informed_depth_m !== null) ? (
    <>
      <span data-tip={DEPTH_INFORMED_TIP}>
        <i className="dashed" style={{ color: colours.informed, borderTopWidth: 1 }} />
        Depth informed
      </span>
      <span data-tip={DEPTH_INFORMED_TIP}>
        <i className="area" style={{ background: veiled(colours.veil) }} />
        Not informed by the data
      </span>
    </>
  ) : null;
  const counts = useJson<ModeCount[]>(`${API}/dispersion/${at(folder)}/modes`);
  const modes = (counts.data ?? []).map(({ mode }) => mode);
  const saved = useRunFigures(folder);
  const modelLabel = MODEL_LABELS[model] ?? model;
  const inverted = done > 0;
  const pick = (positionM: number) => {
    const cell = nearestCell(overview?.cells ?? [], positionM);
    if (cell) onSelect(cell.key);
  };
  const range = {
    min: bound(vsMinMPerS) ?? undefined,
    max: bound(vsMaxMPerS) ?? undefined,
  };

  const inversionCard = card.shown;
  return (
    <>
      {!inverted ? (
        <Card className="viz-section">
          <Empty title="No inversion yet. Invert in Seismic inversion." />
        </Card>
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
                        figures={Object.entries(inversionCard.figures).map(([name, file]) => ({
                          name: name.replaceAll("_", " "),
                          url: `${API}/visualization/${at(folder)}/figures/${encodeURIComponent(file)}?xmid_m=${xmidM}`,
                        }))}
                      />
                    </>
                  )
                }
              >
                {inversionCard?.inverted && (
                  <div className="viz-plots-2">
                    {inversionCard.column ? (
                      <ShearVelocityColumnPlot column={inversionCard.column} />
                    ) : (
                      <Empty title="No model saved." />
                    )}
                    {inversionCard.curves.length > 0 ? (
                      <div>
                        <CurveFitPlot
                          curves={inversionCard.curves}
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
                      <Empty title="No picked curve." />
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
              "Interfaces: the fraction placing a layer boundary there"
            }
            aside={
              <>
                <Toggle label="Depth informed" checked={informed} onChange={setInformed} title={DEPTH_INFORMED_TIP} />
                <SmoothingSwitch on={smoothing} onChange={setSmoothing} />
                <button
                  type="button"
                  className="secondary"
                  disabled={!sectioned || held !== null}
                  data-tip={
                    held !== null
                      ? holdSaid(held)
                      : !sectioned && section.error
                        ? section.error
                        : "A Modeling drawing over this section"
                  }
                  onClick={() => setModeling(true)}
                >
                  <StrataIcon size={15} />
                  Model this section
                </button>
                <div className="viz-range">
                  <NumberField
                    label="Vs from"
                    unit="m/s"
                    value={vsMinMPerS}
                    optional="auto"
                    gt={0}
                    step={10}
                    title={"Lowest Vs on the color scale\nEmpty means the section's lowest"}
                    onChange={setVsMinMPerS}
                  />
                  <NumberField
                    label="Vs to"
                    unit="m/s"
                    value={vsMaxMPerS}
                    optional="auto"
                    gt={bound(vsMinMPerS) ?? 0}
                    step={10}
                    title={"Highest Vs on the color scale\nEmpty means the section's highest"}
                    onChange={setVsMaxMPerS}
                  />
                </div>
              </>
            }
          >
            {sectioned ? (
              <>
                <VelocitySectionCanvas
                  positionsM={sectioned.grid.positions_m}
                  elevationsM={sectioned.grid.elevations_m}
                  values={sectioned.grid.shear_velocities_m_per_s}
                  colorLabel={AXES.shearVelocity}
                  colormap={COLOR_MAPS.shear_velocity}
                  height={200}
                  link={zoomLink}
                  colorRange={range}
                  marker={xmidM ?? undefined}
                  onPick={pick}
                  informed={overlay}
                  legend={informedLegend}
                />
                <VelocitySectionCanvas
                  positionsM={sectioned.grid.positions_m}
                  elevationsM={sectioned.grid.elevations_m}
                  values={sectioned.shear_velocity_uncertainties}
                  colorLabel="Vs uncertainty (%)"
                  formatValue={formatPercents}
                  colormap={COLOR_MAPS.shear_velocity_std}
                  height={200}
                  link={zoomLink}
                  marker={xmidM ?? undefined}
                  onPick={pick}
                  informed={overlay}
                  legend={informedLegend}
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
                    legend={informedLegend}
                  />
                ) : (
                  <Empty title="Interfaces: invert again to see them." />
                )}
              </>
            ) : section.needsMeasuring ? (
              <MeasureCallout>{section.error}</MeasureCallout>
            ) : section.missing ? (
              <Empty title={section.error} />
            ) : section.error ? (
              <Failed title="The Vs sections could not be read">{section.error}</Failed>
            ) : (
              <Loading what="Reading the Vs sections…" height={640} />
            )}
            <SavedFigures
              figures={runFigures(folder, saved, ["SeismicInversion_VelocitySection", "SeismicInversion_ProfileSummary"])}
            />
            <ModelSectionPopup folder={folder} smoothing={smoothing} held={held} open={modeling} onClose={() => setModeling(false)} />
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

/** One mode's picked curves against the model's along the profile (rayleigh_0, rayleigh_1…), as the picking page
 * heads them: the windows holding both, as the profile was saved, read again once the run is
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
    `${API}/inversion/${at(folder)}/pseudo_section_comparison/${mode}`,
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
        <Empty title={comparison.error} />
      ) : comparison.error ? (
        <Failed title="The pseudo-sections could not be read">{comparison.error}</Failed>
      ) : (
        <Loading what="Reading the picked and modeled pseudo-sections…" height={420} />
      )}
    </div>
  );
}
