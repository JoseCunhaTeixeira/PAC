import { useState } from "react";
import { API } from "../../api";
import { terrain, viridis } from "../colormaps";
import { LayersIcon, OutcropIcon, StrataIcon } from "../icons";
import { Card, Segmented } from "../kit";
import { ModeHead } from "../PseudoSectionCanvas";
import { PetroSectionCanvas, type PetroGrid } from "../PetroSectionCanvas";
import { PseudoSectionComparisonCanvas, type ComparisonGrids } from "../PseudoSectionComparisonCanvas";
import { useZoomLink } from "../useZoom";
import { VelocitySectionCanvas } from "../VelocitySectionCanvas";
import { xmidOf } from "./format";
import { MeasureCallout } from "./Measure";
import { UnitCard } from "./panel";
import { CurveFitPlot, SoilColumnView, type CurveAxis } from "./plots";
import type { Overview, PetroCard } from "./types";
import { runFigures, useRunFigures } from "./runFigures";
import { Empty, ErrorBox, SavedFigures, Skeleton, SmoothingSwitch } from "./ui";
import { nearestCell } from "./cells";
import { useJson } from "./useJson";

// The petrophysical stage: the selected window's card (its soil column, its fit, whether the
// Silex model covers its curve, its measures), and along the line, the soils and N values, the
// rock physics' shear modulus and Vs, and the picked curves against the soil columns'.

const at = (folder: string) => encodeURIComponent(folder);
// The shear moduli come in pascals, written in GPa: they run 0.05 to 0.5, so one decimal would
// round them all away.
const PA_PER_GPA = 1_000_000_000;
const formatGPa = (shearModulusPa: number) => (shearModulusPa / PA_PER_GPA).toFixed(2);

/** A section the server failed to make: not one it has none of (a 404). */
function failed(loaded: { error: string | null; missing: boolean }): boolean {
  return loaded.error !== null && !loaded.missing;
}

/** The shear modulus along the line, in pascals (the answer's own: sigpipe's grid holds GPa). */
interface ShearModulusSection {
  positions_m: number[];
  elevations_m: number[];
  shear_moduli_pa: (number | null)[][];
}

/** sigpipe's RockPhysicsGrid: a rock-physics quantity along the line, in the section's units (the
 * Vs section's, m/s); a cell outside a column null. */
interface RockPhysicsGrid {
  positions_m: number[];
  elevations_m: number[];
  values: (number | null)[][];
}

export function PetroPanel({
  folder,
  selected,
  measured,
  done,
  overview,
  onSelect,
}: {
  folder: string;
  selected: string | null;
  /** Bumped once the run is measured again: its card reads its report again, the line its
   * sections and comparison. */
  measured: number;
  /** The windows holding a soil column, measured or not (the run card's count). */
  done: number;
  overview: Overview | null;
  onSelect: (key: string) => void;
}) {
  const zoomLink = useZoomLink(folder);
  // The picked and modelled pseudo-sections' vertical axis.
  const [comparisonAxis, setComparisonAxis] = useState<"frequency" | "wavelength">("frequency");
  // The window's curve's axis.
  const [curveAxis, setCurveAxis] = useState<CurveAxis>("frequency");
  // Each section card's own: its sections smoothed along the line unless switched off, as the
  // Vs section.
  const [soilSmoothing, setSoilSmoothing] = useState(true);
  const [rockSmoothing, setRockSmoothing] = useState(true);
  const xmidM = selected ? xmidOf(selected) : null;
  const card = useJson<PetroCard>(
    xmidM !== null ? `${API}/quality/petro/card/${at(folder)}/${xmidM}` : null,
    measured,
  );
  const inverted = done > 0;
  // The line's views take two columns at least.
  const line = done >= 2;
  const saved = useRunFigures(folder);
  const windowSaved = useRunFigures(folder, xmidM !== null ? { xmidM } : null);
  // The line's sections and comparison as it was saved, read again once the run is measured.
  const section = useJson<PetroGrid>(
    line ? `${API}/petro_inversion/section/${at(folder)}?lateral_smoothing=${soilSmoothing}` : null,
    measured,
  );
  const shearModulusLoad = useJson<ShearModulusSection>(
    line ? `${API}/petro_inversion/shear_modulus_section/${at(folder)}?lateral_smoothing=${rockSmoothing}` : null,
    measured,
  );
  const shearVelocityLoad = useJson<RockPhysicsGrid>(
    line ? `${API}/petro_inversion/shear_velocity_section/${at(folder)}?lateral_smoothing=${rockSmoothing}` : null,
    measured,
  );
  const comparison = useJson<ComparisonGrids>(
    line ? `${API}/petro_inversion/pseudo_section_comparison/${at(folder)}` : null,
    measured,
  );
  const pick = (positionM: number) => {
    const cell = nearestCell(overview?.cells ?? [], positionM);
    if (cell) onSelect(cell.key);
  };
  const petroCard = card.shown;
  // Smoothed or not, the last sections stay until the next are made.
  const soils = section.shown;
  const shearModulusSection = shearModulusLoad.shown;
  const shearVelocitySection = shearVelocityLoad.shown;
  // The rock physics' sections not saved: only the run's Measure saves them.
  const rockUnsaved = shearModulusLoad.needsMeasuring || shearVelocityLoad.needsMeasuring;

  return (
    <>
      {!inverted ? (
        <section className="viz-section viz-card">
          <Empty>
            No window of this run has a soil column yet: invert it in the Petrophysical inversion page.
          </Empty>
        </section>
      ) : (
        <>
          {selected && (
            <div className="viz-section">
              <UnitCard
                stage="petro"
                card={petroCard}
                error={card.error}
                selected={selected}
                loading={card.loading}
                cells={overview?.cells ?? []}
                onSelect={onSelect}
                details={
                  petroCard && (
                    <SavedFigures
                      figures={runFigures(folder, windowSaved, "PetroInversion_", xmidM !== null ? { xmidM } : {})}
                    />
                  )
                }
              >
                {petroCard?.column && (
                  <div className="viz-plots-2">
                    <SoilColumnView column={petroCard.column} />
                    {petroCard.curve ? (
                      <CurveFitPlot
                        curve={petroCard.curve}
                        axis={curveAxis}
                        modelled="modelled (soil column)"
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
            icon={<OutcropIcon size={17} />}
            title="Soil type and penetration resistance (N) sections"
            plots
            hint={"N (SPT)\nBlow count: the soil's resistance to a driven sampler"}
            aside={<SmoothingSwitch on={soilSmoothing} onChange={setSoilSmoothing} />}
          >
            {soils ? (
              <PetroSectionCanvas section={soils} marker={xmidM ?? undefined} onPick={pick} />
            ) : !line ? (
              <Empty>Needs 2 windows with a soil column.</Empty>
            ) : section.needsMeasuring ? (
              <MeasureCallout>{section.error}</MeasureCallout>
            ) : section.missing ? (
              <Empty>{section.error}</Empty>
            ) : section.error ? (
              <ErrorBox message={`Not loaded: ${section.error}`} />
            ) : (
              <Skeleton height={380} />
            )}
            <SavedFigures figures={runFigures(folder, saved, "PetroInversion_Section")} />
          </Card>
          {(shearModulusSection || shearVelocitySection || failed(shearModulusLoad) || failed(shearVelocityLoad) || rockUnsaved) && (
            <Card
              className="viz-section"
              icon={<LayersIcon size={17} />}
              title="Shear modulus and Vs sections"
              plots
              hint="Computed from the soil columns (Hertz-Mindlin)"
              aside={<SmoothingSwitch on={rockSmoothing} onChange={setRockSmoothing} />}
            >
              {rockUnsaved && <MeasureCallout>{shearModulusLoad.error ?? shearVelocityLoad.error}</MeasureCallout>}
              {failed(shearModulusLoad) && <ErrorBox message={`Shear modulus not loaded: ${shearModulusLoad.error}`} />}
              {failed(shearVelocityLoad) && <ErrorBox message={`Vs not loaded: ${shearVelocityLoad.error}`} />}
              {shearModulusSection && (
                <VelocitySectionCanvas
                  positionsM={shearModulusSection.positions_m}
                  elevationsM={shearModulusSection.elevations_m}
                  values={shearModulusSection.shear_moduli_pa}
                  colorLabel="Shear modulus (GPa)"
                  colormap={viridis}
                  height={180}
                  formatValue={formatGPa}
                  link={zoomLink}
                  marker={xmidM ?? undefined}
                  onPick={pick}
                />
              )}
              {shearVelocitySection && (
                <VelocitySectionCanvas
                  positionsM={shearVelocitySection.positions_m}
                  elevationsM={shearVelocitySection.elevations_m}
                  values={shearVelocitySection.values}
                  colorLabel="Vs (m/s)"
                  colormap={terrain}
                  height={180}
                  link={zoomLink}
                  marker={xmidM ?? undefined}
                  onPick={pick}
                />
              )}
              <SavedFigures figures={runFigures(folder, saved, "PetroInversion_RockPhysicsSection")} />
            </Card>
          )}
          {(comparison.data || comparison.needsMeasuring) && (
            <Card
              className="viz-section"
              icon={<StrataIcon size={17} />}
              title="Picked and modelled pseudo-sections"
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
              {comparison.data ? (
                <>
                  <ModeHead
                    mode={comparison.data.mode}
                    count={comparison.data.positions_m.length}
                    total={overview?.cells.length ?? 0}
                    unit="windows"
                  />
                  <PseudoSectionComparisonCanvas
                    comparison={comparison.data}
                    velocityLabel="Phase velocity (m/s)"
                    mode={comparisonAxis}
                    marker={xmidM ?? undefined}
                    onPick={pick}
                  />
                </>
              ) : (
                <MeasureCallout>{comparison.error}</MeasureCallout>
              )}
              <SavedFigures figures={runFigures(folder, saved, "PetroInversion_PseudoSectionComparison")} />
            </Card>
          )}
        </>
      )}
    </>
  );
}
