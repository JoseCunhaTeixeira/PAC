import { useState } from "react";
import { API } from "../../api";
import { COLOR_MAPS } from "../../plots/colormaps";
import { LayersIcon, OutcropIcon, StrataIcon } from "../../kit/icons";
import { Card, Empty, Failed, Loading, Segmented } from "../../kit/kit";
import { ModeHead } from "../../plots/PseudoSectionCanvas";
import { COORDINATION_NUMBER_TIP, PetroSectionCanvas } from "../../plots/PetroSectionCanvas";
import { PseudoSectionComparisonCanvas } from "../../plots/PseudoSectionComparisonCanvas";
import { useZoomLink } from "../../plots/useZoom";
import { VelocitySectionCanvas } from "../../plots/VelocitySectionCanvas";
import { MeasureCallout } from "./Measure";
import { UnitCard } from "./panel";
import { type CurveAxis } from "./fit";
import { CurveFitPlot, SoilColumnView } from "./plots";
import { runFigures, useRunFigures } from "./runFigures";
import { SavedFigures, SmoothingSwitch } from "./ui";
import { nearestCell } from "./cells";
import { useJson } from "../../kit/useJson";
import type {
  SchemaComparisonGrids as ComparisonGrids,
  SchemaOverview as Overview,
  SchemaPetroCard as PetroCard,
  SchemaPetroGridPlot as PetroGridPlot,
  SchemaRockPhysicsGrid as RockPhysicsGrid,
} from "../../schema";
import { AXES } from "../../plots/plotDraw";

// The petrophysical stage: the selected window's card (its soil column, its fit, whether the
// Silex model covers its curve, its measures), and along the profile, the soils and N values, the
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

export function PetroPanel({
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
  /** Bumped once the run is measured again: its card reads its report again, the profile its
   * sections and comparison. */
  measured: number;
  /** The windows holding a soil column, measured or not (the run card's count). */
  done: number;
  overview: Overview | null;
  onSelect: (key: string) => void;
}) {
  const zoomLink = useZoomLink(folder);
  // The picked and modeled pseudo-sections' vertical axis.
  const [comparisonAxis, setComparisonAxis] = useState<"frequency" | "wavelength">("frequency");
  // The window's curve's axis.
  const [curveAxis, setCurveAxis] = useState<CurveAxis>("frequency");
  // Each section card's own: its sections smoothed along the profile unless switched off, as the
  // Vs section.
  const [soilSmoothing, setSoilSmoothing] = useState(true);
  const [rockSmoothing, setRockSmoothing] = useState(true);
  const card = useJson<PetroCard>(
    xmidM !== null ? `${API}/visualization/${at(folder)}/petro/${xmidM}/card` : null,
    measured,
  );
  const inverted = done > 0;
  // The profile's views take two columns at least.
  const profileViews = done >= 2;
  const saved = useRunFigures(folder);
  const windowSaved = useRunFigures(folder, xmidM !== null ? { xmidM } : null);
  // The profile's sections and comparison as it was saved, read again once the run is measured.
  const section = useJson<PetroGridPlot>(
    profileViews ? `${API}/petro_inversion/${at(folder)}/soil_section?lateral_smoothing=${soilSmoothing}` : null,
    measured,
  );
  const shearModulusLoad = useJson<RockPhysicsGrid>(
    profileViews ? `${API}/petro_inversion/${at(folder)}/shear_modulus_section?lateral_smoothing=${rockSmoothing}` : null,
    measured,
  );
  const shearVelocityLoad = useJson<RockPhysicsGrid>(
    profileViews ? `${API}/petro_inversion/${at(folder)}/shear_velocity_section?lateral_smoothing=${rockSmoothing}` : null,
    measured,
  );
  const comparison = useJson<ComparisonGrids>(
    profileViews ? `${API}/petro_inversion/${at(folder)}/pseudo_section_comparison` : null,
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
        <Card className="viz-section">
          <Empty title="No soil column yet. Invert in Petrophysical inversion." />
        </Card>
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
                    {petroCard.curves.length > 0 ? (
                      <CurveFitPlot
                        curves={petroCard.curves}
                        axis={curveAxis}
                        modeled="modeled (soil column)"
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
                      <Empty title="No picked curve." />
                    )}
                  </div>
                )}
              </UnitCard>
            </div>
          )}
          <Card
            className="viz-section"
            icon={<OutcropIcon size={17} />}
            title="Soil type and coordination number (N) sections"
            plots
            hint={`N\n${COORDINATION_NUMBER_TIP}`}
            aside={<SmoothingSwitch on={soilSmoothing} onChange={setSoilSmoothing} />}
          >
            {soils ? (
              <PetroSectionCanvas
                section={soils.grid}
                soilColors={soils.soil_colors}
                coordinationNumberColors={soils.coordination_number_colors}
                marker={xmidM ?? undefined}
                onPick={pick}
              />
            ) : !profileViews ? (
              <Empty title="Needs 2 windows with a soil column." />
            ) : section.needsMeasuring ? (
              <MeasureCallout>{section.error}</MeasureCallout>
            ) : section.missing ? (
              <Empty title={section.error} />
            ) : section.error ? (
              <Failed title="The soil section could not be read">{section.error}</Failed>
            ) : (
              <Loading what="Reading the soil section…" height={380} />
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
              {failed(shearModulusLoad) && <Failed title="The shear modulus section could not be read">{shearModulusLoad.error}</Failed>}
              {failed(shearVelocityLoad) && <Failed title="The Vs section could not be read">{shearVelocityLoad.error}</Failed>}
              {shearModulusSection && (
                <VelocitySectionCanvas
                  positionsM={shearModulusSection.positions_m}
                  elevationsM={shearModulusSection.elevations_m}
                  values={shearModulusSection.values}
                  colorLabel="Shear modulus (GPa)"
                  colormap={COLOR_MAPS.shear_modulus}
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
                  colorLabel={AXES.shearVelocity}
                  colormap={COLOR_MAPS.shear_velocity}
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
