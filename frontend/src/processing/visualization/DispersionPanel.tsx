import { Fragment, useMemo, useState } from "react";
import { API } from "../../api";
import { DispersionImageCanvas } from "../../plots/DispersionImageCanvas";
import { StrataIcon } from "../../kit/icons";
import { Card, Empty, Failed, Loading, PlotBox, PlotHead, Segmented } from "../../kit/kit";
import type { Range } from "../../plots/useZoom";
import { stackTitle } from "./format";
import { num } from "../../kit/numbers";
import { ProfileGather } from "../../plots/ProfileGather";
import { LinePlot } from "../../plots/LinePlot";
import { vizPalette } from "../../plots/palette";
import { UnitCard } from "./panel";
import { SavedSpectrum } from "./RecordsPanel";
import { Normalization } from "../../plots/Gather";
import { runFigures, useRunFigures } from "./runFigures";
import { PickedSection } from "./PickedSection";
import { SavedFigures, StatusBadge } from "./ui";
import { nearestCell } from "./cells";
import { useJson, useShownUnit } from "../../kit/useJson";
import { useTheme } from "../../theme";
import type {
  SchemaDispersionCard as WindowCard,
  SchemaDispersionImage as DispersionImage,
  SchemaModeCount as ModeCount,
  SchemaOverview as Overview,
  SchemaRecordGather as RecordGather,
  SchemaSelection as Selection,
  SchemaWindowPicks as WindowPicks,
  SchemaWindowSources as WindowSources,
} from "../../schema";

// The dispersion stage: the selected window's card (the shots its image stacks, its image and
// picks against their limits, what was done to it), its image with the picks on it, and along the
// profile, the pseudo-section of each mode's picked curves (rayleigh_0, rayleigh_1…), as the picking
// page shows them.

const at = (folder: string) => encodeURIComponent(folder);

/** The stacked correlations a passive or passive-active window's image was made of, each trace
 * at its receiver, each stack on its virtual shot (two where the window's shots are not at the
 * same distances on its two sides), its spectrum under it; nothing in an active window (it stacks
 * images, not correlations). */
function WindowGather({ folder, xmidM }: { folder: string; xmidM: number }) {
  const [norm, setNorm] = useState<"trace" | "global">("trace");
  const [gain, setGain] = useState(1);
  const [xZoom, setXZoom] = useState<Range | null>(null);
  const gathers = useJson<RecordGather[]>(`${API}/visualization/${at(folder)}/dispersion/${xmidM}/gathers?norm=${norm}`);
  const shown = useShownUnit(xmidM, gathers.loading);
  const stacks = gathers.shown;
  const extent = useMemo((): Range => {
    const positionsM = stacks?.flatMap((stack) => stack.positions_m) ?? [];
    const extentPositionsM = positionsM.length > 0 ? positionsM : [0, 1];
    const low = Math.min(...extentPositionsM);
    const high = Math.max(...extentPositionsM);
    const pad = Math.max((high - low) / Math.max(extentPositionsM.length - 1, 1), 0.5);
    return [low - pad, high + pad];
  }, [stacks]);
  if (!stacks) return null;
  return (
    <PlotBox>
      <div className={gathers.loading ? "stale" : undefined}>
        {stacks.map((stack, i) => (
          <Fragment key={`${shown}/${stack.name}`}>
            <PlotHead title={stackTitle(stack.source_position_m)}>
              {i === 0 && <Normalization value={norm} onChange={setNorm} gain={gain} onGain={setGain} />}
            </PlotHead>
            <ProfileGather
              data={stack}
              extent={extent}
              xZoom={xZoom}
              onXZoom={setXZoom}
              height={320}
              gain={gain}
              onGain={setGain}
            />
            <SavedSpectrum
              url={`${API}/visualization/${at(folder)}/dispersion/${xmidM}/spectra?stack=${i}`}
              title={stackTitle(stack.source_position_m, "Their spectrum")}
              outside="Outside the band"
              extent={extent}
            />
          </Fragment>
        ))}
      </div>
    </PlotBox>
  );
}

/** A window's badges beside its dispersion image's title: its image's, then each curve's measured,
 * by its mode's name. */
function ImageBadges({ card }: { card: WindowCard }) {
  const curves = Object.entries(card.curve_badges).filter(([, badge]) => badge.status !== "none");
  if (card.image_status === "none" && !curves.length) return null;
  return (
    <span className="viz-image-badges">
      {card.image_status !== "none" && <StatusBadge status={card.image_status} />}
      {curves.map(([name, badge]) => (
        <span key={name} className="viz-curve-state">
          {name}
          <StatusBadge status={badge.status} why={badge.why} />
        </span>
      ))}
    </span>
  );
}

/** A passive window's fk segment selection, as its job saved it: each segment's f-k ratio (in
 * the order the window met them, record after record), kept, kept and flipped, or left out,
 * around ±its threshold; nothing without one. */
function WindowSelection({ folder, xmidM }: { folder: string; xmidM: number }) {
  const palette = vizPalette(useTheme());
  const selection = useJson<Selection>(`${API}/visualization/${at(folder)}/dispersion/${xmidM}/selection`);
  const shown = useShownUnit(xmidM, selection.loading);
  const data = selection.shown;
  if (!data) return null;
  const points = (take: (ratio: number, kept: boolean) => boolean) =>
    data.ratios.flatMap((ratio, i): [number, number][] => (take(ratio, data.kept[i]) ? [[i + 1, ratio]] : []));
  const flipped = (ratio: number) => data.flip_negatives && ratio > 0;
  // The segments as the plot shows them, each its dots (sigpipe's counts derive from them).
  const [leftOut, kept, keptFlipped] = [
    points((_, keptOne) => !keptOne),
    points((ratio, keptOne) => keptOne && !flipped(ratio)),
    points((ratio, keptOne) => keptOne && flipped(ratio)),
  ];
  const { threshold } = data;
  const segmentCount = data.ratios.length;
  return (
    <PlotBox>
      <div className={selection.loading ? "stale" : undefined}>
        <PlotHead title={`FK selection · ${num(kept.length + keptFlipped.length)} of ${num(segmentCount)} segments kept`} />
        <LinePlot
          key={shown}
          series={[
            { label: "Left out", color: palette.use.inside, points: leftOut, line: false, dots: true },
            { label: "Kept", color: palette.series, points: kept, line: false, dots: true },
            { label: "Kept, flipped", color: palette.chains[1], points: keptFlipped, line: false, dots: true },
          ]}
          areas={[
            {
              color: palette.selected,
              polygon: [
                [0, -threshold],
                [segmentCount + 1, -threshold],
                [segmentCount + 1, threshold],
                [0, threshold],
              ],
            },
          ]}
          refs={[
            { axis: "y", at: threshold, label: "", color: palette.limit, dash: [4, 3] },
            { axis: "y", at: -threshold, label: "", color: palette.limit, dash: [4, 3] },
          ]}
          xLabel="Segment"
          yLabel="F-k ratio"
          xRange={[0, segmentCount + 1]}
          yRange={[-1.05, 1.05]}
          height={260}
          legend={
            <>
              <span>
                <i className="dot" style={{ background: palette.series }} />
                Kept
              </span>
              {keptFlipped.length > 0 && (
                <span>
                  <i className="dot" style={{ background: palette.chains[1] }} />
                  Kept, flipped
                </span>
              )}
              <span>
                <i className="dot" style={{ background: palette.use.inside }} />
                Left out
              </span>
              <span>
                <i className="dashed" style={{ color: palette.limit, borderTopWidth: 1 }} />
                Threshold ±{threshold}
              </span>
            </>
          }
        />
      </div>
    </PlotBox>
  );
}

export function DispersionPanel({
  folder,
  selected,
  xmidM,
  measured,
  overview,
  sources,
  onSelect,
}: {
  folder: string;
  selected: string | null;
  /** The selected window's middle (m), as the run's card sends it with its key. */
  xmidM: number | null;
  /** Bumped once the run is measured again, or as a job holding it ends: its card reads its
   * report again, the window its picks, the profile its modes and pseudo-sections. */
  measured: number;
  overview: Overview | null;
  sources: WindowSources | null;
  onSelect: (key: string) => void;
}) {
  const card = useJson<WindowCard>(
    xmidM !== null ? `${API}/visualization/${at(folder)}/dispersion/${xmidM}/card` : null,
    measured,
  );
  const image = useJson<DispersionImage>(xmidM !== null ? `${API}/dispersion/${at(folder)}/windows/${xmidM}/image` : null);
  const picks = useJson<WindowPicks>(
    xmidM !== null ? `${API}/dispersion/${at(folder)}/windows/${xmidM}/picks` : null,
    measured,
  );
  const shown = card.shown;
  // The image and the picks of a window, shown together: while the next window's load, the last
  // pair stays, never the picks over another window's image.
  const imageLoading = image.loading || picks.loading;
  const imageData = useMemo(
    () => (image.data && picks.data ? { image: image.data, picks: picks.data } : null),
    [image.data, picks.data],
  );
  const shownImage = useShownUnit(imageData, imageLoading);
  // The image's own zoom, back to the whole image with the next window's.
  const imaged = useShownUnit(xmidM, imageLoading);
  const counts = useJson<ModeCount[]>(`${API}/dispersion/${at(folder)}/modes`, measured);
  const modes = counts.data ?? [];
  const windows = overview?.cells.length ?? 0;
  const place = xmidM !== null ? { xmidM } : null;
  const figures = useRunFigures(folder, place);
  const runSaved = useRunFigures(folder);
  const [axis, setAxis] = useState<"frequency" | "wavelength">("frequency");
  const pick = (positionM: number) => {
    const cell = nearestCell(overview?.cells ?? [], positionM);
    if (cell) onSelect(cell.key);
  };

  return (
    <>
      {selected && (
        <div className="viz-section">
          <UnitCard
            stage="dispersion"
            card={shown}
            error={card.error}
            selected={selected}
            loading={card.loading}
            facts={sources && shown && sources.key === shown.key ? sources.facts : []}
            cells={overview?.cells ?? []}
            onSelect={onSelect}
            details={
              shown && (
                <SavedFigures
                  figures={runFigures(
                    folder,
                    figures,
                    ["Selection_", "Stream_", "TraceSpectra_", "DispersionImage_"],
                    place ?? {},
                  )}
                />
              )
            }
          >
            <PlotBox>
              <div className={imageLoading ? "stale" : undefined}>
                <PlotHead
                  title={
                    <>
                      Dispersion image
                      {shown && <ImageBadges card={shown} />}
                    </>
                  }
                />
                {shownImage ? (
                  <DispersionImageCanvas key={imaged} image={shownImage.image} picks={shownImage.picks} />
                ) : image.missing ? (
                  <Empty title="No dispersion image for this window." />
                ) : image.error || picks.error ? (
                  <Failed title="The dispersion image could not be read">{image.error ?? picks.error}</Failed>
                ) : (
                  <Loading what="Reading the window's dispersion image…" height={300} />
                )}
              </div>
            </PlotBox>
            {xmidM !== null && <WindowGather folder={folder} xmidM={xmidM} />}
            {xmidM !== null && <WindowSelection folder={folder} xmidM={xmidM} />}
          </UnitCard>
        </div>
      )}
      <Card
        className="viz-section"
        icon={<StrataIcon size={17} />}
        title="Pseudo-sections"
        plots
        aside={
          <Segmented
            size="sm"
            label="Vertical axis"
            value={axis}
            onChange={setAxis}
            options={[
              { value: "frequency", label: "Frequency" },
              { value: "wavelength", label: "Wavelength" },
            ]}
          />
        }
      >
        {modes.length > 0 ? (
          <div className="stack">
            {modes.map(({ mode, window_count }) => (
              <PickedSection
                key={mode}
                folder={folder}
                mode={mode}
                count={window_count}
                windows={windows}
                axis={axis}
                version={measured}
                marker={xmidM ?? undefined}
                onPick={pick}
              />
            ))}
          </div>
        ) : counts.error ? (
          <Failed title="The picked modes could not be read">{counts.error}</Failed>
        ) : counts.data ? (
          <Empty title="No curve picked." />
        ) : (
          <Loading what="Reading the run's picked modes…" height={300} />
        )}
        <SavedFigures figures={runFigures(folder, runSaved, "DispersionPicking_PseudoSection")} />
      </Card>
    </>
  );
}
