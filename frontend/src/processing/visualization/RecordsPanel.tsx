import { useState } from "react";
import { API } from "../../api";
import { Normalization } from "../../plots/Gather";
import { Failed, Loading, PlotBox, PlotHead } from "../../kit/kit";
import { SpectrumCanvas } from "../../plots/SpectrumCanvas";
import type { Range } from "../../plots/useZoom";
import { LineGather } from "../../plots/LineGather";
import { MeasureCallout } from "./Measure";
import { UnitCard } from "./panel";
import { runFigures, useRunFigures } from "./runFigures";
import { SavedFigures } from "./ui";
import { useJson, useShownUnit } from "../../kit/useJson";
import type {
  SchemaOverview as Overview,
  SchemaRecordCard as RecordCard,
  SchemaRecordGather as RecordGather,
} from "../../schema";
import type { TraceSpectra } from "../../arrays";

// The records: the selected record's card (its signal against its limits, the windows that stack
// it) and its traces along the line, under the line plot and aligned with it.

/** A run's record as the windows used it, along the line. */
function RunGather({
  folder,
  name,
  extent,
  xZoom,
  onXZoom,
}: {
  folder: string;
  name: string;
  extent: Range;
  xZoom: Range | null;
  onXZoom: (x: Range | null) => void;
}) {
  const [norm, setNorm] = useState<"trace" | "global">("trace");
  const [gain, setGain] = useState(1);
  const gather = useJson<RecordGather>(
    `${API}/visualization/${encodeURIComponent(folder)}/records/${encodeURIComponent(name)}/gather?norm=${norm}`,
  );
  const shown = useShownUnit(name, gather.loading);
  return (
    <PlotBox>
      <div style={{ marginTop: 16 }} className={gather.loading ? "viz-stale" : undefined}>
        <PlotHead title={`${shown} · preprocessed, as the windows used it`}>
          <Normalization value={norm} onChange={setNorm} gain={gain} onGain={setGain} />
        </PlotHead>
        {gather.shown ? (
          <LineGather
            key={shown}
            data={gather.shown}
            extent={extent}
            xZoom={xZoom}
            onXZoom={onXZoom}
            gain={gain}
            onGain={setGain}
          />
        ) : gather.error ? (
          <Failed title="The record's traces could not be read">{gather.error}</Failed>
        ) : (
          <Loading what="Reading the record's traces…" height={440} />
        )}
      </div>
    </PlotBox>
  );
}

/** sigpipe's TraceSpectra, as the API answers it: the band drawn over the spectra, none without
 * both its bounds. */
interface Spectra extends TraceSpectra {
  positions_m: number[];
  min_frequency_hz: number | null;
  max_frequency_hz: number | null;
}

/** The spectra a job saved beside a record or a window's stacked correlations, under their
 * gather, on its extent, zoomed apart from it. A record's saved before them: said so, the run's
 * Measure beside it (it saves them); a window's: nothing (its imaging saves them). */
export function SavedSpectrum({
  url,
  title,
  outside,
  extent,
  measured = 0,
}: {
  url: string;
  title: string;
  /** What the hover says outside the band drawn. */
  outside: string;
  extent: Range;
  /** Bumped once the run is measured again, which saves a record's spectra: read again. */
  measured?: number;
}) {
  const spectra = useJson<Spectra>(url, measured);
  const shown = useShownUnit(url, spectra.loading);
  if (spectra.needsMeasuring)
    return (
      <div style={{ marginTop: 16 }}>
        <MeasureCallout>
          <strong>{title}</strong>: {spectra.error}
        </MeasureCallout>
      </div>
    );
  if (!spectra.shown) return null;
  return (
    <PlotBox>
      <div style={{ marginTop: 16 }} className={spectra.loading ? "viz-stale" : undefined}>
        <PlotHead title={title} />
        <SpectrumCanvas
          key={shown}
          spectra={spectra.shown}
          receiverPositionsM={spectra.shown.positions_m}
          bandHz={
            spectra.shown.min_frequency_hz !== null && spectra.shown.max_frequency_hz !== null
              ? [spectra.shown.min_frequency_hz, spectra.shown.max_frequency_hz]
              : null
          }
          outside={outside}
          extent={extent}
        />
      </div>
    </PlotBox>
  );
}

export function RecordsPanel({
  folder,
  selected,
  card,
  loading,
  cardError,
  measured,
  overview,
  onSelect,
  extent,
  xZoom,
  onXZoom,
}: {
  folder: string;
  /** The record selected; its card, or while it loads the last one's (`loading`). */
  selected: string | null;
  card: RecordCard | null;
  loading: boolean;
  cardError: string | null;
  /** Bumped once the run is measured again: its spectra read again. */
  measured: number;
  overview: Overview | null;
  onSelect: (key: string) => void;
  extent: Range;
  xZoom: Range | null;
  onXZoom: (x: Range | null) => void;
}) {
  const place = card ? { record: card.key } : null;
  const figures = useRunFigures(folder, place);
  // Every record's card alike, a passive line's too: its badge, what it says, its settings, its
  // measures.
  return (
    <>
      <div className="viz-section">
        <UnitCard
          stage="records"
          card={card}
          error={cardError}
          selected={selected}
          loading={loading}
          cells={overview?.cells ?? []}
          onSelect={onSelect}
          details={
            card && <SavedFigures figures={runFigures(folder, figures, "", place ?? {})} />
          }
        >
          {card && (
            <>
              <RunGather folder={folder} name={card.key} extent={extent} xZoom={xZoom} onXZoom={onXZoom} />
              <SavedSpectrum
                url={`${API}/visualization/${encodeURIComponent(folder)}/records/${encodeURIComponent(card.key)}/spectra`}
                title={`${card.key} · its spectrum, preprocessed`}
                outside="outside its usable band"
                extent={extent}
                measured={measured}
              />
            </>
          )}
        </UnitCard>
      </div>
    </>
  );
}
