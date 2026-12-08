import { useMemo, useState } from "react";
import { API, type Acquisition } from "../../api";
import { PlotBox, Segmented } from "../kit";
import { SpectrumCanvas, type TraceSpectra } from "../SpectrumCanvas";
import type { Range } from "../useZoom";
import { LineGather, type GatherData } from "./LineGather";
import { MeasureCallout } from "./Measure";
import { UnitCard } from "./panel";
import type { Overview, RecordCard } from "./types";
import { runFigures, useRunFigures } from "./runFigures";
import { Empty, PlotHead, SavedFigures, Skeleton } from "./ui";
import { useJson, useShownUnit } from "./useJson";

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
  const gather = useJson<GatherData>(
    `${API}/quality/records/gather/${encodeURIComponent(folder)}/${encodeURIComponent(name)}?norm=${norm}`,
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
          <Empty>{gather.error}</Empty>
        ) : (
          <Skeleton height={440} />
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

/** A gather's normalization, which resets its traces' scale, and under it, while Ctrl and the
 * wheel changed that scale, the way back to it. */
export function Normalization({
  value,
  onChange,
  gain,
  onGain,
}: {
  value: "trace" | "global";
  onChange: (value: "trace" | "global") => void;
  gain: number;
  onGain: (gain: number) => void;
}) {
  return (
    <div className="viz-norm">
      <Segmented
        size="sm"
        label="Normalization"
        value={value}
        onChange={(next) => {
          onChange(next);
          onGain(1);
        }}
        options={[
          { value: "trace", label: "By trace" },
          { value: "global", label: "Global" },
        ]}
      />
      {gain !== 1 && (
        <button type="button" className="box-reset" onClick={() => onGain(1)}>
          Reset scale
        </button>
      )}
    </div>
  );
}

interface RawGather {
  time_step_s: number;
  sample_count: number;
  traces: number[][];
}

/** A profile's record as recorded, along the line (a profile no run has processed yet), and
 * under it its spectrum, each trace's, at its receiver, each zoomed on its own: as a run's
 * record. */
export function Gather({ profile, file }: { profile: string; file: string }) {
  const acquisition = useJson<Acquisition>(`${API}/acquisitions/${encodeURIComponent(profile)}`);
  const [norm, setNorm] = useState<"trace" | "global">("trace");
  const [gain, setGain] = useState(1);
  // The zoom along the line, back to the whole record with another shot.
  const [zoomed, setZoomed] = useState<{ file: string; x: Range | null }>({ file, x: null });
  const xZoom = zoomed.file === file ? zoomed.x : null;
  const setXZoom = (x: Range | null) => setZoomed({ file, x });
  const raw = useJson<RawGather>(
    `${API}/gather/${encodeURIComponent(profile)}/${encodeURIComponent(file)}?norm=${norm}`,
  );
  const spectra = useJson<TraceSpectra>(`${API}/spectrum/${encodeURIComponent(profile)}/${encodeURIComponent(file)}`);
  // While the next record loads, the last one's traces and spectrum, with its own shot.
  const traced = useShownUnit(file, raw.loading);
  const spectral = useShownUnit(file, spectra.loading);
  const data = useMemo((): GatherData | null => {
    if (!raw.shown || !acquisition.data) return null;
    const index = acquisition.data.files.indexOf(traced);
    const sourcePositionM = acquisition.data.kind === "active" ? acquisition.data.source_positions_m[index]?.[0] ?? null : null;
    // At most about 1200 samples a trace: the plot shows no more.
    const stride = Math.max(1, Math.ceil(raw.shown.sample_count / 1200));
    return {
      positions_m: acquisition.data.receiver_positions_m.map((position) => position[0]),
      source_position_m: sourcePositionM,
      time_step_s: raw.shown.time_step_s * stride,
      traces: raw.shown.traces.map((trace) => trace.filter((_, i) => i % stride === 0)),
      excluded: [],
    };
  }, [raw.shown, acquisition.data, traced]);
  const extent = useMemo((): Range => {
    const extentPositionsM = [...(data?.positions_m ?? []), ...(data?.source_position_m !== null && data?.source_position_m !== undefined ? [data.source_position_m] : [])];
    if (extentPositionsM.length === 0) return [0, 1];
    const minPositionM = Math.min(...extentPositionsM);
    const maxPositionM = Math.max(...extentPositionsM);
    const pad = (maxPositionM - minPositionM) * 0.015 || 1;
    return [minPositionM - pad, maxPositionM + pad];
  }, [data]);
  if (acquisition.error || raw.error) return <Empty>{acquisition.error ?? raw.error}</Empty>;
  if (!data) return <Skeleton height={440} />;
  return (
    <>
      <PlotBox>
        <div className={raw.loading ? "viz-stale" : undefined}>
          <PlotHead title={`${traced} · as recorded`}>
            <Normalization value={norm} onChange={setNorm} gain={gain} onGain={setGain} />
          </PlotHead>
          <LineGather
            key={traced}
            data={data}
            extent={extent}
            xZoom={xZoom}
            onXZoom={setXZoom}
            gain={gain}
            onGain={setGain}
          />
        </div>
      </PlotBox>
      {spectra.shown && (
        <PlotBox>
          <div style={{ marginTop: 16 }} className={spectra.loading ? "viz-stale" : undefined}>
            <PlotHead title={`${spectral} · its spectrum, as recorded`} />
            <SpectrumCanvas
              key={spectral}
              spectra={spectra.shown}
              receiverPositionsM={data.positions_m}
              extent={extent}
            />
          </div>
        </PlotBox>
      )}
    </>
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
                url={`${API}/quality/records/spectrum/${encodeURIComponent(folder)}/${encodeURIComponent(card.key)}`}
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
