import { useMemo, useState } from "react";
import { API } from "../../api";
import { PulseIcon } from "../icons";
import { Card, Empty, Failed, Loading, PlotBox, Segmented, SelectField, Stat } from "../kit";
import { SpectrumCanvas } from "../SpectrumCanvas";
import type { Range } from "../useZoom";
import { useArrowKeys } from "./cells";
import { LineGather } from "./LineGather";
import { MeasureCallout } from "./Measure";
import { StepArrows, UnitCard } from "./panel";
import { runFigures, useRunFigures } from "./runFigures";
import { PlotHead, SavedFigures } from "./ui";
import { useJson, useShownUnit } from "./useJson";
import type {
  SchemaOverview as Overview,
  SchemaProfile as Profile,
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

/** A profile's record as recorded, along the line (a profile no run has processed yet), and
 * under it its spectrum, each trace's, at its receiver (`spectrum`), each zoomed on its own: as a
 * run's record; `timeS` a time marked across its traces (s in the record: the frame of a shot's
 * waves shown beside them; null: none). */
export function Gather({
  profile,
  file,
  spectrum = true,
  timeS = null,
}: {
  profile: string;
  file: string;
  spectrum?: boolean;
  timeS?: number | null;
}) {
  const [norm, setNorm] = useState<"trace" | "global">("trace");
  const [gain, setGain] = useState(1);
  // The zoom along the line, back to the whole record with another shot.
  const [zoomed, setZoomed] = useState<{ file: string; x: Range | null }>({ file, x: null });
  const xZoom = zoomed.file === file ? zoomed.x : null;
  const setXZoom = (x: Range | null) => setZoomed({ file, x });
  const gather = useJson<RecordGather>(
    `${API}/profiles/${encodeURIComponent(profile)}/records/${encodeURIComponent(file)}/gather?norm=${norm}`,
  );
  const spectra = useJson<TraceSpectra>(
    spectrum ? `${API}/profiles/${encodeURIComponent(profile)}/records/${encodeURIComponent(file)}/spectra` : null,
  );
  // While the next record loads, the last one's traces and spectrum, with its own shot.
  const traced = useShownUnit(file, gather.loading);
  const spectral = useShownUnit(file, spectra.loading);
  const data = gather.shown;
  const extent = useMemo((): Range => {
    const extentPositionsM = [...(data?.positions_m ?? []), ...(data?.source_position_m !== null && data?.source_position_m !== undefined ? [data.source_position_m] : [])];
    if (extentPositionsM.length === 0) return [0, 1];
    const minPositionM = Math.min(...extentPositionsM);
    const maxPositionM = Math.max(...extentPositionsM);
    const pad = (maxPositionM - minPositionM) * 0.015 || 1;
    return [minPositionM - pad, maxPositionM + pad];
  }, [data]);
  if (gather.error) return <Failed title="The record's traces could not be read">{gather.error}</Failed>;
  if (!data) return <Loading what="Reading the record's traces…" height={440} />;
  return (
    <>
      <PlotBox>
        <div className={gather.loading ? "viz-stale" : undefined}>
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
            timeS={timeS}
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

/** A profile's records, one shown as recorded with its spectrum (Gather), chosen or stepped to (←
 * and →, as Visualization steps its units): Visualization's profile no run has processed yet,
 * the Computing page's made line. */
export function RecordsOnly({
  profile,
  file,
  onFile,
}: {
  profile: string;
  /** The record shown, the profile's first when none or another's. */
  file: string | null;
  onFile: (file: string) => void;
}) {
  const read = useJson<Profile>(`${API}/profiles/${encodeURIComponent(profile)}`);
  const files = read.data?.records.map((record) => record.name) ?? [];
  const index = file ? Math.max(0, files.indexOf(file)) : 0;
  const step = (offset: number) => {
    const next = files[index + offset];
    return next ? { key: next, name: next } : null;
  };
  useArrowKeys((direction) => {
    const next = step(direction);
    if (next) onFile(next.key);
  });
  if (read.error) return <Failed title="The profile's records could not be listed">{read.error}</Failed>;
  if (!read.data) return <Loading what="Listing the profile's records…" height={200} />;
  if (files.length === 0) return <Empty title="The profile's folder holds no record." />;
  const shown = files[index];
  return (
    <Card>
      {/* As the computing pages count them, the record shown chosen beside, or stepped to. */}
      <div className="viz-records-head">
        <Stat label="Records" value={files.length} />
        <SelectField label="Record" title="The record shown, by its file" value={shown} onChange={onFile} icon={<PulseIcon size={15} />}>
          {files.map((one) => (
            <option key={one} value={one}>
              {one}
            </option>
          ))}
        </SelectField>
        <StepArrows before={step(-1)} after={step(1)} onSelect={onFile} />
      </div>
      <Gather profile={profile} file={shown} />
    </Card>
  );
}
