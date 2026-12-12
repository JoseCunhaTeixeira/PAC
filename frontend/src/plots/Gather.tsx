import { useMemo, useState } from "react";
import { API } from "../api";
import { PulseIcon } from "../kit/icons";
import { Card, Empty, Failed, Loading, PlotBox, PlotHead, Segmented, SelectField, Stat, StepArrows } from "../kit/kit";
import { useArrowKeys } from "../kit/useArrowKeys";
import { useJson, useShownUnit } from "../kit/useJson";
import { num } from "../kit/numbers";
import { LineGather } from "./LineGather";
import { lineSpan } from "./lineDraw";
import { profileExtent } from "./line";
import { RecordsLine } from "./RecordsLine";
import { SpectrumCanvas } from "./SpectrumCanvas";
import { rescaled, type Range } from "./useZoom";
import type {
  SchemaProfile as Profile,
  SchemaRecordGather as RecordGather,
  SchemaTraceSpectra as TraceSpectra,
} from "../schema";

// A record's traces along the line, and its spectrum (Gather), in the normalization chosen; a
// profile's records stepped through (RecordsOnly), under the line from above where asked: both
// apps', Processing's Visualization's profile no run has processed yet, Modeling's made line (the
// Computing page's; Visualization's Shots tab's, under its line).

// What the records are called, and what their traces are said to be: a profile's records "as
// recorded" (a run shows its own preprocessed); a made line's shots (Modeling's) nothing, shown only
// as made.
const RECORD_WORDS = {
  record: {
    many: "Records",
    one: "Record",
    title: "The record shown, by its file",
    none: "The profile's folder holds no record.",
    traces: "as recorded",
  },
  shot: {
    many: "Shots",
    one: "Shot",
    title: "The shot shown, by its record",
    none: "The line holds no shot.",
    traces: null,
  },
};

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
    <div className="normalization">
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
      {rescaled(gain) && (
        <button type="button" className="box-reset" onClick={() => onGain(1)}>
          Reset scale
        </button>
      )}
    </div>
  );
}

/** A profile's record along the line (a profile no run has processed yet, its traces as recorded;
 * a made line's shot, `kind` "shot"), and under it its spectrum, each trace's, at its receiver
 * (`spectrum`): along the record's own extent, each zoomed on its own, as a run's record, or along
 * the line drawn above them (`extent`, the line's), zoomed along it together; its title saying where
 * its shot stands; `timeS` a time marked across its traces (s in the record: the frame of a shot's
 * waves shown beside them; null: none). */
export function Gather({
  profile,
  file,
  kind = "record",
  spectrum = true,
  timeS = null,
  extent: lineExtent,
}: {
  profile: string;
  file: string;
  kind?: keyof typeof RECORD_WORDS;
  spectrum?: boolean;
  timeS?: number | null;
  extent?: Range;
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
  const recordExtent = useMemo(
    (): Range => lineSpan([...(data?.positions_m ?? []), ...(data?.source_position_m != null ? [data.source_position_m] : [])]),
    [data],
  );
  const extent = lineExtent ?? recordExtent;
  if (gather.error) return <Failed title="The record's traces could not be read">{gather.error}</Failed>;
  if (!data) return <Loading what="Reading the record's traces…" height={440} />;
  const shotAt = data.source_position_m !== null ? ` · shot at ${num(data.source_position_m, 4)} m` : "";
  const traces = RECORD_WORDS[kind].traces;
  return (
    <>
      <PlotBox>
        <div className={gather.loading ? "stale" : undefined}>
          <PlotHead title={`${traced}${shotAt}${traces ? ` · ${traces}` : ""}`}>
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
          <div style={{ marginTop: 16 }} className={spectra.loading ? "stale" : undefined}>
            <PlotHead title={`${spectral} · its spectrum${traces ? `, ${traces}` : ""}`} />
            <SpectrumCanvas
              key={spectral}
              spectra={spectra.shown}
              receiverPositionsM={data.positions_m}
              extent={extent}
              xZoom={lineExtent ? xZoom : undefined}
              onXZoom={lineExtent ? setXZoom : undefined}
            />
          </div>
        </PlotBox>
      )}
    </>
  );
}

/** A profile's records, one shown with its spectrum (Gather), chosen or stepped to (←
 * and →, as Visualization steps its units), under the line from above (`line`: RecordsLine, a
 * click on a shot showing its record), the traces and spectrum along it: Visualization's profile no
 * run has processed yet, Modeling's made line (`kind` "shot": its records called its shots). */
export function RecordsOnly({
  profile,
  file,
  onFile,
  kind = "record",
  line = false,
}: {
  profile: string;
  kind?: keyof typeof RECORD_WORDS;
  /** The line drawn above the records (RecordsLine), their traces and spectrum along it. */
  line?: boolean;
  /** The record shown, the profile's first when none or another's. */
  file: string | null;
  onFile: (file: string) => void;
}) {
  const read = useJson<Profile>(`${API}/profiles/${encodeURIComponent(profile)}`);
  const files = read.data?.records.map((record) => record.name) ?? [];
  const extent = useMemo(() => (line && read.data ? profileExtent(read.data) : undefined), [line, read.data]);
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
  const words = RECORD_WORDS[kind];
  if (files.length === 0) return <Empty title={words.none} />;
  const shown = files[index];
  return (
    <Card>
      {/* As the computing pages count them, the record shown chosen beside, or stepped to. */}
      <div className="records-head">
        <Stat label={words.many} value={files.length} />
        <SelectField label={words.one} title={words.title} value={shown} onChange={onFile} icon={<PulseIcon size={15} />}>
          {files.map((one) => (
            <option key={one} value={one}>
              {one}
            </option>
          ))}
        </SelectField>
        <StepArrows before={step(-1)} after={step(1)} onSelect={onFile} />
      </div>
      {extent && <RecordsLine profile={read.data} shown={shown} onFile={onFile} extent={extent} />}
      <Gather profile={profile} file={shown} kind={kind} extent={extent} />
    </Card>
  );
}
