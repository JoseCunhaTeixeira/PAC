import { useMemo, useState, type ReactNode } from "react";
import { API } from "../api";
import { PulseIcon } from "../kit/icons";
import { Card, Empty, Failed, Loading, PlotBox, PlotHead, Segmented, UnitHead, UnitSteps } from "../kit/kit";
import { useJson, useShownUnit } from "../kit/useJson";
import { ProfileGather } from "./ProfileGather";
import { profileSpan } from "./profileDraw";
import { profileExtent, recordTitle, type ProfileGeometry } from "./profile";
import { ProfilePlot } from "./ProfilePlot";
import { SpectrumCanvas } from "./SpectrumCanvas";
import { useProfileRecords } from "./useProfileRecords";
import { rescaled, type Range } from "./useZoom";
import type {
  SchemaRecordGather as RecordGather,
  SchemaTraceSpectra as TraceSpectra,
} from "../schema";

// A record's traces along the profile, and its spectrum (Gather), in the normalization chosen; the
// profile from above in its own card (ProfileCard) and a record in its own (RecordCard), stepped
// through: both apps', Processing's Visualization's profile no run has processed yet (RecordsOnly),
// Modeling's modeled profile (the Drawing page's, Visualization's).

// What the records are called, and what their traces are said to be: a profile's records "as
// recorded" (a run shows its own preprocessed); a modeled profile's shots (Modeling's) nothing, shown only
// as modeled.
const RECORD_WORDS = {
  record: { none: "The profile's folder has no records.", traces: "as recorded" },
  shot: { none: "The profile has no shots.", traces: null },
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

/** A profile's record along the profile (a profile no run has processed yet, its traces as recorded;
 * a modeled profile's shot, `kind` "shot"), and under it its spectrum, each trace's, at its receiver
 * (`spectrum`): along the record's own extent, each zoomed on its own, as a run's record, or along
 * the profile drawn above them (`extent`, the profile's), zoomed along it together; each titled by its
 * record's name, as a run's record's plots (its card's head saying where its shot stands); `timeS` a
 * time marked across its traces (s in the record: the frame of a shot's waves shown beside them;
 * null: none). */
export function Gather({
  profile,
  file,
  kind = "record",
  spectrum = true,
  timeS = null,
  extent: profileExtent,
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
  // The zoom along the profile, back to the whole record with another shot.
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
    (): Range => profileSpan([...(data?.positions_m ?? []), ...(data?.source_position_m != null ? [data.source_position_m] : [])]),
    [data],
  );
  const extent = profileExtent ?? recordExtent;
  if (gather.error) return <Failed title="The traces could not be read">{gather.error}</Failed>;
  if (!data) return <Loading what="Reading the record's traces…" height={440} />;
  const traces = RECORD_WORDS[kind].traces;
  return (
    <>
      <PlotBox>
        <div className={gather.loading ? "stale" : undefined}>
          <PlotHead title={`${traced}${traces ? ` · ${traces}` : ""}`}>
            <Normalization value={norm} onChange={setNorm} gain={gain} onGain={setGain} />
          </PlotHead>
          <ProfileGather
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
          <div className={spectra.loading ? "stale" : undefined}>
            <PlotHead title={`${spectral} · its spectrum${traces ? `, ${traces}` : ""}`} />
            <SpectrumCanvas
              key={spectral}
              spectra={spectra.shown}
              receiverPositionsM={data.positions_m}
              extent={extent}
              xZoom={profileExtent ? xZoom : undefined}
              onXZoom={profileExtent ? setXZoom : undefined}
            />
          </div>
        </PlotBox>
      )}
    </>
  );
}

/** The profile from above in its own card, as Processing's Visualization's (`tabs` over it where
 * given: the views'): every shot and receiver, the record `shown` selected (null: none; with the
 * others of `selection` where several are at once), a click on a shot calling `onShot` with its
 * record. */
export function ProfileCard({
  profile,
  shown,
  selection = null,
  onShot,
  tabs,
}: {
  profile: ProfileGeometry | null;
  shown: string | null;
  selection?: readonly string[] | null;
  onShot: (record: string) => void;
  tabs?: ReactNode;
}) {
  return (
    <Card className="viz-stage">
      {tabs}
      {profile && (
        <ProfilePlot
          profile={profile}
          cells={null}
          mode="records"
          selected={shown}
          selection={selection}
          sources={null}
          stacking={null}
          onSelect={onShot}
        />
      )}
    </Card>
  );
}

/** The record `shown` of `files` in its own card, as a run's record in Processing's Visualization:
 * its title (recordTitle: where its shot stands on `geometry`) and the arrows to the records before
 * and after (← and → too) at its head, its traces and spectrum along the profile (Gather) under it. */
export function RecordCard({
  profile,
  kind,
  files,
  shown,
  onFile,
  geometry,
}: {
  profile: string;
  kind: keyof typeof RECORD_WORDS;
  files: string[];
  shown: string;
  onFile: (file: string) => void;
  /** The profile from above: its shots' places, its extent (null: not read yet). */
  geometry: ProfileGeometry | null;
}) {
  const extent = useMemo(() => (geometry ? profileExtent(geometry) : undefined), [geometry]);
  return (
    <Card>
      <UnitHead
        icon={<PulseIcon size={17} />}
        title={recordTitle(shown, geometry?.source_positions_m[shown])}
        arrows={<UnitSteps keys={files} shown={shown} onSelect={onFile} />}
      />
      <Gather profile={profile} file={shown} kind={kind} extent={extent} />
    </Card>
  );
}

/** A profile's records: the profile from above in its own card (ProfileCard), the record shown in its
 * own under it (RecordCard): Processing's Visualization's profile no run has processed yet, the
 * Drawing page's modeled profile (`kind` "shot": its records called its shots). */
export function RecordsOnly({
  profile,
  file,
  onFile,
  kind = "record",
}: {
  profile: string;
  kind?: keyof typeof RECORD_WORDS;
  /** The record shown, the profile's first when none or another's. */
  file: string | null;
  onFile: (file: string) => void;
}) {
  const { read, files, geometry } = useProfileRecords(profile);
  if (read.error) return <Failed title="The records could not be listed">{read.error}</Failed>;
  if (!read.data) return <Loading what="Listing the profile's records…" height={200} />;
  if (files.length === 0) return <Empty title={RECORD_WORDS[kind].none} />;
  const shown = file !== null && files.includes(file) ? file : files[0];
  return (
    <>
      <ProfileCard profile={geometry} shown={shown} onShot={onFile} />
      <RecordCard profile={profile} kind={kind} files={files} shown={shown} onFile={onFile} geometry={geometry} />
    </>
  );
}
