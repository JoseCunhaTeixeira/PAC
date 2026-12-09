import { useEffect, useEffectEvent, useMemo, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { API, profileLabel } from "../api";
import { type DispersionState, type FilteringState, type MutingState, type StackingState } from "../processing";
import { bound, sameTime } from "./numbers";
import { GeometryPlot } from "./GeometryPlot";
import { ArrowRightIcon, CpuIcon, FilterIcon, FolderIcon, InfoIcon, RulerIcon, ScissorsIcon, SpectrumIcon, StackIcon } from "./icons";
import { BoxTools, Callout, Card, Empty, Fields, NumberField, NumberInput, Page, PlotBox, Segmented, SelectField, Stat, Stats } from "./kit";
import { useAddress } from "./address";
import { runningJob } from "./jobs";
import { boundsOf, tipOf, written } from "./numbers";
import { dataEnd, distinct, receiverSpacingM, sampleOf, shortestRecord } from "./records";
import { FilterSpectrum } from "./FilterSpectrum";
import { MuteGather } from "./MuteGather";
import type { ArtKind } from "./PageArt";
import { useJson } from "./viz/useJson";
import type {
  SchemaJob as Job,
  SchemaListedProfile as ListedProfile,
  SchemaMachine as Machine,
  SchemaProfile as Profile,
  SchemaWindowing as Windowing,
} from "../schema";

// What the three computing pages share: the page and its profile, the acquisition's summary,
// the MASW windows with their geometry, the stages' rows, and the links once a run is done.

export type FormProps = {
  acquisition: Profile;
  profile: string;
  /** Whether the form's job runs: the page freezes its profile meanwhile. */
  onRunning?: (running: boolean) => void;
};

export function ComputingPage({
  mode,
  title,
  subtitle,
  icon,
  art,
  needsSources,
  Form,
}: {
  /** The processing mode its runs use: a job of it still running reopens its profile. */
  mode: "active" | "passive" | "passive-active";
  title: string;
  subtitle: string;
  icon: ReactNode;
  art: ArtKind;
  /** Active modes: the profile must give its shots' positions. */
  needsSources: boolean;
  Form: (props: FormProps) => ReactNode;
}) {
  // The profile: the address's (?profile=), kept for the tab, each mode its own.
  const [params, update] = useAddress(`pac.computing.${mode}`);
  const selected = params.get("profile") ?? "";
  const select = (profile: string) => update({ profile: profile || null });
  const [running, setRunning] = useState(false); // the profile frozen while its job runs
  const profileList = useJson<ListedProfile[]>(`${API}/profiles`);
  const profiles = profileList.data ?? [];
  // The profile's records, its own: none while they load, the last profile's never shown under
  // its name.
  const read = useJson<Profile>(selected ? `${API}/profiles/${encodeURIComponent(selected)}` : null);
  const acquisition = read.data;
  const error = profileList.error ?? read.error;

  // Back on the page while its job runs: its profile, so that its run bar shows the job.
  const chooseRunning = useEffectEvent((profile: string) => update({ profile }));
  useEffect(() => {
    let cancelled = false;
    runningJob("processing", mode).then((job) => {
      if (!cancelled && job) chooseRunning(job.target);
    });
    return () => {
      cancelled = true;
    };
  }, [mode]);

  const missingSources = needsSources && acquisition !== null && acquisition.records.every((record) => record.source === null);

  return (
    <Page
      icon={icon}
      title={title}
      subtitle={subtitle}
      art={art}
      actions={
        <SelectField
          title="The profile whose records are computed"
          label="Profile"
          value={selected}
          onChange={select}
          icon={<FolderIcon size={15} />}
          disabled={running}
        >
          <option value="">Choose a profile…</option>
          {profiles.map((profile) => (
            <option key={profile.name} value={profile.name}>
              {profileLabel(profile.name, profile.record_kind)}
            </option>
          ))}
        </SelectField>
      }
    >
      {profileList.data && profiles.length === 0 && (
        <Callout tone="warn" title="No profile found">
          Put each field profile's records in its own folder of data/records, or make a synthetic
          line in the <Link to="/modeling">Modeling app</Link>.
        </Callout>
      )}
      {error && <Callout tone="error" title="The profile could not be read">{error}</Callout>}
      {!selected && profiles.length > 0 && (
        <Empty icon={<FolderIcon size={22} />} title="Choose a profile" />
      )}
      {read.loading && <p className="muted">Reading the profile…</p>}
      {missingSources && (
        <Callout tone="error" title="No shot positions">
          This mode needs source_positions.yaml in the profile's folder.
        </Callout>
      )}
      {acquisition && acquisition.records.length === 0 && (
        <Callout tone="warn" title="Empty profile">
          The folder holds no record.
        </Callout>
      )}
      {acquisition && acquisition.records.length > 0 && !missingSources && (
        <div className="stack">
          <AcquisitionCard acquisition={acquisition} showSources={needsSources} />
          <Form key={selected} acquisition={acquisition} profile={selected} onRunning={setRunning} />
        </div>
      )}
    </Page>
  );
}

function AcquisitionCard({ acquisition, showSources }: { acquisition: Profile; showSources: boolean }) {
  const receiverPositionsM = acquisition.receivers.map((receiver) => receiver.x_m);
  const spacingM = receiverSpacingM(receiverPositionsM) ?? 0;
  const lengthM = receiverPositionsM.length ? Math.max(...receiverPositionsM) - Math.min(...receiverPositionsM) : 0;
  // Every length the records have; the shortest sets the settings' limits (see records.ts).
  const durationsS = distinct(acquisition.records.map((record) => record.duration_s));
  const samplingFrequenciesHz = acquisition.records.map((record) => record.sampling_frequency_hz).filter((frequencyHz) => Number.isFinite(frequencyHz));
  const samplingFrequencyHz = samplingFrequenciesHz.length ? samplingFrequenciesHz[0] : 0;
  return (
    <Card title="Acquisition" icon={<FolderIcon size={17} />}>
      <Stats>
        <Stat label="Records" value={acquisition.records.length} />
        <Stat label="Receivers" value={receiverPositionsM.length} sub={`every ${+spacingM.toFixed(3)} m`} />
        <Stat label="Line length" value={`${+lengthM.toFixed(2)} m`} />
        <Stat
          label="Duration"
          value={`${durationsS.length ? durationsS.join(", ") : 0} s`}
          sub={durationsS.length > 1 ? "the shortest sets the limits" : undefined}
        />
        <Stat label="Sampling" value={`${+samplingFrequencyHz.toFixed(1)} Hz`} sub={`Nyquist ${+(samplingFrequencyHz / 2).toFixed(1)} Hz`} />
      </Stats>
      <details className="fold" style={{ marginTop: 14 }}>
        <summary>Every record</summary>
        <div className="table-wrap" style={{ marginTop: 10, maxHeight: 320, overflowY: "auto" }}>
          <table>
            <thead>
              <tr>
                <th>File</th>
                <th className="num">Duration (s)</th>
                <th className="num">Sampling (Hz)</th>
                {showSources && <th className="num">Shot x, z (m)</th>}
              </tr>
            </thead>
            <tbody>
              {acquisition.records.map((record) => (
                <tr key={record.name}>
                  <td className="mono">{record.name}</td>
                  <td className="num">{record.duration_s.toFixed(2)}</td>
                  <td className="num">{record.sampling_frequency_hz.toFixed(1)}</td>
                  {showSources && (
                    <td className="num">{record.source ? `${record.source.x_m}, ${record.source.z_m}` : "—"}</td>
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </Card>
  );
}

/** A stage's row: its name and use, its kind of step on the right, its values under. */
export function Row({
  icon,
  title,
  hint,
  control,
  children,
}: {
  icon?: ReactNode;
  title: string;
  hint?: string;
  control?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <div className="row">
      <div className="row-head">
        <div className="row-title" data-tip={hint}>
          {icon && <span>{icon}</span>}
          <strong>{title}</strong>
        </div>
        {control}
      </div>
      {children && <div className="row-body">{children}</div>}
    </div>
  );
}

/** The MASW windows: their length, step and the shots' distances, and the geometry they make. */
export function WindowsCard({
  acquisition,
  windowing,
  setWindowing,
  onCount,
  showSources,
  unit,
}: {
  acquisition: Profile;
  windowing: Windowing;
  setWindowing: (windowing: Windowing) => void;
  onCount: (windowCount: number) => void;
  showSources: boolean;
  unit?: string;
}) {
  const receiverCount = acquisition.receivers.length;
  const spacingM = useMemo(() => receiverSpacingM(acquisition.receivers.map((receiver) => receiver.x_m)) ?? 0, [acquisition]);
  return (
    <Card step={1} title="MASW windows">
      <PlotBox>
        <Fields>
          <NumberField
            title="The receivers each window holds: longer, its image reaches lower frequencies and blurs more along the line"
            label="Length"
            unit="receivers"
            value={windowing.receiver_count}
            onChange={(newReceiverCount) => setWindowing({ ...windowing, receiver_count: newReceiverCount })}
            min={3}
            max={receiverCount}
            whole
            hint={Number.isFinite(windowing.receiver_count) ? `${+((windowing.receiver_count - 1) * spacingM).toFixed(2)} m` : undefined}
          />
          <NumberField
            title="The receivers from one window to the next: how densely the windows cover the line"
            label="Step"
            unit="receivers"
            value={windowing.receiver_step}
            onChange={(receiverStep) => setWindowing({ ...windowing, receiver_step: receiverStep })}
            min={1}
            max={receiverCount}
            whole
            hint={Number.isFinite(windowing.receiver_step) ? `${+(windowing.receiver_step * spacingM).toFixed(2)} m` : undefined}
          />
          {/* The shots' distances: a passive line has no shot. */}
          {showSources && (
            <>
              <NumberField
                label="Nearest shot"
                title="From the window's middle"
                unit="m"
                value={windowing.min_distance_m ?? Number.NaN}
                optional="0"
                onChange={(minDistanceM) => setWindowing({ ...windowing, min_distance_m: minDistanceM })}
                min={0}
              />
              <NumberField
                label="Farthest shot"
                title="From the window's middle"
                unit="m"
                value={windowing.max_distance_m ?? Number.NaN}
                optional="∞"
                onChange={(maxDistanceM) => setWindowing({ ...windowing, max_distance_m: maxDistanceM })}
                gt={bound(windowing.min_distance_m) ?? 0}
              />
            </>
          )}
          {/* The line's tools at the fields' right end, right above its plot. */}
          <div className="fields-tools">
            <BoxTools />
          </div>
        </Fields>
        <div style={{ marginTop: 18 }}>
          <GeometryPlot acquisition={acquisition} windowing={windowing} onCount={onCount} showSources={showSources} unit={unit} />
        </div>
      </PlotBox>
    </Card>
  );
}

/** Each shot cut: muting on, the trigger's shift first (left empty, 0: no shift), then a time
 * window and the arrivals between two velocities, each bound left empty when
 * none, the shot's pulse kept after the slowest; the record previewed, what the muting removes
 * veiled. Off, none of it applies. Each number kept to what the records hold, as sigpipe checks
 * it: the shortest record, the data that ends first once moved (see records.ts). A passive line
 * has no muting: no shot to count a velocity from. */
export function MutingRow({
  acquisition,
  muting,
  setMuting,
  gather = true,
  trigger,
}: {
  acquisition: Profile;
  muting: MutingState;
  setMuting: (muting: MutingState) => void;
  gather?: boolean;
  trigger?: { triggerTimeS: number | null; setTriggerTimeS: (triggerTimeS: number) => void };
}) {
  // What the files' headers say of the trigger, as the field's hint (a file may not say it): one
  // value, in all of them or some, each value when they differ, or nothing.
  const knownTriggerTimesS = acquisition.records.map((record) => record.trigger_time_s).filter((triggerTimeS): triggerTimeS is number => triggerTimeS !== null);
  const saidTriggerTimesS = distinct(knownTriggerTimesS);
  const where = knownTriggerTimesS.length === acquisition.records.length ? "the files' headers" : `${knownTriggerTimesS.length} of ${acquisition.records.length} files' headers`;
  const files =
    saidTriggerTimesS.length === 0
      ? "none in the files' headers"
      : saidTriggerTimesS.length === 1
        ? `${saidTriggerTimesS[0]} s in ${where}`
        : `${saidTriggerTimesS.join(", ")} s in ${where}: each its own`;
  // The limits: the records' data, once moved by the trigger, end first at `data`; the trigger
  // leaves the pulse at the shot (the signal width, one sample at least), a window starts
  // before the data's end.
  const recordDurationS = shortestRecord(acquisition);
  const sampleDurationS = sampleOf(acquisition);
  const dataEndS = dataEnd(acquisition, trigger ? trigger.triggerTimeS : 0);
  const pulseDurationS = bound(muting.pulse_duration_s) ?? sampleDurationS;
  const minTimeS = bound(muting.min_time_s) ?? 0;
  const minVelocityMPerS = bound(muting.min_velocity_m_per_s) ?? 0;
  return (
    <Row
      icon={<ScissorsIcon size={16} />}
      title="Signal muting"
      hint={
        trigger
          ? "The trigger's time shift, then a time window, or arrivals between two velocities."
          : "Keeps a time window, or arrivals between two velocities."
      }
      control={
        <Segmented
          size="sm"
          label="Muting"
          value={muting.step}
          onChange={(step) => setMuting({ ...muting, step })}
          options={[
            { value: "none", label: "Off" },
            { value: "Mute", label: "Mute" },
          ]}
          after={
            // What each setting is, on a sketch: large, on hover; with the muting on only.
            muting.step === "Mute" && (
              <span className="sketch-info" tabIndex={0} aria-label="What each muting setting is">
                <InfoIcon size={15} />
                <span className="sketch-pop" role="tooltip">
                  <MuteSketch scale={1.7} />
                </span>
              </span>
            )
          }
        />
      }
    >
      {muting.step === "Mute" && (
        <>
          <Fields min={100} fit>
            {trigger && (
              <NumberField
                title="When each shot fired after its record began: its traces are shifted back by it"
                label="Trigger delay"
                unit="s"
                value={trigger.triggerTimeS ?? Number.NaN}
                // Unfilled at start: 0, no shift; the files' values in its hint.
                optional="0"
                hint={files}
                onChange={trigger.setTriggerTimeS}
                min={0}
                max={recordDurationS - pulseDurationS}
                step={0.001}
              />
            )}
            <NumberField
              title="Each trace kept from this time on: what comes before is muted"
              label="From"
              unit="s"
              value={muting.min_time_s ?? Number.NaN}
              optional="none"
              onChange={(newMinTimeS) => setMuting({ ...muting, min_time_s: newMinTimeS })}
              min={0}
              lt={dataEndS}
              step={0.1}
            />
            <NumberField
              title="Each trace kept up to this time: what comes after is muted"
              label="To"
              unit="s"
              value={muting.max_time_s ?? Number.NaN}
              optional="none"
              onChange={(maxTimeS) => setMuting({ ...muting, max_time_s: maxTimeS })}
              gt={minTimeS}
              max={recordDurationS}
              step={0.1}
            />
            <NumberField title="The slowest waves kept: what reaches a trace later than its offset over this velocity, past the signal width, is muted" label="Slowest" unit="m/s" value={muting.min_velocity_m_per_s ?? Number.NaN} optional="none" onChange={(newMinVelocityMPerS) => setMuting({ ...muting, min_velocity_m_per_s: newMinVelocityMPerS })} min={0} />
            <NumberField
              title="The fastest waves kept: what reaches a trace before its offset over this velocity is muted"
              label="Fastest"
              unit="m/s"
              value={muting.max_velocity_m_per_s ?? Number.NaN}
              optional="none"
              onChange={(maxVelocityMPerS) => setMuting({ ...muting, max_velocity_m_per_s: maxVelocityMPerS })}
              gt={minVelocityMPerS}
            />
            {/* Empty: one sample (the least, the default). */}
            <NumberField
              title="How long each trace is kept after the slowest waves arrive"
              label="Signal width"
              unit="s"
              value={muting.pulse_duration_s != null && !sameTime(muting.pulse_duration_s, sampleDurationS) ? muting.pulse_duration_s : Number.NaN}
              optional={written(sampleDurationS)}
              onChange={(newPulseDurationS) => setMuting({ ...muting, pulse_duration_s: newPulseDurationS })}
              min={sampleDurationS}
              max={dataEndS}
              step={0.01}
            />
            <NumberField
              title="The samples over which the mute fades in and out, rather than cutting"
              label="Taper"
              unit="samples"
              value={muting.taper_sample_count ? muting.taper_sample_count : Number.NaN}
              optional="none"
              onChange={(taperSampleCount) => setMuting({ ...muting, taper_sample_count: taperSampleCount })}
              min={0}
              whole
            />
          </Fields>
          {gather && (
            <MuteGather
              acquisition={acquisition}
              muting={muting}
              trigger={trigger ? (bound(trigger.triggerTimeS) ?? 0) : 0}
            />
          )}
        </>
      )}
    </Row>
  );
}

// What each muting setting is, on a sketch of a record, always the same (the preview shows the
// record itself): time down from the recording's start, distance from the shot along; the signal
// kept shaded, what is removed veiled, the tapers hatched. Each setting named as its field: at the
// shot, the trigger delay and the window's width on the left; the times From and To on the right,
// spans from the trigger limit (the shot's time, dotted), as the muting measures them; the
// velocities and the taper on their lines.
const SKETCH = {
  w: 440,
  h: 166,
  left: 122, // the shot's distance
  right: 360,
  start: 10, // the recording's start
  shot: 28, // the trigger limit: after the trigger delay
  from: 36, // after the trigger limit
  to: 116,
  bottom: 146, // the record's end
  fast: 0.08, // down a unit along: the fastest arrival
  slow: 0.26, // the slowest
  width: 32, // the window at the shot: the fastest from its top, the slowest from its bottom
  taper: 9,
} as const;

export function MuteSketch({ scale = 1 }: { scale?: number }) {
  const g = SKETCH;
  const fastAt = (x: number) => g.shot + (x - g.left) * g.fast;
  // The slowest from the width's bottom border: what is kept after it at every distance.
  const slowAt = (x: number) => g.shot + g.width + (x - g.left) * g.slow;
  const first = (x: number) => Math.max(fastAt(x), g.from);
  const last = (x: number) => Math.min(slowAt(x), g.to);
  const sampleXs = Array.from({ length: 49 }, (_, i) => g.left + ((g.right - g.left) * i) / 48);
  const points = (edge: (x: number) => number, back: (x: number) => number) =>
    [...sampleXs.map((x) => [x, edge(x)]), ...[...sampleXs].reverse().map((x) => [x, back(x)])]
      .map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`)
      .join(" ");
  const text = (x: number, y: number, words: string, anchor: "start" | "end" | "middle" = "start", slope = 0) => (
    <text x={x} y={y} textAnchor={anchor} transform={slope ? `rotate(${(Math.atan(slope) * 180) / Math.PI} ${x} ${y})` : undefined}>
      {words}
    </text>
  );
  // A time span as a bracket: on the left, opening right; on the right, opening left.
  const bracket = (x: number, startY: number, endY: number, side: "left" | "right") => (
    <path className="bracket" d={side === "left" ? `M${x},${startY}h-4V${endY}h4` : `M${x},${startY}h4V${endY}h-4`} />
  );
  const along = (at: number) => g.left + (g.right - g.left) * at;
  return (
    <svg className="mute-sketch" viewBox={`0 0 ${g.w} ${g.h}`} width={g.w * scale} height={g.h * scale} role="img" aria-label="What each muting setting is">
      <defs>
        <pattern id="mute-sketch-hatch" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect className="hatch-ground" width="4" height="4" />
          <line className="hatch" x1="0" y1="0" x2="0" y2="4" />
        </pattern>
      </defs>
      <rect className="removed" x={g.left} y={g.start} width={g.right - g.left} height={g.bottom - g.start} />
      <polygon className="kept" points={points(first, last)} />
      <polygon className="taper" points={points(first, (x) => Math.min(first(x) + g.taper, last(x)))} />
      <polygon className="taper" points={points((x) => Math.max(last(x) - g.taper, first(x)), last)} />
      {/* The trigger limit: the shot's time, where From and To count from. */}
      <line className="limit" x1={g.left} y1={g.shot} x2={g.right + 48} y2={g.shot} />
      <line className="edge" x1={g.left} y1={g.from} x2={g.right} y2={g.from} />
      <line className="edge" x1={g.left} y1={g.to} x2={g.right} y2={g.to} />
      {/* From the width's borders at the shot: the fastest starts what is kept, the slowest ends it. */}
      <line className="arrival" x1={g.left} y1={g.shot} x2={g.right} y2={fastAt(g.right)} />
      <line className="arrival" x1={g.left} y1={g.shot + g.width} x2={g.right} y2={slowAt(g.right)} />
      <rect className="frame" x={g.left} y={g.start} width={g.right - g.left} height={g.bottom - g.start} />
      {bracket(g.left - 5, g.start, g.shot, "left")}
      {text(g.left - 13, (g.start + g.shot) / 2 + 3.5, "Trigger delay", "end")}
      {bracket(g.left - 5, g.shot, g.shot + g.width, "left")}
      {text(g.left - 13, g.shot + g.width / 2 + 3.5, "Signal width", "end")}
      {bracket(g.right + 5, g.shot, g.from, "right")}
      {text(g.right + 14, (g.shot + g.from) / 2 + 3.5, "From")}
      {/* Past From's label, so that its line crosses nothing. */}
      {bracket(g.right + 44, g.shot, g.to, "right")}
      {text(g.right + 53, (g.shot + g.to) / 2 + 3.5, "To")}
      {/* The velocities and the taper, on their lines. */}
      {text(along(0.34), first(along(0.34)) + g.taper + 10, "Fastest", "middle", g.fast)}
      {text(along(0.3), slowAt(along(0.3)) + 13, "Slowest", "middle", g.slow)}
      {text(along(0.8), first(along(0.8)) + g.taper + 11, "Taper", "middle", g.fast)}
      {text(g.left - 13, g.bottom, "time ↓", "end")}
      {text(g.right, g.bottom + 14, "distance from the shot →", "end")}
    </svg>
  );
}

export function FilteringRow({
  filtering,
  setFiltering,
  nyquist,
  acquisition,
}: {
  filtering: FilteringState;
  setFiltering: (filtering: FilteringState) => void;
  nyquist: number;
  /** The profile a record's spectrum is previewed from, the band kept shaded. */
  acquisition?: Profile;
}) {
  return (
    <Row
      icon={<FilterIcon size={16} />}
      title="Spectral filtering"
      hint="A band-pass before the dispersion images."
      control={
        <Segmented
          size="sm"
          label="Filtering"
          value={filtering.step}
          onChange={(step) => setFiltering({ ...filtering, step })}
          options={[
            { value: "none", label: "Off" },
            { value: "FilterIIR", label: "IIR" },
          ]}
        />
      }
    >
      {filtering.step === "FilterIIR" && (
        <Fields>
          <NumberField title="The lowest frequency kept: below it the band-pass filter removes the signal" label="Low cut" unit="Hz" value={filtering.min_frequency_hz} onChange={(minFrequencyHz) => setFiltering({ ...filtering, min_frequency_hz: minFrequencyHz })} min={0} max={nyquist} step={5} />
          {/* Below Nyquist, strictly: the filter's design refuses it. */}
          <NumberField
            title="The highest frequency kept: above it the band-pass filter removes the signal"
            label="High cut"
            unit="Hz"
            value={filtering.max_frequency_hz ?? Number.NaN}
            optional="0.95 × Nyquist"
            onChange={(maxFrequencyHz) => setFiltering({ ...filtering, max_frequency_hz: maxFrequencyHz })}
            gt={filtering.min_frequency_hz}
            lt={nyquist}
            step={5}
          />
          <NumberField title="The band-pass filter's order: higher, steeper edges and longer ringing" label="Order" value={filtering.order} onChange={(order) => setFiltering({ ...filtering, order })} min={4} step={1} whole />
        </Fields>
      )}
      {/* As the muting's record: shown only with a filter on. */}
      {acquisition && filtering.step !== "none" && <FilterSpectrum acquisition={acquisition} filtering={filtering} />}
    </Row>
  );
}

export function StackingRow({
  title,
  hint,
  stacking,
  setStacking,
  images = false,
}: {
  title: string;
  hint: string;
  stacking: StackingState;
  setStacking: (stacking: StackingState) => void;
  /** The dispersion images' stacking, not the correlations': no phase weighting. */
  images?: boolean;
}) {
  const [linear, root] = images ? ["StackImagesLinear", "StackImagesRoot"] : ["StackLinear", "StackRoot"];
  return (
    <Row
      icon={<StackIcon size={16} />}
      title={title}
      hint={hint}
      control={
        <Segmented
          size="sm"
          label={title}
          value={stacking.step}
          onChange={(step) => setStacking({ ...stacking, step })}
          options={[
            { value: linear, label: "Linear" },
            ...(images ? [] : [{ value: "StackPhaseWeighted", label: "Phase-weighted" }]),
            { value: root, label: "Root" },
          ]}
        />
      }
    >
      {stacking.step === "StackPhaseWeighted" && (
        <Fields>
          <NumberField title="How strongly the stack favours samples whose phases agree across the traces: 0 is a plain mean" label="Power ν" value={stacking.coherence_power} onChange={(coherencePower) => setStacking({ ...stacking, coherence_power: coherencePower })} min={0} whole />
        </Fields>
      )}
      {stacking.step === root && (
        <Fields>
          <NumberField title="The root taken of each value before stacking, raised back after: higher, the coherent signal stands out more" label="Root n" value={stacking.root_order} onChange={(rootOrder) => setStacking({ ...stacking, root_order: rootOrder })} min={1} whole />
        </Fields>
      )}
    </Row>
  );
}

export function DispersionRows({
  dispersion,
  setDispersion,
  nyquist,
  kept,
}: {
  dispersion: DispersionState;
  setDispersion: (dispersion: DispersionState) => void;
  nyquist: number;
  /** The band the filter (and, passive, the whitening) keeps: the image overlaps it, as sigpipe
   * checks (outside, noise alone). None when a cut is not a number (see bandOf). */
  kept?: [number, number];
}) {
  const [keptLow, keptHigh] = kept ?? [0, nyquist];
  return (
    <>
      <Row icon={<SpectrumIcon size={16} />} title="Frequencies">
        <Fields>
          <NumberField title="The image's lowest frequency" label="From" unit="Hz" value={dispersion.min_frequency_hz} onChange={(minFrequencyHz) => setDispersion({ ...dispersion, min_frequency_hz: minFrequencyHz })} min={0} lt={Math.min(nyquist, keptHigh)} />
          <NumberField
            title="The image's highest frequency"
            label="To"
            unit="Hz"
            value={dispersion.max_frequency_hz}
            onChange={(maxFrequencyHz) => setDispersion({ ...dispersion, max_frequency_hz: maxFrequencyHz })}
            gt={Math.max(dispersion.min_frequency_hz, keptLow)}
            max={nyquist}
          />
        </Fields>
      </Row>
      <Row icon={<RulerIcon size={16} />} title="Phase velocities">
        <Fields>
          <NumberField title="The image's lowest phase velocity" label="From" unit="m/s" value={dispersion.min_velocity_m_per_s} onChange={(minVelocityMPerS) => setDispersion({ ...dispersion, min_velocity_m_per_s: minVelocityMPerS })} min={1} />
          <NumberField
            title="The image's highest phase velocity"
            label="To"
            unit="m/s"
            value={dispersion.max_velocity_m_per_s}
            onChange={(maxVelocityMPerS) => setDispersion({ ...dispersion, max_velocity_m_per_s: maxVelocityMPerS })}
            gt={dispersion.min_velocity_m_per_s}
          />
          <NumberField title="How many velocities the image is computed at, between its lowest and highest" label="Steps" value={dispersion.velocity_count} onChange={(velocityCount) => setDispersion({ ...dispersion, velocity_count: velocityCount })} min={1_000} whole />
        </Fields>
      </Row>
    </>
  );
}

/** The workers of a run bar, alike on every page: its icon, its number, its bounds on hover. At
 * most the cores of the machine the jobs run on (the server's), and the job's own most (`most`:
 * a worker a window, a chain); more than that, as many, for good (more windows later do not raise
 * them). */
export function WorkersField({
  workers,
  setWorkers,
  most,
  tip = "Windows computed in parallel",
}: {
  workers: number;
  setWorkers: (workerCount: number) => void;
  most?: number;
  tip?: string;
}) {
  const cores = useJson<Machine>(`${API}/machine`).data?.core_count;
  const maxWorkers = cores === undefined ? most : Math.min(cores, most ?? cores);
  useEffect(() => {
    if (maxWorkers !== undefined && workers > maxWorkers) setWorkers(maxWorkers);
  }, [workers, maxWorkers, setWorkers]);
  // Its icon and its word say it as its number does: what it is, then its bounds.
  return (
    <label className="workers" data-tip={tipOf(tip, boundsOf({ min: 1, max: maxWorkers }))}>
      <CpuIcon size={15} />
      <NumberInput min={1} max={maxWorkers} value={workers} onChange={setWorkers} title={tip} whole />
      <span>workers</span>
    </label>
  );
}

/** Where to go once a processing run is done: its run's picking and Visualization. */
export function NextSteps({ job }: { job: Job }) {
  if (!job.run) return null;
  const run = encodeURIComponent(job.run);
  return (
    <span className="run-next">
      <Link to={`/dispersion_picking?run=${run}`}>
        Pick the curves <ArrowRightIcon size={13} />
      </Link>
      <Link to={`/visualization?run=${run}`}>
        Review <ArrowRightIcon size={13} />
      </Link>
    </span>
  );
}
