import { useMemo, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { API, fetchJson, profileLabel, sent } from "../api";
import {
  bandOf,
  formStages,
  processingOf,
  sentStages,
  usePreset,
  type DispersionState,
  type FilteringState,
  type MutingState,
  type SelectionState,
  type SlicingState,
  type StackingState,
  type StageState,
  type StageStates,
  type WhiteningState,
} from "./processing";
import { bound, issueOf, plural, sameTime } from "../kit/numbers";
import { GeometryPlot } from "./GeometryPlot";
import {
  ArrowRightIcon,
  ClockIcon,
  FilterIcon,
  FolderIcon,
  InfoIcon,
  PulseIcon,
  RulerIcon,
  ScissorsIcon,
  SlidersIcon,
  SpectrumIcon,
  StackIcon,
} from "../kit/icons";
import { BoxTools, Callout, Card, Empty, Failed, Fields, Loading, NumberField, Page, PlotBox, Segmented, SelectField, Stat, Stats } from "../kit/kit";
import { useAddress } from "../components/address";
import { written } from "../kit/numbers";
import { dataEnd, distinct, ownTrigger, receiverSpacingM, recordTime, sampleOf, shortestRecord } from "../components/records";
import { FilterSpectrum } from "./FilterSpectrum";
import { MuteGather } from "./MuteGather";
import type { ArtKind } from "../kit/PageArt";
import { RunPanel, WorkersField } from "../components/RunPanel";
import { useStoredState } from "../kit/stored";
import { useAskedInTurn } from "../kit/askedInTurn";
import { useJson } from "../kit/useJson";
import type {
  SchemaJob as Job,
  SchemaListedProfile as ListedProfile,
  SchemaPreset as Preset,
  SchemaProfile as Profile,
  SchemaWindowing as Windowing,
} from "../schema";

// The three computing pages: the page and its profile, the acquisition's summary, and the one form
// of every mode (the MASW windows with their geometry, the rows of the stages its preset holds, the
// run and the links once it is done).

type Mode = "active" | "passive" | "passive-active";

// Above as many velocity steps, a window's image is over 10 MB to send (about 4 MB a thousand
// steps): slow to show on every page that opens it.
const SLOW_VELOCITY_COUNT = 3_000;
// Past these, a value is most likely a typo: a caution on its field, not a refusal.
const MOST_FILTER_ORDER = 16;
const MOST_ROOT_ORDER = 10;
const FASTEST_NEAR_SURFACE_M_PER_S = 10_000;

export function ComputingPage({
  mode,
  title,
  subtitle,
  icon,
  art,
  needsSources,
}: {
  /** The processing mode its runs use: its preset the form's stages, a job of it still running
   * found back on the page with its profile. */
  mode: Mode;
  title: string;
  subtitle: string;
  icon: ReactNode;
  art: ArtKind;
  /** Active modes: the records are shots, the profile must give their positions. */
  needsSources: boolean;
}) {
  // The profile: the address's (?profile=), kept for the tab, each mode its own.
  const [params, update] = useAddress(`pac.computing.${mode}`);
  const selected = params.get("profile") ?? "";
  const select = (profile: string) => update({ profile: profile || null });
  const [running, setRunning] = useState(false); // the profile frozen while its job runs
  const profileList = useJson<ListedProfile[]>(`${API}/profiles`);
  const profiles = profileList.data ?? [];
  // The profile kept for the page, its records gone since (a profile erased): said, not read.
  const gone = profileList.data !== null && selected !== "" && !profiles.some((profile) => profile.name === selected);
  // The profile's records, its own: none while they load, the last profile's never shown under
  // its name.
  const read = useJson<Profile>(selected ? `${API}/profiles/${encodeURIComponent(selected)}` : null);
  const acquisition = read.data;
  // The mode's preset: the form's stages and their values.
  const { preset, error: presetError } = usePreset(mode);

  const missingSources = needsSources && acquisition !== null && acquisition.records.every((record) => record.source === null);
  // A job of the mode found back by the run bar, a profile chosen or not: the profile it computes
  // shown.
  const showFound = (job: Job) => {
    if (job.target !== selected) update({ profile: job.target });
  };

  return (
    <Page
      icon={icon}
      title={title}
      subtitle={subtitle}
      art={art}
      actions={
        <SelectField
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
          Put each field profile's records in its own folder of data/records. Or model a synthetic
          profile in the <Link to="/modeling/drawing">Modeling app</Link>.
        </Callout>
      )}
      {profileList.error && <Failed title="The profiles could not be listed">{profileList.error}</Failed>}
      {profileList.loading && <Loading what="Listing the profiles…" height={160} />}
      {gone && (
        <Callout tone="warn" title="Profile not found">
          {selected} has no records now. Choose another profile.
        </Callout>
      )}
      {read.error && !gone && <Failed title="The profile could not be read">{read.error}</Failed>}
      {!selected && profiles.length > 0 && (
        <Empty icon={<FolderIcon size={22} />} title="Choose a profile" />
      )}
      {read.loading && <Loading what="Reading the profile…" height={160} />}
      {missingSources && (
        <Failed title="No shot positions">Add source_positions.yaml to the profile's folder.</Failed>
      )}
      {acquisition && acquisition.records.length === 0 && (
        <Callout tone="warn" title="Empty profile">
          The folder has no records.
        </Callout>
      )}
      {acquisition && acquisition.records.length > 0 && !missingSources && (
        <div className="stack">
          <AcquisitionCard acquisition={acquisition} showSources={needsSources} />
          {presetError ? (
            <Failed title="The settings could not load">{presetError}</Failed>
          ) : !preset ? (
            <Loading what="Reading the settings…" height={320} />
          ) : (
            <ComputingForm
              key={selected}
              mode={mode}
              preset={preset}
              acquisition={acquisition}
              profile={selected}
              shots={needsSources}
              onRunning={setRunning}
              onFound={showFound}
            />
          )}
        </div>
      )}
      {!selected && <RunPanel kind="processing" mode={mode} config={null} target={null} missing={["a profile"]} onFound={showFound} />}
    </Page>
  );
}

/** A form's settings, kept for its profile when the page is left: its windows, its stages' states
 * (see formStages) and its workers. */
interface FormSettings {
  windowing: Windowing;
  stages: Partial<StageStates>;
  workers: number;
}

/** The mode's form on the profile's records: its MASW windows, then the stages its preset holds
 * (see stagesOf) in their cards, the records' preprocessing, the interferometry where the shots or
 * the segments are correlated, the dispersion image; then its run. */
function ComputingForm({
  mode,
  preset,
  acquisition,
  profile,
  shots,
  onRunning,
  onFound,
}: {
  mode: Mode;
  preset: Preset;
  acquisition: Profile;
  profile: string;
  /** The records are shots (the active modes), with their positions. */
  shots: boolean;
  /** Whether the form's job runs: the page freezes its profile meanwhile. */
  onRunning: (running: boolean) => void;
  /** A job of the mode found back on the page. */
  onFound: (job: Job) => void;
}) {
  // The settings, kept for this profile when the page is left; frozen while their job runs.
  const [settings, setSettings] = useStoredState<FormSettings>(`pac.form.${mode}.${profile}@1`, {
    windowing: preset.processing.windowing,
    stages: formStages(preset, shots),
    workers: 1,
  });
  const { windowing, workers } = settings;
  // Each stage the preset offers, as kept, else as the preset opens it.
  const stages: Partial<StageStates> = Object.fromEntries(
    Object.entries(formStages(preset, shots)).map(([stage, state]) => [stage, settings.stages[stage as keyof StageStates] ?? state]),
  );
  const { shift, muting, filtering, slicing, selection, whitening, normalization, stacking, imageStacking, dispersion } = stages;
  const setStage =
    <Stage extends keyof StageStates>(stage: Stage) =>
    (state: StageStates[Stage]) =>
      setSettings((previous) => ({ ...previous, stages: { ...previous.stages, [stage]: state } }));
  const [running, setRunning] = useState(false);
  const [windowCount, setWindowCount] = useState(0);
  const nyquist = (acquisition.records[0]?.sampling_frequency_hz ?? 0) / 2;
  // The band the filter and the whitening keep, when both their cuts are numbers: the image
  // overlaps it (sigpipe checks it).
  const filtered = filtering && bandOf(filtering, "FilterIIR");
  const whitened = whitening && bandOf(whitening, "WhitenOnebitApodized");
  const keptBand: [number, number] = [
    Math.max(filtered?.[0] ?? 0, whitened?.[0] ?? 0),
    Math.min(filtered?.[1] ?? nyquist, whitened?.[1] ?? nyquist),
  ];

  const config = {
    profile,
    processing: processingOf(
      preset,
      // No shot: no distances to them, no velocities from them.
      shots ? windowing : { ...windowing, min_distance_m: null, max_distance_m: null },
      sentStages(stages),
    ),
    workers,
  };
  // Whether the muting row keeps everything, which sigpipe refuses: its steps as sent asked of the
  // server, one at a time, by their JSON (asked once however often the form draws); an answer
  // counts for the steps it was asked of alone.
  const mutingSteps = config.processing.records.steps.filter(({ step }) => step === "Shift" || step === "Mute");
  const mutingAsked = mutingSteps.length > 0 ? JSON.stringify(mutingSteps) : null;
  const [mutingAnswer, setMutingAnswer] = useState<{ of: string; keepsEverything: boolean } | null>(null);
  useAskedInTurn(mutingAsked, (asked) =>
    fetchJson<boolean>(`${API}/profiles/${encodeURIComponent(profile)}/muting`, sent({ steps: JSON.parse(asked) as unknown })).then(
      (keepsEverything) => setMutingAnswer({ of: asked, keepsEverything }),
    ),
  );
  const keepsEverything = mutingAnswer !== null && mutingAnswer.of === mutingAsked && mutingAnswer.keepsEverything;

  return (
    <>
      <fieldset className="frozen" disabled={running}>
        <WindowsCard
          acquisition={acquisition}
          windowing={windowing}
          setWindowing={(next) => setSettings((previous) => ({ ...previous, windowing: next }))}
          onCount={setWindowCount}
          showSources={shots}
          unit={shots ? undefined : "records"}
        />

        <Card step={2} title="Preprocessing" hint={`Applied first to each ${shots ? "shot" : "record"}`}>
          <div className="rows">
            {shift && muting && (
              <MutingRow
                acquisition={acquisition}
                muting={muting}
                setMuting={setStage("muting")}
                trigger={{
                  triggerTimeS: shift.trigger_time_s,
                  setTriggerTimeS: (triggerTimeS) => setStage("shift")({ ...shift, trigger_time_s: triggerTimeS }),
                }}
              />
            )}
            {filtering && (
              <FilteringRow
                filtering={filtering}
                setFiltering={setStage("filtering")}
                nyquist={nyquist}
                iirMaxFrequencyNyquistFraction={preset.iir_max_frequency_nyquist_fraction}
                acquisition={acquisition}
              />
            )}
          </div>
        </Card>

        {stacking && (
          <Card
            step={3}
            title="Interferometry"
            hint={
              slicing
                ? "Segments cleaned, correlated, then stacked into virtual shots"
                : "Shots correlated with the nearest receiver, then stacked"
            }
          >
            <div className="rows">
              {slicing && <SlicingRow slicing={slicing} setSlicing={setStage("slicing")} acquisition={acquisition} />}
              {selection && <SelectionRow selection={selection} setSelection={setStage("selection")} />}
              {whitening && (
                <WhiteningRow
                  whitening={whitening}
                  setWhitening={setStage("whitening")}
                  nyquist={nyquist}
                  segmentS={slicing ? bound(slicing.segment_duration_s) : null}
                />
              )}
              {normalization && <NormalizationRow normalization={normalization} setNormalization={setStage("normalization")} />}
              <StackingRow
                title="Correlation stacking"
                hint={`How the ${slicing ? "segments'" : "shots'"} correlations add up`}
                stacking={stacking}
                setStacking={setStage("stacking")}
              />
            </div>
          </Card>
        )}

        <Card
          step={stacking ? 4 : 3}
          title="Dispersion image"
          hint={stacking ? "The stacked virtual shot's dispersion image" : "Each shot's dispersion image, then their stack"}
        >
          <div className="rows">
            {dispersion && <DispersionRows dispersion={dispersion} setDispersion={setStage("dispersion")} nyquist={nyquist} kept={keptBand} />}
            {imageStacking && (
              <StackingRow
                title="Dispersion image stacking"
                hint={"How shots' dispersion images add up\nLinear: every shot counts\nRoot: what most shots share"}
                stacking={imageStacking}
                setStacking={setStage("imageStacking")}
                images
              />
            )}
          </div>
        </Card>
      </fieldset>

      <RunPanel
        kind="processing"
        mode={mode}
        target={profile}
        onRunning={(now) => {
          setRunning(now);
          onRunning(now);
        }}
        onFound={onFound}
        config={config}
        missing={[
          ...(windowCount === 0 ? [shots ? "a window with a shot" : "a window"] : []),
          ...(keepsEverything ? ["a time or a velocity to mute"] : []),
        ]}
        summary={
          <>
            <span>
              <b>{plural(windowCount, "window")}</b> to compute
            </span>
            {/* A worker a window at most. */}
            <WorkersField
              workers={workers}
              setWorkers={(next) => setSettings((previous) => ({ ...previous, workers: next }))}
              most={windowCount || undefined}
            />
          </>
        }
        after={(job) => <NextSteps job={job} />}
      />
    </>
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
        <Stat label="Profile length" value={`${+lengthM.toFixed(2)} m`} />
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
                  <td className="num">{recordTime(record.duration_s)}</td>
                  <td className="num">{+record.sampling_frequency_hz.toFixed(1)}</td>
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
  // Each field's bounds; the windows asked of the server once every value is within them.
  const lengthBounds = { min: 3, max: receiverCount };
  const stepBounds = { min: 1, max: receiverCount };
  const nearestBounds = { min: 0 };
  const farthestBounds = { gt: bound(windowing.min_distance_m) ?? 0 };
  const settled =
    issueOf(windowing.receiver_count, lengthBounds, { whole: true }) === null &&
    issueOf(windowing.receiver_step, stepBounds, { whole: true }) === null &&
    (!showSources ||
      (issueOf(windowing.min_distance_m ?? Number.NaN, nearestBounds, { optional: "0" }) === null &&
        issueOf(windowing.max_distance_m ?? Number.NaN, farthestBounds, { optional: "∞" }) === null));
  return (
    <Card step={1} title="MASW windows">
      <PlotBox>
        <Fields>
          <NumberField
            title="Receivers in each window"
            label="Length"
            unit="receivers"
            value={windowing.receiver_count}
            onChange={(newReceiverCount) => setWindowing({ ...windowing, receiver_count: newReceiverCount })}
            {...lengthBounds}
            whole
            hint={Number.isFinite(windowing.receiver_count) ? `${+((windowing.receiver_count - 1) * spacingM).toFixed(2)} m` : undefined}
          />
          <NumberField
            title="Receivers from one window to the next"
            label="Step"
            unit="receivers"
            value={windowing.receiver_step}
            onChange={(receiverStep) => setWindowing({ ...windowing, receiver_step: receiverStep })}
            {...stepBounds}
            whole
            hint={Number.isFinite(windowing.receiver_step) ? `${+(windowing.receiver_step * spacingM).toFixed(2)} m` : undefined}
          />
          {/* The shots' distances: a passive profile has no shot. */}
          {showSources && (
            <>
              <NumberField
                label="Nearest shot"
                title="From the window's center"
                unit="m"
                value={windowing.min_distance_m ?? Number.NaN}
                optional="0"
                onChange={(minDistanceM) => setWindowing({ ...windowing, min_distance_m: minDistanceM })}
                {...nearestBounds}
              />
              <NumberField
                label="Farthest shot"
                title="From the window's center"
                unit="m"
                value={windowing.max_distance_m ?? Number.NaN}
                optional="∞"
                onChange={(maxDistanceM) => setWindowing({ ...windowing, max_distance_m: maxDistanceM })}
                {...farthestBounds}
              />
            </>
          )}
          {/* The profile's tools at the fields' right end, right above its plot. */}
          <div className="fields-tools">
            <BoxTools />
          </div>
        </Fields>
        <GeometryPlot acquisition={acquisition} windowing={windowing} settled={settled} onCount={onCount} showSources={showSources} unit={unit} />
      </PlotBox>
    </Card>
  );
}

/** Each shot cut: muting on, the trigger's shift first (left empty, each file's own), then a time
 * window and the arrivals between two velocities, each bound left empty when
 * none, the shot's pulse kept after the slowest; the record previewed, what the muting removes
 * veiled. Off, none of it applies. Each number kept to what the records hold, as sigpipe checks
 * it: the shortest record, the data that ends first once moved (see records.ts). A passive profile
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
        : `${saidTriggerTimesS.join(", ")} s in ${where}, differing per file`;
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
          ? "Trigger shift, then a time or velocity window"
          : "Keeps a time or velocity window"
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
                title="Time between record start and shot"
                label="Trigger delay"
                unit="s"
                value={trigger.triggerTimeS ?? Number.NaN}
                // Unfilled: each file's own (sigpipe's Shift); the files' values in its hint.
                optional={ownTrigger(acquisition)}
                hint={files}
                onChange={trigger.setTriggerTimeS}
                min={0}
                max={recordDurationS - pulseDurationS}
                step={0.001}
              />
            )}
            <NumberField
              title="Start of the kept time window"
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
              title="End of the kept time window"
              label="To"
              unit="s"
              value={muting.max_time_s ?? Number.NaN}
              optional="none"
              onChange={(maxTimeS) => setMuting({ ...muting, max_time_s: maxTimeS })}
              gt={minTimeS}
              max={recordDurationS}
              step={0.1}
            />
            <NumberField title="Arrivals slower than this are muted" label="Slowest" unit="m/s" value={muting.min_velocity_m_per_s ?? Number.NaN} optional="none" onChange={(newMinVelocityMPerS) => setMuting({ ...muting, min_velocity_m_per_s: newMinVelocityMPerS })} min={0} />
            <NumberField
              title="Arrivals faster than this are muted"
              label="Fastest"
              unit="m/s"
              value={muting.max_velocity_m_per_s ?? Number.NaN}
              optional="none"
              onChange={(maxVelocityMPerS) => setMuting({ ...muting, max_velocity_m_per_s: maxVelocityMPerS })}
              gt={minVelocityMPerS}
            />
            {/* Empty: one sample (the least, the default). */}
            <NumberField
              title="Time kept after the slowest arrival"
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
              title="Samples over which the mute fades"
              label="Taper"
              unit="samples"
              value={muting.taper_sample_count ? muting.taper_sample_count : Number.NaN}
              optional="none"
              onChange={(taperSampleCount) => setMuting({ ...muting, taper_sample_count: taperSampleCount })}
              min={0}
              whole
              warning={muting.taper_sample_count > Math.round(recordDurationS / sampleDurationS) ? "Longer than the record" : undefined}
            />
          </Fields>
          {gather && (
            <MuteGather
              acquisition={acquisition}
              muting={muting}
              // Left empty, the previewed file's own, as the run's; no trigger row, no shift.
              trigger={trigger ? bound(trigger.triggerTimeS) : 0}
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
  iirMaxFrequencyNyquistFraction,
  acquisition,
}: {
  filtering: FilteringState;
  setFiltering: (filtering: FilteringState) => void;
  nyquist: number;
  /** The high cut the filter keeps when none is given, a fraction of Nyquist (the preset's). */
  iirMaxFrequencyNyquistFraction: number;
  /** The profile a record's spectrum is previewed from, the band kept shaded. */
  acquisition?: Profile;
}) {
  return (
    <Row
      icon={<FilterIcon size={16} />}
      title="Spectral filtering"
      hint="A band-pass before the dispersion images"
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
          {/* Under the high cut in force: the one typed, else the filter's own. */}
          <NumberField
            title="The lowest frequency kept"
            label="Low cut"
            unit="Hz"
            value={filtering.min_frequency_hz}
            onChange={(minFrequencyHz) => setFiltering({ ...filtering, min_frequency_hz: minFrequencyHz })}
            min={0}
            lt={Number.isFinite(filtering.max_frequency_hz ?? Number.NaN) ? (filtering.max_frequency_hz ?? undefined) : iirMaxFrequencyNyquistFraction * nyquist}
            step={5}
          />
          {/* Below Nyquist, strictly: the filter's design refuses it. */}
          <NumberField
            title="The highest frequency kept"
            label="High cut"
            unit="Hz"
            value={filtering.max_frequency_hz ?? Number.NaN}
            optional={`${iirMaxFrequencyNyquistFraction} × Nyquist`}
            onChange={(maxFrequencyHz) => setFiltering({ ...filtering, max_frequency_hz: maxFrequencyHz })}
            gt={filtering.min_frequency_hz}
            lt={nyquist}
            step={5}
          />
          <NumberField
            title="Order of the band-pass filter"
            label="Order"
            value={filtering.order}
            onChange={(order) => setFiltering({ ...filtering, order })}
            min={4}
            step={1}
            whole
            warning={filtering.order > MOST_FILTER_ORDER ? `Above ${MOST_FILTER_ORDER}, the filter rings` : undefined}
          />
        </Fields>
      )}
      {/* As the muting's record: shown only with a filter on. */}
      {acquisition && filtering.step !== "none" && <FilterSpectrum acquisition={acquisition} filtering={filtering} />}
    </Row>
  );
}

/** A passive record cut into segments, each correlated apart: their length, and how far one
 * starts after the last (empty: the segment's length, end to end); a segment within the shortest
 * record (see records.ts). */
function SlicingRow({
  slicing,
  setSlicing,
  acquisition,
}: {
  slicing: SlicingState;
  setSlicing: (slicing: SlicingState) => void;
  acquisition: Profile;
}) {
  const data = shortestRecord(acquisition);
  const segment = bound(slicing.segment_duration_s);
  return (
    <Row icon={<ClockIcon size={16} />} title="Slicing" hint="Cuts each record into segments">
      <Fields>
        <NumberField
          title="Length of each noise segment"
          label="Segment"
          unit="s"
          value={slicing.segment_duration_s}
          onChange={(segmentDurationS) => setSlicing({ ...slicing, segment_duration_s: segmentDurationS })}
          min={0.1}
          max={data}
          step={0.05}
        />
        <NumberField
          title="Time between segment starts"
          label="Step"
          unit="s"
          value={slicing.segment_step_s ?? Number.NaN}
          optional={segment !== null ? written(segment) : "segment"}
          onChange={(segmentStepS) => setSlicing({ ...slicing, segment_step_s: segmentStepS })}
          min={0.01}
          max={segment ?? data}
          step={0.01}
        />
      </Fields>
    </Row>
  );
}

/** The segments kept whose f-k energy runs along the profile, between two velocities (each empty,
 * the band open on that side). */
function SelectionRow({ selection, setSelection }: { selection: SelectionState; setSelection: (selection: SelectionState) => void }) {
  return (
    <Row
      icon={<SlidersIcon size={16} />}
      title="Segment selection"
      hint="Keeps segments whose energy travels along the profile"
    >
      <Fields>
        <NumberField
          title="Minimum fraction of one-way FK energy"
          label="Threshold"
          value={selection.threshold}
          onChange={(threshold) => setSelection({ ...selection, threshold })}
          min={0}
          max={1}
          step={0.1}
        />
        {/* The band's velocities: empty, the band open on that side (0, ∞). */}
        <NumberField
          title="Slowest velocity in the FK selection"
          label="Slowest"
          unit="m/s"
          value={selection.min_velocity_m_per_s ?? Number.NaN}
          optional="0"
          onChange={(minVelocityMPerS) => setSelection({ ...selection, min_velocity_m_per_s: minVelocityMPerS })}
          min={0}
        />
        <NumberField
          title="Fastest velocity in the FK selection"
          label="Fastest"
          unit="m/s"
          value={selection.max_velocity_m_per_s ?? Number.NaN}
          optional="∞"
          onChange={(maxVelocityMPerS) => setSelection({ ...selection, max_velocity_m_per_s: maxVelocityMPerS })}
          gt={bound(selection.min_velocity_m_per_s) ?? 0}
        />
      </Fields>
    </Row>
  );
}

/** Each segment's spectrum flattened: one-bit, or one-bit within a band tapered at its edges (two
 * of a segment's frequency steps wide at least: `segmentS`, the segment's length). */
function WhiteningRow({
  whitening,
  setWhitening,
  nyquist,
  segmentS,
}: {
  whitening: WhiteningState;
  setWhitening: (whitening: WhiteningState) => void;
  nyquist: number;
  segmentS: number | null;
}) {
  const whitened = bandOf(whitening, "WhitenOnebitApodized");
  return (
    <Row
      icon={<SpectrumIcon size={16} />}
      title="Spectral whitening"
      hint="Flattens each segment's spectrum"
      control={
        <Segmented
          size="sm"
          label="Whitening"
          value={whitening.step}
          onChange={(step) => setWhitening({ ...whitening, step })}
          options={[
            { value: "none", label: "Off" },
            { value: "WhitenOnebit", label: "One-bit" },
            { value: "WhitenOnebitApodized", label: "One-bit, tapered" },
          ]}
        />
      }
    >
      {whitening.step === "WhitenOnebitApodized" && (
        <Fields>
          <NumberField
            title="The lowest frequency whitened"
            label="From"
            unit="Hz"
            value={whitening.min_frequency_hz}
            onChange={(minFrequencyHz) => setWhitening({ ...whitening, min_frequency_hz: minFrequencyHz })}
            min={0}
            max={nyquist}
            step={5}
          />
          {/* Two of a segment's frequency steps at least: sigpipe whitens no narrower. */}
          <NumberField
            title="The highest frequency whitened"
            label="To"
            unit="Hz"
            value={whitening.max_frequency_hz ?? Number.NaN}
            optional="Nyquist"
            onChange={(maxFrequencyHz) => setWhitening({ ...whitening, max_frequency_hz: maxFrequencyHz })}
            min={segmentS !== null ? whitening.min_frequency_hz + 2 / segmentS : undefined}
            gt={segmentS !== null ? undefined : whitening.min_frequency_hz}
            max={nyquist}
            step={5}
          />
          {/* Narrower than the band, when there is one (its "To" says otherwise). */}
          <NumberField
            title="Fade width at each band edge"
            label="Taper"
            unit="Hz"
            value={whitening.taper_bandwidth_hz}
            onChange={(taperBandwidthHz) => setWhitening({ ...whitening, taper_bandwidth_hz: taperBandwidthHz })}
            gt={0}
            lt={whitened ? whitened[1] - whitened[0] : undefined}
            max={nyquist / 4}
            step={1}
          />
        </Fields>
      )}
    </Row>
  );
}

/** Each segment's loud and quiet moments evened out: one-bit, or off. */
function NormalizationRow({
  normalization,
  setNormalization,
}: {
  normalization: StageState;
  setNormalization: (normalization: StageState) => void;
}) {
  return (
    <Row
      icon={<PulseIcon size={16} />}
      title="Temporal normalization"
      hint="Evens out loud and quiet moments"
      control={
        <Segmented
          size="sm"
          label="Normalization"
          value={normalization.step}
          onChange={(step) => setNormalization({ ...normalization, step })}
          options={[
            { value: "none", label: "Off" },
            { value: "NormalizeOnebit", label: "One-bit" },
          ]}
        />
      }
    />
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
          <NumberField title={"Power of the phase coherence\n0 is a plain mean"} label="Power ν" value={stacking.coherence_power} onChange={(coherencePower) => setStacking({ ...stacking, coherence_power: coherencePower })} min={0} whole />
        </Fields>
      )}
      {stacking.step === root && (
        <Fields>
          <NumberField
            title="Order of the root taken before stacking"
            label="Root n"
            value={stacking.root_order}
            onChange={(rootOrder) => setStacking({ ...stacking, root_order: rootOrder })}
            min={1}
            whole
            warning={stacking.root_order > MOST_ROOT_ORDER ? `Above ${MOST_ROOT_ORDER}, the stack keeps little but the signs` : undefined}
          />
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
            warning={dispersion.max_velocity_m_per_s > FASTEST_NEAR_SURFACE_M_PER_S ? "Faster than near-surface waves" : undefined}
          />
          <NumberField
            title="Number of velocities in the image"
            label="Steps"
            value={dispersion.velocity_count}
            onChange={(velocityCount) => setDispersion({ ...dispersion, velocity_count: velocityCount })}
            min={1_000}
            whole
            warning={
              dispersion.velocity_count > SLOW_VELOCITY_COUNT
                ? `Above ${written(SLOW_VELOCITY_COUNT)} steps, each window's image is slow to show`
                : undefined
            }
          />
        </Fields>
      </Row>
    </>
  );
}

/** Where to go once a processing run is done: its run's picking and Visualization. */
export function NextSteps({ job }: { job: Job }) {
  if (!job.run) return null;
  const run = encodeURIComponent(job.run);
  return (
    <span className="run-next">
      <Link to={`/processing/dispersion-picking?run=${run}`}>
        Pick the curves <ArrowRightIcon size={13} />
      </Link>
      <Link to={`/processing/visualization?run=${run}`}>
        Review <ArrowRightIcon size={13} />
      </Link>
    </span>
  );
}
