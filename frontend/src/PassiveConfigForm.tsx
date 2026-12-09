import { useState } from "react";
import {
  DispersionRows,
  FilteringRow,
  NextSteps,
  Row,
  StackingRow,
  WindowsCard,
  WorkersField,
  type FormProps,
} from "./components/computing";
import {
  ClockIcon,
  PulseIcon,
  SlidersIcon,
  SpectrumIcon,
} from "./components/icons";
import {
  Callout,
  Card,
  Fields,
  NumberField,
  Segmented,
} from "./components/kit";
import { bound, written, sameTime } from "./components/numbers";
import { shortestRecord } from "./components/records";
import { RunPanel } from "./components/RunPanel";
import { useStoredState } from "./components/stored";
import {
  bandOf,
  processingOf,
  stageOf,
  usePreset,
} from "./processing";
import type { SchemaPreset as Preset } from "./schema";

export function ConfigForm({ acquisition, profile, onRunning }: FormProps) {
  const { preset, error } = usePreset("passive");
  if (error)
    return (
      <Callout tone="error" title="The settings could not load">
        {error}
      </Callout>
    );
  if (!preset) return <p className="muted">Loading the settings…</p>;
  return (
    <Form
      acquisition={acquisition}
      profile={profile}
      preset={preset}
      onRunning={onRunning}
    />
  );
}

function Form({
  acquisition,
  profile,
  preset,
  onRunning,
}: FormProps & { preset: Preset }) {
  // The settings, kept for this profile when the page is left; frozen while their job runs.
  const kept = `pac.form.passive.${profile}`;
  const [running, setRunning] = useState(false);
  const nyquist = (acquisition.records[0]?.sampling_frequency_hz ?? 0) / 2;

  // A stage is a step of sigpipe's now, its kind in place of a method: an earlier session's
  // values are not kept (each key's last @).
  const [windowing, setWindowing] = useStoredState(
    `${kept}.windowing@3`,
    preset.processing.windowing,
  );
  const [filtering, setFiltering] = useStoredState(
    `${kept}.filtering@4`,
    stageOf(preset, "filtering"),
  );
  // The step, empty: the segment's length, segments end to end.
  const [slicing, setSlicing] = useState(() => {
    const given = stageOf(preset, "slicing");
    return { ...given, segment_step_s: given.segment_step_s != null && sameTime(given.segment_step_s, given.segment_duration_s) ? null : given.segment_step_s };
  });
  // What the records hold (see records.ts): a segment within the shortest record; its
  // frequency step, 1/segment.
  const data = shortestRecord(acquisition);
  const segment = bound(slicing.segment_duration_s);
  const [selection, setSelection] = useStoredState(
    `${kept}.selection@6`,
    stageOf(preset, "selection"),
  );
  const [whitening, setWhitening] = useStoredState(
    `${kept}.whitening@4`,
    stageOf(preset, "whitening"),
  );
  const [normalization, setNormalization] = useStoredState(
    `${kept}.normalization@3`,
    stageOf(preset, "normalization"),
  );
  // The band the filter and the whitening keep, when both their cuts are numbers: the image
  // overlaps it (sigpipe checks it).
  const filtered = bandOf(filtering, "FilterIIR");
  const whitened = bandOf(whitening, "WhitenOnebitApodized");
  const keptBand: [number, number] = [
    Math.max(filtered?.[0] ?? 0, whitened?.[0] ?? 0),
    Math.min(filtered?.[1] ?? nyquist, whitened?.[1] ?? nyquist),
  ];
  const [dispersion, setDispersion] = useStoredState(
    `${kept}.dispersion@4`,
    stageOf(preset, "dispersion"),
  );
  const [stacking, setStacking] = useStoredState(
    `${kept}.stacking@5`,
    stageOf(preset, "stacking"),
  );
  const [workers, setWorkers] = useStoredState(`${kept}.workers@2`, 1);
  const [windowCount, setWindowCount] = useState(0);

  const config = {
    profile,
    processing: processingOf(
      preset,
      // No shot: no distances to them, no velocities from them.
      { ...windowing, min_distance_m: null, max_distance_m: null },
      {
        filtering,
        slicing: { ...slicing, segment_step_s: bound(slicing.segment_step_s) ?? slicing.segment_duration_s },
        selection,
        whitening,
        normalization,
        stacking,
        dispersion,
      },
    ),
    workers,
  };

  return (
    <>
      <fieldset className="frozen" disabled={running}>
        <WindowsCard
          acquisition={acquisition}
          windowing={windowing}
          setWindowing={setWindowing}
          onCount={setWindowCount}
          showSources={false}
          unit="records"
        />

        <Card
          step={2}
          title="Preprocessing"
          hint="Applied to each record first."
        >
          <div className="rows">
            <FilteringRow
              filtering={filtering}
              setFiltering={setFiltering}
              nyquist={nyquist}
              acquisition={acquisition}
            />
          </div>
        </Card>

        <Card
          step={3}
          title="Interferometry"
          hint="Short segments, cleaned, correlated, then stacked into virtual shots."
        >
          <div className="rows">
            <Row
              icon={<ClockIcon size={16} />}
              title="Slicing"
              hint="The segments each record is cut into."
            >
              <Fields>
                <NumberField
                  title="How long each noise segment is: each is correlated apart, then the correlations stacked"
                  label="Segment"
                  unit="s"
                  value={slicing.segment_duration_s}
                  onChange={(segmentDurationS) =>
                    setSlicing({ ...slicing, segment_duration_s: segmentDurationS })
                  }
                  min={0.1}
                  max={data}
                  step={0.05}
                />
                <NumberField
                  title="How far one segment starts after the last: less than a segment, they overlap"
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
            <Row
              icon={<SlidersIcon size={16} />}
              title="Segment selection"
              hint="Keeps the segments whose energy travels along the line (FK, always on); a window with a trace left out is refused."
            >
              <Fields>
                <NumberField
                  title="How much of a segment's f-k energy must run one way along the line for it to be kept: 0 keeps all, 1 only waves running one way"
                  label="Threshold"
                  value={selection.threshold}
                  onChange={(threshold) =>
                    setSelection({ ...selection, threshold })
                  }
                  min={0}
                  max={1}
                  step={0.1}
                />
                {/* The band's velocities: empty, the band open on that side (0, ∞). */}
                <NumberField
                  title="The slowest waves the f-k selection weighs"
                  label="Slowest"
                  unit="m/s"
                  value={selection.min_velocity_m_per_s ?? Number.NaN}
                  optional="0"
                  onChange={(minVelocityMPerS) => setSelection({ ...selection, min_velocity_m_per_s: minVelocityMPerS })}
                  min={0}
                />
                <NumberField
                  title="The fastest waves the f-k selection weighs"
                  label="Fastest"
                  unit="m/s"
                  value={selection.max_velocity_m_per_s ?? Number.NaN}
                  optional="∞"
                  onChange={(maxVelocityMPerS) => setSelection({ ...selection, max_velocity_m_per_s: maxVelocityMPerS })}
                  gt={bound(selection.min_velocity_m_per_s) ?? 0}
                />
              </Fields>
            </Row>
            <Row
              icon={<SpectrumIcon size={16} />}
              title="Spectral whitening"
              hint="Flattens each segment's spectrum."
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
                    min={segment !== null ? whitening.min_frequency_hz + 2 / segment : undefined}
                    gt={segment !== null ? undefined : whitening.min_frequency_hz}
                    max={nyquist}
                    step={5}
                  />
                  {/* Narrower than the band, when there is one (its "To" says otherwise). */}
                  <NumberField
                    title="The width over which the whitened band fades at each edge"
                    label="Taper"
                    unit="Hz"
                    value={whitening.taper_bandwidth_hz}
                    onChange={(taperBandwidthHz) =>
                      setWhitening({ ...whitening, taper_bandwidth_hz: taperBandwidthHz })
                    }
                    gt={0}
                    lt={whitened ? whitened[1] - whitened[0] : undefined}
                    max={nyquist / 4}
                    step={1}
                  />
                </Fields>
              )}
            </Row>
            <Row
              icon={<PulseIcon size={16} />}
              title="Temporal normalization"
              hint="Evens out loud and quiet moments."
              control={
                <Segmented
                  size="sm"
                  label="Normalization"
                  value={normalization.step}
                  onChange={(step) =>
                    setNormalization({ ...normalization, step })
                  }
                  options={[
                    { value: "none", label: "Off" },
                    { value: "NormalizeOnebit", label: "One-bit" },
                  ]}
                />
              }
            />
            <StackingRow
              title="Correlation stacking"
              hint="How the segments' correlations add up."
              stacking={stacking}
              setStacking={setStacking}
            />
          </div>
        </Card>

        <Card
          step={4}
          title="Dispersion image"
          hint="The stacked virtual shot's dispersion image."
        >
          <div className="rows">
            <DispersionRows
              dispersion={dispersion}
              setDispersion={setDispersion}
              nyquist={nyquist}
              kept={keptBand}
            />
          </div>
        </Card>
      </fieldset>

      <RunPanel
        kind="processing"
        onRunning={(now) => {
          setRunning(now);
          onRunning?.(now);
        }}
        config={config}
        missing={windowCount === 0 ? ["a window"] : []}
        summary={
          <>
            <span>
              <b>{windowCount}</b> windows to compute
            </span>
            {/* A worker a window at most. */}
            <WorkersField workers={workers} setWorkers={setWorkers} most={windowCount || undefined} />
          </>
        }
        after={(job) => <NextSteps job={job} />}
      />
    </>
  );
}
