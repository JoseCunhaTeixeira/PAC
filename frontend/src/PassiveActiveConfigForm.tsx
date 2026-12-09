import { useState } from "react";
import {
  DispersionRows,
  FilteringRow,
  MutingRow,
  NextSteps,
  StackingRow,
  WindowsCard,
  WorkersField,
  type FormProps,
} from "./components/computing";
import { Callout, Card } from "./components/kit";
import { RunPanel } from "./components/RunPanel";
import { useStoredState } from "./components/stored";
import {
  bandOf,
  mutingStages,
  processingOf,
  stageOf,
  usePreset,
} from "./processing";
import type { SchemaPreset as Preset } from "./schema";

export function ConfigForm({ acquisition, profile, onRunning }: FormProps) {
  const { preset, error } = usePreset("passive-active");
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
  const kept = `pac.form.passive-active.${profile}`;
  const [running, setRunning] = useState(false);
  const nyquist = (acquisition.records[0]?.sampling_frequency_hz ?? 0) / 2;

  // A stage is a step of sigpipe's now, its kind in place of a method: an earlier session's
  // values are not kept (each key's last @).
  const [windowing, setWindowing] = useStoredState(
    `${kept}.windowing@3`,
    preset.processing.windowing,
  );
  const [trigger, setTrigger] = useStoredState(
    `${kept}.trigger@6`,
    stageOf(preset, "shift"),
  );
  const [muting, setMuting] = useStoredState(
    `${kept}.muting@5`,
    stageOf(preset, "muting"),
  );
  const [filtering, setFiltering] = useStoredState(
    `${kept}.filtering@4`,
    stageOf(preset, "filtering"),
  );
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
    processing: processingOf(preset, windowing, {
      ...mutingStages(trigger, muting),
      filtering,
      stacking,
      dispersion,
    }),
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
          showSources
        />

        <Card
          step={2}
          title="Preprocessing"
          hint="Applied to each shot first."
        >
          <div className="rows">
            <MutingRow
              acquisition={acquisition}
              muting={muting}
              setMuting={setMuting}
              trigger={{
                triggerTimeS: trigger.trigger_time_s,
                setTriggerTimeS: (triggerTimeS) => setTrigger({ ...trigger, trigger_time_s: triggerTimeS }),
              }}
            />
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
          hint="Each shot correlated with its nearest receiver, then stacked into a virtual shot."
        >
          <div className="rows">
            <StackingRow
              title="Correlation stacking"
              hint="How the shots' correlations add up."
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
              kept={bandOf(filtering, "FilterIIR")}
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
        missing={windowCount === 0 ? ["a window with a shot"] : []}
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
