import { useState } from "react";
import { type Dispersion, type Windowing } from "./api";
import {
  buildFilteringParams,
  buildWindowing,
  buildMutingParams,
  buildStackingParams,
  buildTriggerParams,
} from "./builders";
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
  type FilteringState,
  type MutingState,
  type PresetDefaults,
  type StackingState,
  stage,
  triggerDefault,
  usePreset,
} from "./presets";

export function ConfigForm({ acquisition, profile, onRunning }: FormProps) {
  const { preset, error } = usePreset("passive-active", profile);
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
}: FormProps & { preset: PresetDefaults }) {
  // The settings, kept for this profile when the page is left; frozen while their job runs.
  const kept = `pac.form.passive-active.${profile}`;
  const [running, setRunning] = useState(false);
  const nyquist = (acquisition.sampling_frequencies[0] ?? 0) / 2;
  const nCpus = navigator.hardwareConcurrency || 1;

  const [windowing, setWindowing] = useStoredState(
    `${kept}.windowing`,
    stage<Windowing>(preset, "windowing"),
  );
  // @2: since the bounds may be empty and the trigger the files', an earlier session's
  // stand-in values are not kept. Nor, since the settings' names are in full (each stage's last
  // @), are the values it stored under the short ones.
  const [trigger, setTrigger] = useStoredState(
    `${kept}.trigger@4`,
    triggerDefault(preset),
  );
  const [muting, setMuting] = useStoredState(
    `${kept}.muting@3`,
    stage<MutingState>(preset, "muting"),
  );
  const [filtering, setFiltering] = useStoredState(
    `${kept}.filtering@2`,
    stage<FilteringState>(preset, "filtering"),
  );
  const [dispersion, setDispersion] = useStoredState(
    `${kept}.dispersion@2`,
    stage<Dispersion>(preset, "dispersion"),
  );
  // @2: phase-weighted by default, an earlier session's stored stack is not kept.
  const [stacking, setStacking] = useStoredState(
    `${kept}.stacking@3`,
    stage<StackingState>(preset, "stacking"),
  );
  const [workers, setWorkers] = useStoredState(`${kept}.workers`, 1);
  const [nPositions, setNPositions] = useState(0);

  // At most one worker a window.
  const maxWorkers = nPositions > 0 ? Math.min(nCpus, nPositions) : nCpus;
  // Fewer windows than workers: as many workers, for good (more windows later do not raise them).
  if (workers > maxWorkers) setWorkers(maxWorkers);
  const config = {
    profile,
    mode: "passive-active",
    overrides: {
      windowing: buildWindowing(windowing),
      trigger: buildTriggerParams(trigger, muting),
      muting: buildMutingParams(muting),
      filtering: buildFilteringParams(filtering),
      stacking: buildStackingParams(stacking),
      dispersion,
    },
    workers,
  };

  return (
    <>
      <fieldset className="frozen" disabled={running}>
        <WindowsCard
          acquisition={acquisition}
          windowing={windowing}
          setWindowing={setWindowing}
          onCount={setNPositions}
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
                triggerTime: trigger.trigger_time,
                setTriggerTime: (triggerTime) => setTrigger({ trigger_time: triggerTime }),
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
              kept={filtering.method === "iir" ? [filtering.min_frequency, filtering.max_frequency] : undefined}
            />
          </div>
        </Card>
      </fieldset>

      <RunPanel
        onRunning={(now) => {
          setRunning(now);
          onRunning?.(now);
        }}
        config={config}
        missing={nPositions === 0 ? ["a window with a shot"] : []}
        summary={
          <>
            <span>
              <b>{nPositions}</b> windows to compute
            </span>
            <WorkersField
              workers={workers}
              setWorkers={setWorkers}
              maxWorkers={maxWorkers}
            />
          </>
        }
        after={(job) => <NextSteps job={job} />}
      />
    </>
  );
}
