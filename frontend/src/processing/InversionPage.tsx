import { useCallback, useState } from "react";
import { Link } from "react-router-dom";
import { API } from "../api";
import { PROCESSING_PLACE, useAddress } from "../components/address";
import {
  ArrowRightIcon,
  CrosshairIcon,
  DepthIcon,
  PlusIcon,
} from "../kit/icons";
import {
  Callout,
  Card,
  Failed,
  Fields,
  Loading,
  NumberField,
  Page,
  Segmented,
  Toggle,
} from "../kit/kit";
import { LayerTable } from "./LayerTable";
import {
  added,
  type Prior,
} from "./layers";
import { invertedCell, useRun } from "./railStates";
import { useRuns } from "../components/runs";
import { bound, plural } from "../kit/numbers";
import { RunPanel, WorkersField } from "../components/RunPanel";
import { modeName, WAVE_TYPE } from "../plots/modes";
import { useStoredByRun, useStoredState } from "../kit/stored";
import { RunSelect, RunsLoading } from "../components/RunSelect";
import { holderEnd, holdSaid, holdTone, useRunHold } from "../components/runHold";
import { useJson } from "../kit/useJson";
import { sameXmid, xmidIndex } from "./picking";
import { WindowsToInvert } from "./WindowsToInvert";
import { fewestIterations } from "./sampling";
import type {
  SchemaCell as Cell,
  SchemaFixedLayers as FixedLayers,
  SchemaFreeLayers as FreeLayers,
  SchemaInversionDefaults as InversionDefaults,
  SchemaLayerPrior as LayerPrior,
  SchemaSampling as Sampling,
} from "../schema";

// Seismic inversion: which picked curves to invert, the layers (chosen by the data within
// bounds, or given in a table), the Vs drop allowed, Vp/Vs and the chains' effort, then the run.
// Its results are read in Visualization.

type Layering = "free" | "fixed";

// A run's modes to invert and its positions, as the page keeps them: every mode, and no window,
// until chosen.
interface Selection {
  modes?: number[];
  positionsM?: number[];
}
const NO_SELECTION: Selection = {};

// The prior of each layering, the one shown, and the chains' effort, as the page keeps them: the
// Vs drop and Vp/Vs the same in both priors, carried across the toggle.
interface InversionSettings {
  layering: Layering;
  freeLayers: FreeLayers;
  fixedLayers: FixedLayers;
  sampling: Sampling;
}

// Kept under a name of its own since the settings are sigpipe's objects (its priors' kind, a
// burn-in left out): the earlier ones are left unread.
const SETTINGS_KEY = "pac.inversion.settings@5";

/** sigpipe's defaults, as the page's settings: the layers found by the data. */
function settingsOf(defaults: InversionDefaults): InversionSettings {
  return {
    layering: "free",
    freeLayers: defaults.free_layers,
    fixedLayers: defaults.fixed_layers,
    sampling: defaults.sampling,
  };
}
const DROP_TIP =
  "Max Vs drop from the layer above\n0 means Vs only increases with depth";
const RATIO_TIP = "Vp over Vs in every layer";

export default function InversionPage() {
  // The run: the address's, shared with the picking page (its window kept for it).
  const [params, update] = useAddress(PROCESSING_PLACE);
  const folder = params.get("run") ?? "";
  // The window is the run's own: another run clears it.
  const setFolder = useCallback((next: string) => update({ run: next, xmid: null }), [update]);
  // Which positions are inverted, and their checks, read again after a run.
  const [runs, setRuns] = useState(0);
  // What holds the run: Invert waits for its end, the run read again then; asked again as the
  // page's own job ends.
  const hold = useRunHold(folder, runs);
  const held = hold !== null;
  // The run's windows, modes and picks by position, read again as a job holds it and
  // after the page's own (one too quick for the hold to see).
  const run = useRun(folder, `${held}:${runs}`);
  const runChoices = useRuns(held);
  const { xmidsM, modeCounts, positionPicks } = run;
  // Each run's modes and positions, kept when the page is left: every mode, to begin with.
  const [selection, setSelection] = useStoredByRun("pac.inversion.selections@2", folder, NO_SELECTION);
  const allModes = modeCounts.map(({ mode }) => mode);
  const selectedModes = selection.modes ?? allModes;
  const chooseWindows = (change: (chosenXmidsM: number[]) => number[]) =>
    setSelection((previous) => ({ ...previous, positionsM: change(previous.positionsM ?? []) }));

  // The settings, kept when the page is left (a field left empty, NaN, kept as it is shown);
  // sigpipe's defaults until one is changed, once they are in.
  const defaultsLoad = useJson<InversionDefaults>(`${API}/inversion/defaults`);
  const defaults = defaultsLoad.data;
  const [kept, setKept] = useStoredState<InversionSettings | null>(SETTINGS_KEY, null);
  const settings = kept ?? (defaults && settingsOf(defaults));
  const setSettings = (change: (settings: InversionSettings) => InversionSettings) =>
    setKept((previous) => {
      const current = previous ?? (defaults && settingsOf(defaults));
      return current && change(current);
    });
  const [workerCount, setWorkerCount] = useStoredState("pac.inversion.workers", 1);
  const layering = settings?.layering ?? "free";
  const free = settings?.freeLayers;
  const fixed = settings?.fixedLayers;
  const sampling = settings?.sampling;
  const prior = layering === "free" ? free : fixed;
  const setLayering = (value: Layering) => setSettings((current) => ({ ...current, layering: value }));
  const setFree = (change: Partial<FreeLayers>) =>
    setSettings((current) => ({ ...current, freeLayers: { ...current.freeLayers, ...change } }));
  const setLayers = (layers: LayerPrior[]) =>
    setSettings((current) => ({ ...current, fixedLayers: { ...current.fixedLayers, layers } }));
  // The Vs drop and Vp/Vs, whichever the layering: set on both priors.
  const setRules = (change: Partial<Prior>) =>
    setSettings((current) => ({
      ...current,
      freeLayers: { ...current.freeLayers, ...change },
      fixedLayers: { ...current.fixedLayers, ...change },
    }));
  const setSampling = (change: Partial<Sampling>) =>
    setSettings((current) => ({ ...current, sampling: { ...current.sampling, ...change } }));
  const [running, setRunning] = useState(false); // the settings frozen while their job runs

  function toggleMode(mode: number) {
    setSelection((previous) => {
      const modes = previous.modes ?? allModes;
      return {
        ...previous,
        modes: modes.includes(mode) ? modes.filter((one) => one !== mode) : [...modes, mode].sort((a, b) => a - b),
      };
    });
  }

  const eligible = xmidsM.filter((xmidM) => {
    const picks = positionPicks.find((one) => sameXmid(one.xmid_m, xmidM));
    return !!picks && picks.modes.some((mode) => selectedModes.includes(mode));
  });
  const selectedXmidsM = eligible.filter((xmidM) => xmidIndex(selection.positionsM ?? [], xmidM) >= 0);
  // Every window's chains share the workers, each on whichever is free (the layers given run a
  // window's chains together, as one): no more workers than chains to run.
  const chainsEach = layering === "free" ? (sampling?.chain_count ?? 0) : 1;
  const chainCount = selectedXmidsM.length * chainsEach;
  // A window's cell: not to invert without a curve of the modes chosen; not inverted yet, its
  // modes picked, or left out at the assistant's picks; the count of its curves to invert written
  // where more than one.
  const cellOf = (xmidM: number, state: Cell | undefined, leftOut: boolean) => {
    const picked = positionPicks.find((one) => sameXmid(one.xmid_m, xmidM))?.modes ?? [];
    return invertedCell(
      xmidM,
      state,
      xmidIndex(eligible, xmidM) >= 0 ? null : "No curve for the chosen modes",
      [picked.map((mode) => modeName(WAVE_TYPE, mode)).join(", "), "Not inverted"],
      picked.filter((mode) => selectedModes.includes(mode)),
      leftOut,
    );
  };

  const config = {
    folder,
    positions_m: selectedXmidsM,
    modes: selectedModes,
    prior:
      layering === "free" && free
        ? {
            ...free,
            // A bound left empty is none: the curves set it.
            min_shear_velocity_m_per_s: bound(free.min_shear_velocity_m_per_s),
            max_shear_velocity_m_per_s: bound(free.max_shear_velocity_m_per_s),
            max_depth_m: bound(free.max_depth_m),
          }
        : fixed,
    sampling,
    workers: workerCount,
  };

  const missing: string[] = hold !== null ? [holderEnd(hold)] : [];
  if (!defaults || !settings) missing.push("the defaults (loading)");
  if (selectedModes.length === 0) missing.push("a mode");
  if (selectedXmidsM.length === 0) missing.push("a window");
  const fixedCount = (fixed?.layers ?? []).reduce(
    (count, layer) =>
      count +
      Number(layer.fixed_shear_velocity_m_per_s != null) +
      Number(layer.fixed_thickness_m != null),
    0,
  );
  if (
    layering === "fixed" &&
    fixed &&
    fixedCount >= 2 * fixed.layers.length - 1
  )
    missing.push("a value left free");

  // Above the highest Vp/Vs sigpipe's forward model is checked at: a sign in the field, its
  // warning on a click.
  const checkedRatio = defaults?.highest_checked_compressional_to_shear_ratio;
  const ratio = prior?.compressional_to_shear_ratio ?? Number.NaN;
  const ratioWarning =
    checkedRatio !== undefined && ratio > checkedRatio
      ? `Above ${checkedRatio}, modes may be misidentified`
      : undefined;
  // The layers' rules, whichever the layering: how far Vs may drop (a fraction, shown in %, to
  // 0.01 %), and Vp/Vs.
  const layerRules = (
    <>
      <NumberField
        label="Vs drop"
        unit="%"
        value={
          Math.round((prior?.max_shear_velocity_drop_fraction ?? Number.NaN) * 10_000) /
          100
        }
        min={0}
        max={100}
        step={5}
        title={DROP_TIP}
        onChange={(value) => setRules({ max_shear_velocity_drop_fraction: value / 100 })}
      />
      <NumberField
        label="Vp/Vs"
        value={ratio}
        // Above √2: a positive Poisson's ratio, as sigpipe's elastic materials.
        gt={Math.SQRT2}
        step={0.01}
        title={RATIO_TIP}
        warning={ratioWarning}
        onChange={(value) => setRules({ compressional_to_shear_ratio: value })}
      />
    </>
  );

  return (
    <Page
      icon={<DepthIcon size={24} />}
      title="Seismic inversion"
      subtitle="Invert dispersion curves into Vs profiles"
      art="inversion"
      actions={
        <RunSelect runs={runChoices} folder={folder} onChange={setFolder} disabled={running} />
      }
    >
      <RunsLoading runs={runChoices} />
      {run.loading && <Loading what="Reading the run…" height={160} />}
      {defaultsLoad.error && <Failed title="Inversion defaults could not be read">{defaultsLoad.error}</Failed>}
      {hold !== null && !running && <Callout tone={holdTone(hold)}>{holdSaid(hold, { choosing: true })}</Callout>}
      {run.error && hold !== "erased" && <Failed title="Windows and picks could not be read">{run.error}</Failed>}
      {run.modes.data && allModes.length === 0 && (
        <Callout tone="warn" title="No curve picked in this run">
          <Link to={`/processing/dispersion-picking?run=${encodeURIComponent(folder)}`}>Pick its curves first.</Link>
        </Callout>
      )}

      {folder && (
        <div className="stack">
          {allModes.length > 0 && (
            <fieldset className="frozen" disabled={running}>
              <WindowsToInvert
                folder={folder}
                stage="inversion"
                version={`${runs}:${held}`}
                hint="Modes and windows to invert."
                xmidsM={xmidsM}
                eligibleXmidsM={eligible}
                chosenXmidsM={selectedXmidsM}
                onChoose={chooseWindows}
                cellOf={cellOf}
              >
                <div className="chips" role="group" aria-label="Modes">
                  {modeCounts.map(({ mode, window_count }) => (
                    <Toggle
                      key={mode}
                      label={
                        <>
                          <CrosshairIcon size={14} />
                          {modeName(WAVE_TYPE, mode)}
                          <small>{plural(window_count, "window")}</small>
                        </>
                      }
                      title={`${modeName(WAVE_TYPE, mode)}\nInvert its curves in ${plural(window_count, "window")}`}
                      checked={selectedModes.includes(mode)}
                      onChange={() => toggleMode(mode)}
                    />
                  ))}
                </div>
              </WindowsToInvert>

              <Card
                step={2}
                title="Layers"
                aside={
                  <span className="layers-aside">
                    {layering === "fixed" && fixed && (
                      <span className="stepper">
                        <b>{fixed.layers.length}</b> layers
                        <button
                          type="button"
                          className="secondary icon"
                          aria-label="Add a layer"
                          data-tip={
                            "Add a layer\nCopies the layer above the half-space"
                          }
                          disabled={!defaults}
                          onClick={() =>
                            defaults &&
                            setLayers(added(fixed.layers, defaults.layer))
                          }
                        >
                          <PlusIcon size={15} />
                        </button>
                      </span>
                    )}
                    <Segmented
                      label="Layers"
                      size="sm"
                      value={layering}
                      onChange={setLayering}
                      options={[
                        {
                          value: "free",
                          label: "By the data",
                          title:
                            "By the data\nThe inversion finds the layers' number, thickness and Vs",
                        },
                        {
                          value: "fixed",
                          label: "Fixed",
                          title: "Fixed\nYou set each layer's range or value",
                        },
                      ]}
                    />
                  </span>
                }
              >
                {layering === "free" && free ? (
                  // Its six fields on one row, as Sampling's under it.
                  <Fields min={130}>
                    <NumberField
                      label="Vs from"
                      unit="m/s"
                      value={free.min_shear_velocity_m_per_s ?? Number.NaN}
                      optional="auto"
                      min={1}
                      step={10}
                      title={
                        "Lowest Vs of any layer\nEmpty means half the slowest pick"
                      }
                      onChange={(value) => setFree({ min_shear_velocity_m_per_s: value })}
                    />
                    <NumberField
                      label="Vs to"
                      unit="m/s"
                      value={free.max_shear_velocity_m_per_s ?? Number.NaN}
                      optional="auto"
                      min={1}
                      gt={free.min_shear_velocity_m_per_s ?? Number.NaN}
                      step={10}
                      title={
                        "Highest Vs of any layer\nEmpty means 3 × the fastest pick"
                      }
                      onChange={(value) => setFree({ max_shear_velocity_m_per_s: value })}
                    />
                    <NumberField
                      label="Deepest interface"
                      unit="m"
                      value={free.max_depth_m ?? Number.NaN}
                      optional="auto"
                      min={0.1}
                      step={0.5}
                      title={
                        "Deepest top of the half-space\nEmpty means half the longest picked wavelength"
                      }
                      onChange={(value) => setFree({ max_depth_m: value })}
                    />
                    <NumberField
                      label="Max layers"
                      value={free.max_layer_count}
                      min={1}
                      max={20}
                      step={1}
                      whole
                      title="Half-space included"
                      onChange={(value) => setFree({ max_layer_count: value })}
                    />
                    {layerRules}
                  </Fields>
                ) : layering === "fixed" && fixed ? (
                  <>
                    <LayerTable layers={fixed.layers} onChange={setLayers} />
                    <div className="layers-rules">
                      <Fields>{layerRules}</Fields>
                    </div>
                  </>
                ) : null}
              </Card>

              <Card
                step={3}
                title="Sampling"
                hint="Length and number of the chains."
              >
                {sampling && (
                  <Fields min={130}>
                    <NumberField
                      label="Iterations"
                      title="Per chain, burn-in included"
                      value={sampling.iteration_count}
                      // A model kept at least, after the burn-in.
                      min={defaults ? fewestIterations(sampling.burn_in_count ?? null, defaults) : undefined}
                      step={100}
                      whole
                      onChange={(value) =>
                        setSampling({ iteration_count: value })
                      }
                    />
                    <NumberField
                      label="Burn-in"
                      title={"Dropped at each chain's start\nEmpty means a quarter of the iterations"}
                      optional="a quarter"
                      value={sampling.burn_in_count ?? Number.NaN}
                      min={1}
                      // A model kept at least, after it.
                      max={sampling.iteration_count - (defaults?.iterations_per_kept_model ?? 0)}
                      step={100}
                      whole
                      onChange={(value) => setSampling({ burn_in_count: bound(value) })}
                    />
                    <NumberField
                      label="Chains"
                      value={sampling.chain_count}
                      // Two at least: one chain's halves agree where two chains would settle apart.
                      min={2}
                      step={1}
                      whole
                      title="Compared to check convergence"
                      onChange={(value) => setSampling({ chain_count: value })}
                    />
                  </Fields>
                )}
              </Card>
            </fieldset>
          )}

          {/* Whenever a run is chosen: its job found back on the page, the run it inverts shown. */}
          <RunPanel
            onRunning={setRunning}
            onFound={(job) => {
              if (job.target !== folder) setFolder(job.target);
            }}
            config={config}
            kind="inversion"
            target={folder}
            missing={missing}
            onDone={() => setRuns((previousCount) => previousCount + 1)}
            summary={
              <>
                <span>
                  <b>{plural(selectedXmidsM.length, "window")}</b> to invert
                </span>
                <WorkersField
                  workers={workerCount}
                  setWorkers={setWorkerCount}
                  most={chainCount || undefined}
                  tip="Chains run in parallel"
                />
              </>
            }
            after={() => (
              <span className="run-next">
                <Link
                  to={`/processing/visualization?run=${encodeURIComponent(folder)}&tab=inversion`}
                >
                  See the models <ArrowRightIcon size={13} />
                </Link>
              </span>
            )}
          />
        </div>
      )}
    </Page>
  );
}
