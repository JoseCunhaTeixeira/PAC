import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { API } from "./api";
import {
  ArrowRightIcon,
  CrosshairIcon,
  DepthIcon,
  PlusIcon,
} from "./components/icons";
import {
  Callout,
  Card,
  Fields,
  NumberField,
  Page,
  Segmented,
} from "./components/kit";
import { WorkersField } from "./components/computing";
import { LayerTable } from "./components/LayerTable";
import {
  added,
  type Layers,
  type ThicknessLayer,
  type VsLayer,
} from "./components/layers";
import {
  PositionRail,
  RailLegend,
  type RailCell,
} from "./components/PositionRail";
import {
  INVERTED_TONES,
  judged,
  OTHER_TONES,
  railItems,
  useReceivers,
  useStageStates,
  xmidKey,
} from "./components/railStates";
import { num } from "./components/viz/format";
import { RunPanel } from "./components/RunPanel";
import { runningJob } from "./components/jobs";
import { modeName, WAVE_TYPE, type ModeCount } from "./components/modes";
import { readStored, useStoredState, writeStored } from "./components/stored";
import { RunSelect } from "./components/RunSelect";
import { useRunFromAddress } from "./components/runAddress";

// Seismic inversion: which picked curves to invert, the layers (chosen by the data within
// bounds, or given in a table), the Vs drop allowed and the chains' effort, then the run. Its
// results are read in Visualization.

type Layering = "free" | "fixed";

// When the data choose the layers: each bound left out (null) comes from the curves.
interface FreeLayers {
  vs_min: number | null;
  vs_max: number | null;
  depth_max: number | null;
  max_layers: number;
}

// sigpipe's inversion parameters (GET /inversion/defaults): the form's starting values, and
// those of a layer it adds.
interface InversionParameters {
  layering?: Layering; // older backends: the layers given
  free?: FreeLayers;
  n_layers: number;
  vs_layers: VsLayer[];
  thickness_layers: ThicknessLayer[];
  max_vs_drop?: number;
  compressional_to_shear_ratio: number;
  n_iterations: number;
  n_burnin_iterations: number;
  n_chains: number;
}

interface InversionDefaults {
  parameters: InversionParameters;
  // The highest Vp/Vs sigpipe's forward model is checked at: above it, the field warns.
  highest_checked_compressional_to_shear_ratio: number;
  vs_layer: VsLayer;
  thickness_layer: ThicknessLayer;
  half_space_layer?: VsLayer; // older backends: the layers'
}

// A value, or how to change the previous one.
type Update<T> = T | ((previous: T) => T);

// A run's modes to invert and its positions, as the page keeps them.
interface Selection {
  modes?: number[];
  positions?: number[];
}

// The parameters, as the page keeps them.
interface InversionSettings {
  layering: Layering;
  free: FreeLayers;
  maxVsDrop: number; // %
  compressionalToShearRatio: number;
  nLayers: number;
  vsLayers: VsLayer[];
  thicknessLayers: ThicknessLayer[];
  nIterations: number;
  nBurninIterations: number;
  nChains: number;
}

// Kept under a name of its own since the layers can be chosen by the data: the earlier
// settings' table is taken over, their effort (an older sampler's) is not.
const SETTINGS_KEY = "pac.inversion.settings.2";
const DROP_TIP =
  "How much slower a layer may be than the one above\n0: Vs only increases with depth";
const RATIO_TIP = "Vp over Vs in every layer";
const EARLIER_KEY = "pac.inversion.settings";
// sigpipe keeps a model every SAVE_EVERY iterations after the burn-in.
const SAVE_EVERY = 150;
const FREE: FreeLayers = {
  vs_min: null,
  vs_max: null,
  depth_max: null,
  max_layers: 8,
};

// A bound left empty (NaN in the form) is sent as none: the curves set it.
const bound = (value: number | null) =>
  value !== null && Number.isFinite(value) ? value : null;

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.detail ?? `HTTP ${res.status}`);
  }
  return res.json();
}

export default function InversionPage() {
  // The run, kept when the page is left.
  const [folder, setFolder] = useStoredState("pac.inversion.folder", "");
  // A run named in the address, as the assistant's answers link it.
  useRunFromAddress(setFolder);
  // Back on the page while its job runs: its run, so that its run bar shows the job.
  useEffect(() => {
    let cancelled = false;
    runningJob("inversion").then((job) => {
      if (!cancelled && job) setFolder(job.target);
    });
    return () => {
      cancelled = true;
    };
  }, [setFolder]);
  const [xmids, setXmids] = useState<number[]>([]);
  const [modeCounts, setModeCounts] = useState<ModeCount[]>([]);
  const [positionPicks, setPositionPicks] = useState<
    { xmid: number; modes: number[] }[]
  >([]);
  // Each run's modes and positions, kept when the page is left: every mode, to begin with.
  const [selections, setSelections] = useStoredState<Record<string, Selection>>(
    "pac.inversion.selections",
    {},
  );
  const allModes = modeCounts.map(({ mode }) => mode);
  const selectedModes = selections[folder]?.modes ?? allModes;
  const selectedPositions: Record<number, boolean> = Object.fromEntries(
    (selections[folder]?.positions ?? []).map((xmid) => [xmid, true]),
  );
  const setSelectedModes = (update: Update<number[]>) =>
    setSelections((all) => {
      const previous = all[folder]?.modes ?? allModes;
      return {
        ...all,
        [folder]: {
          ...all[folder],
          modes: typeof update === "function" ? update(previous) : update,
        },
      };
    });
  const setSelectedPositions = (update: Update<Record<number, boolean>>) =>
    setSelections((all) => {
      const previous = Object.fromEntries(
        (all[folder]?.positions ?? []).map((xmid) => [xmid, true]),
      );
      const next = typeof update === "function" ? update(previous) : update;
      const positions = Object.keys(next)
        .map(Number)
        .filter((xmid) => next[xmid]);
      return { ...all, [folder]: { ...all[folder], positions } };
    });

  // The parameters, kept as one when the page is left; sigpipe's defaults when none were.
  const kept =
    readStored<InversionSettings>(SETTINGS_KEY) ??
    (readStored<InversionSettings>(EARLIER_KEY)
      ? {
          ...readStored<InversionSettings>(EARLIER_KEY)!,
          layering: undefined,
          nIterations: undefined,
          nBurninIterations: undefined,
          nChains: undefined,
        }
      : undefined);
  const [defaults, setDefaults] = useState<InversionDefaults | null>(null);
  const [layering, setLayering] = useState<Layering>(kept?.layering ?? "free");
  const [free, setFree] = useState<FreeLayers>(kept?.free ?? FREE);
  const [maxVsDrop, setMaxVsDrop] = useState(kept?.maxVsDrop ?? 20);
  // sigpipe's once its defaults are in, unless kept.
  const [compressionalToShearRatio, setCompressionalToShearRatio] = useState(
    kept?.compressionalToShearRatio ?? Number.NaN,
  );
  const [nLayers, setNLayers] = useState(kept?.nLayers ?? 0);
  const [vsLayers, setVsLayers] = useState<VsLayer[]>(kept?.vsLayers ?? []);
  const [thicknessLayers, setThicknessLayers] = useState<ThicknessLayer[]>(
    kept?.thicknessLayers ?? [],
  );
  const [nIterations, setNIterations] = useState(kept?.nIterations ?? 0);
  const [nBurninIterations, setNBurninIterations] = useState(
    kept?.nBurninIterations ?? 0,
  );
  const [nChains, setNChains] = useState(kept?.nChains ?? 0);
  const [nWorkers, setNWorkers] = useStoredState("pac.inversion.workers", 1);
  useEffect(() => {
    // Once the defaults are in (0 before): a field left empty (NaN) is kept, as it is shown.
    if (nLayers > 0 && nIterations !== 0) {
      writeStored(SETTINGS_KEY, {
        layering,
        free,
        maxVsDrop,
        compressionalToShearRatio,
        nLayers,
        vsLayers,
        thicknessLayers,
        nIterations,
        nBurninIterations,
        nChains,
      });
    }
  }, [
    layering,
    free,
    maxVsDrop,
    compressionalToShearRatio,
    nLayers,
    vsLayers,
    thicknessLayers,
    nIterations,
    nBurninIterations,
    nChains,
  ]);
  const [running, setRunning] = useState(false); // the settings frozen while their job runs

  const [error, setError] = useState<string | null>(null);
  const [loadingModes, setLoadingModes] = useState(true);
  // Which positions are inverted, and their checks, as Visualization shows them; again after a run.
  const [runs, setRuns] = useState(0);
  const { states, loading: statesLoading, legend } = useStageStates(
    folder,
    "inversion",
    runs,
  );
  // The line's receivers: a window's cell is their spacing wide, whatever the step.
  const { receivers, loading: receiversLoading } = useReceivers(folder);
  const nCpus = navigator.hardwareConcurrency || 1;

  useEffect(() => {
    fetch(`${API}/inversion/defaults`)
      .then((res) => json<InversionDefaults>(res))
      .then((data) => {
        const parameters = data.parameters;
        setDefaults(data);
        const stored = readStored<InversionSettings>(SETTINGS_KEY);
        // Kept before Vp/Vs was a setting: sigpipe's, the one their runs ran with.
        if (!Number.isFinite(stored?.compressionalToShearRatio))
          setCompressionalToShearRatio(parameters.compressional_to_shear_ratio);
        if (stored !== undefined) return; // the page's own, kept
        if (parameters.free) setFree(parameters.free);
        if (parameters.max_vs_drop !== undefined)
          setMaxVsDrop(Math.round(parameters.max_vs_drop * 100));
        setNIterations(parameters.n_iterations);
        setNBurninIterations(parameters.n_burnin_iterations);
        setNChains(parameters.n_chains);
        if (readStored(EARLIER_KEY) !== undefined) return; // the earlier table, kept
        setNLayers(parameters.n_layers);
        setVsLayers(parameters.vs_layers);
        setThicknessLayers(parameters.thickness_layers);
      })
      .catch((err) =>
        setError(err instanceof Error ? err.message : String(err)),
      );
  }, []);

  const refresh = useCallback((folderName: string) => {
    Promise.resolve().then(() => setLoadingModes(true));
    fetch(`${API}/xmids/${encodeURIComponent(folderName)}`)
      .then((res) => json<number[]>(res))
      .then(setXmids)
      .catch((err) =>
        setError(err instanceof Error ? err.message : String(err)),
      );
    fetch(`${API}/dispersion_image_modes/${encodeURIComponent(folderName)}`)
      .then((res) => json<ModeCount[]>(res))
      .then(setModeCounts)
      .catch((err) =>
        setError(err instanceof Error ? err.message : String(err)),
      )
      .finally(() => setLoadingModes(false));
    fetch(
      `${API}/dispersion_picks_by_position/${encodeURIComponent(folderName)}`,
    )
      .then((res) => json<{ xmid: number; modes: number[] }[]>(res))
      .then(setPositionPicks)
      .catch((err) =>
        setError(err instanceof Error ? err.message : String(err)),
      );
  }, []);

  useEffect(() => {
    Promise.resolve().then(() => {
      setXmids([]);
      setModeCounts([]);
      setPositionPicks([]);
      setError(null);
    });
    if (folder) refresh(folder);
  }, [folder, refresh]);

  // The layers, as the table edits them.
  const layers: Layers = { vs: vsLayers, thickness: thicknessLayers };
  function setLayers(next: Layers) {
    setNLayers(next.vs.length);
    setVsLayers(next.vs);
    setThicknessLayers(next.thickness);
  }

  function toggleMode(mode: number) {
    setSelectedModes((prev) =>
      prev.includes(mode)
        ? prev.filter((one) => one !== mode)
        : [...prev, mode].sort((a, b) => a - b),
    );
  }

  const eligible = xmids.filter((xmid) => {
    const picks = positionPicks.find((one) => one.xmid === xmid);
    return !!picks && picks.modes.some((mode) => selectedModes.includes(mode));
  });
  const selectedXmids = eligible.filter((xmid) => selectedPositions[xmid]);
  // Every window's chains share the workers, each on whichever is free (the layers given run a
  // window's chains together, as one): no more workers than chains to run.
  const chainsEach = layering === "free" ? nChains : 1;
  const maxWorkers =
    selectedXmids.length > 0 && chainsEach > 0
      ? Math.min(nCpus, selectedXmids.length * chainsEach)
      : nCpus;
  // Fewer chains than workers: as many workers, for good (more chains later do not raise them).
  if (nWorkers > maxWorkers) setNWorkers(maxWorkers);
  const cells: RailCell[] = xmids.map((xmid) => {
    const picks = positionPicks.find((one) => one.xmid === xmid);
    const can = eligible.includes(xmid);
    const state = states.get(xmidKey(xmid));
    const measured = judged(state);
    const lines = !can
      ? [`xmid ${num(xmid, 4)} m`, "No curve of the modes chosen"]
      : state && measured
        ? state.hover
        : [
            `xmid ${num(xmid, 4)} m`,
            picks?.modes.map((mode) => modeName(WAVE_TYPE, mode)).join(", ") ?? "",
            "Not inverted",
          ];
    return {
      xmid,
      tone: !can ? "off" : (measured ?? "none"),
      title: lines.join("\n"),
    };
  });
  const tones = new Set(cells.map((cell) => cell.tone));

  const config = {
    folder,
    positions: selectedXmids,
    modes: selectedModes,
    parameters: {
      layering,
      ...(layering === "free"
        ? {
            free: {
              vs_min: bound(free.vs_min),
              vs_max: bound(free.vs_max),
              depth_max: bound(free.depth_max),
              max_layers: free.max_layers,
            },
          }
        : {
            n_layers: nLayers,
            // A value fixed only when one is.
            vs_layers: vsLayers.map(({ vs_fixed, ...rest }) =>
              vs_fixed == null ? rest : { ...rest, vs_fixed },
            ),
            thickness_layers: thicknessLayers.map(
              ({ thickness_fixed, ...rest }) =>
                thickness_fixed == null ? rest : { ...rest, thickness_fixed },
            ),
          }),
      max_vs_drop: maxVsDrop / 100,
      compressional_to_shear_ratio: compressionalToShearRatio,
      n_iterations: nIterations,
      n_burnin_iterations: nBurninIterations,
      n_chains: nChains,
    },
    n_workers: nWorkers,
  };

  const missing: string[] = [];
  if (!defaults) missing.push("the defaults (loading)");
  if (selectedModes.length === 0) missing.push("a mode");
  if (selectedXmids.length === 0) missing.push("a window");
  const fixedCount =
    vsLayers.filter((layer) => layer.vs_fixed != null).length +
    thicknessLayers.filter((layer) => layer.thickness_fixed != null).length;
  if (layering === "fixed" && nLayers > 0 && fixedCount >= 2 * nLayers - 1)
    missing.push("a value left free");

  // Above the highest Vp/Vs sigpipe's forward model is checked at: a sign in the field, its
  // warning on a click.
  const checkedRatio = defaults?.highest_checked_compressional_to_shear_ratio;
  const ratioWarning =
    checkedRatio !== undefined && compressionalToShearRatio > checkedRatio
      ? `Above ${checkedRatio}, modes may be misidentified`
      : undefined;
  // The layers' rules, whichever the layering: how far Vs may drop, and Vp/Vs.
  const layerRules = (
    <>
      <NumberField
        label="Vs drop"
        unit="%"
        value={maxVsDrop}
        min={0}
        max={100}
        step={5}
        title={DROP_TIP}
        onChange={setMaxVsDrop}
      />
      <NumberField
        label="Vp/Vs"
        value={compressionalToShearRatio}
        // Above √2: a positive Poisson's ratio, as sigpipe's elastic materials.
        gt={Math.SQRT2}
        step={0.01}
        title={RATIO_TIP}
        warning={ratioWarning}
        onChange={setCompressionalToShearRatio}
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
        <RunSelect folder={folder} onChange={setFolder} disabled={running} />
      }
    >
      {error && <Callout tone="error">{error}</Callout>}
      {folder && !loadingModes && allModes.length === 0 && (
        <Callout tone="warn" title="No curve picked in this run">
          <Link to="/dispersion_picking">Pick its curves first.</Link>
        </Callout>
      )}

      {folder && allModes.length > 0 && (
        <div className="stack">
          <fieldset className="frozen" disabled={running}>
            <Card
              step={1}
              title="Curves to invert"
              hint="Modes and windows to invert."
              aside={
                <RailLegend
                  groups={[
                    { title: "Inverted", items: railItems(INVERTED_TONES, tones, legend) },
                    { items: railItems(OTHER_TONES, tones, legend) },
                  ].filter((group) => group.items.length > 0)}
                />
              }
            >
              <div className="chips" role="group" aria-label="Modes">
                {modeCounts.map(({ mode, window_count }) => (
                  <label
                    key={mode}
                    className={`chip${selectedModes.includes(mode) ? " on" : ""}`}
                  >
                    <input
                      type="checkbox"
                      checked={selectedModes.includes(mode)}
                      onChange={() => toggleMode(mode)}
                    />
                    <CrosshairIcon size={14} />
                    {modeName(WAVE_TYPE, mode)}
                    <small>{window_count} windows</small>
                  </label>
                ))}
              </div>
              <div className="rail-head">
                <span className="muted">
                  <b>{selectedXmids.length}</b> of {eligible.length} windows
                </span>
                <span className="rail-actions">
                  <button
                    type="button"
                    className="ghost"
                    onClick={() =>
                      setSelectedPositions(
                        Object.fromEntries(
                          eligible.map((xmid) => [xmid, true]),
                        ),
                      )
                    }
                  >
                    All
                  </button>
                  <button
                    type="button"
                    className="ghost"
                    onClick={() => setSelectedPositions({})}
                  >
                    None
                  </button>
                </span>
              </div>
              {!statesLoading && !receiversLoading && (
                <PositionRail
                  cells={cells}
                  receivers={receivers}
                  isActive={(xmid) =>
                    !!selectedPositions[xmid] && eligible.includes(xmid)
                  }
                  onPaint={(xmid, on) =>
                    setSelectedPositions((prev) => ({ ...prev, [xmid]: on }))
                  }
                />
              )}
            </Card>

            <Card
              step={2}
              title="Layers"
              aside={
                <span className="layers-aside">
                  {layering === "fixed" && (
                    <span className="stepper">
                      <b>{nLayers}</b> layers
                      <button
                        type="button"
                        className="secondary icon"
                        aria-label="Add a layer"
                        data-tip={
                          "Add a layer\nA copy of the one above the half-space"
                        }
                        disabled={!defaults || vsLayers.length === 0}
                        onClick={() =>
                          defaults &&
                          setLayers(
                            added(layers, {
                              vs: defaults.vs_layer,
                              thickness: defaults.thickness_layer,
                            }),
                          )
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
                          "By the data\nThe inversion finds how many layers, their thickness and Vs",
                      },
                      {
                        value: "fixed",
                        label: "Fixed",
                        title: "Fixed\nYou set the layers: each one's range or value",
                      },
                    ]}
                  />
                </span>
              }
            >
              {layering === "free" ? (
                // Its six fields on one row, as Sampling's under it.
                <Fields min={130}>
                  <NumberField
                    label="Vs from"
                    unit="m/s"
                    value={free.vs_min ?? Number.NaN}
                    optional="auto"
                    min={1}
                    step={10}
                    title={
                      "Lowest Vs of any layer\nEmpty: half the slowest pick"
                    }
                    onChange={(value) => setFree({ ...free, vs_min: value })}
                  />
                  <NumberField
                    label="Vs to"
                    unit="m/s"
                    value={free.vs_max ?? Number.NaN}
                    optional="auto"
                    min={1}
                    gt={free.vs_min ?? Number.NaN}
                    step={10}
                    title={
                      "Highest Vs of any layer\nEmpty: 3 × the fastest pick"
                    }
                    onChange={(value) => setFree({ ...free, vs_max: value })}
                  />
                  <NumberField
                    label="Deepest interface"
                    unit="m"
                    value={free.depth_max ?? Number.NaN}
                    optional="auto"
                    min={0.1}
                    step={0.5}
                    title={
                      "Deepest top of the half-space\nEmpty: half the longest wavelength picked"
                    }
                    onChange={(value) =>
                      setFree({ ...free, depth_max: value })
                    }
                  />
                  <NumberField
                    label="Max layers"
                    value={free.max_layers}
                    min={1}
                    max={20}
                    step={1}
                    title="Half-space included"
                    onChange={(value) =>
                      setFree({ ...free, max_layers: Math.round(value) })
                    }
                  />
                  {layerRules}
                </Fields>
              ) : (
                <>
                  <LayerTable layers={layers} onChange={setLayers} />
                  <div className="layers-rules">
                    <Fields>{layerRules}</Fields>
                  </div>
                </>
              )}
            </Card>

            <Card
              step={3}
              title="Sampling"
              hint="The Markov chains' length and number."
            >
              <Fields min={130}>
                <NumberField
                  label="Iterations"
                  title="Per chain, burn-in included"
                  value={nIterations}
                  min={1}
                  step={100}
                  onChange={setNIterations}
                />
                <NumberField
                  label="Burn-in"
                  title="Dropped at each chain's start"
                  value={nBurninIterations}
                  min={1}
                  // A model kept at least, after it.
                  max={nIterations - SAVE_EVERY}
                  step={100}
                  onChange={setNBurninIterations}
                />
                <NumberField
                  label="Chains"
                  value={nChains}
                  // Two at least: one chain's halves agree where two chains would settle apart.
                  min={2}
                  step={1}
                  title="Compared to check convergence"
                  onChange={setNChains}
                />
              </Fields>
            </Card>
          </fieldset>

          <RunPanel
            onRunning={setRunning}
            config={config}
            runUrl="/inversion/run"
            itemLabel="windows"
            itemLabelSingular="window"
            label="Invert"
            missing={missing}
            onDone={() => setRuns((n) => n + 1)}
            summary={
              <>
                <span>
                  <b>{selectedXmids.length}</b>{" "}
                  {selectedXmids.length === 1 ? "window" : "windows"} to
                  invert
                </span>
                <WorkersField
                  workers={nWorkers}
                  setWorkers={setNWorkers}
                  maxWorkers={maxWorkers}
                  tip="Chains run in parallel, across the windows"
                />
              </>
            }
            after={() => (
              <span className="run-next">
                <Link
                  to={`/visualization?run=${encodeURIComponent(folder)}&tab=inversion`}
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
