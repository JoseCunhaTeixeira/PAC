import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { API } from "./api";
import { ArrowRightIcon, CpuIcon, OutcropIcon } from "./components/icons";
import {
  Callout,
  Card,
  Page,
  SelectField,
} from "./components/kit";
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
import { num, range } from "./components/viz/format";
import { WorkersField } from "./components/computing";
import { RunPanel } from "./components/RunPanel";
import { runningJob } from "./components/jobs";
import { useStoredState } from "./components/stored";
import { RunSelect } from "./components/RunSelect";
import { modeName, WAVE_TYPE } from "./components/modes";

// Petrophysical inversion: the fundamental mode's curves, a Silex model (sigpipe's, or a site's
// own, imported), then the run. Its results are read in Visualization.

/** sigpipe's SilexCard: what a Silex model was trained on (the fields the page shows). */
interface SilexCard {
  name: string;
  min_frequency_hz: number;
  max_frequency_hz: number;
  min_velocity_m_per_s: number;
  max_velocity_m_per_s: number;
}

/** A Silex model to invert with: where it comes from, and its card, which names it. */
interface SilexModel {
  source: "bundled" | "imported";
  card: SilexCard;
}

// A value, or how to change the previous one.
type Update<T> = T | ((previous: T) => T);

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.detail ?? `HTTP ${res.status}`);
  }
  return res.json();
}

export default function PetroInversionPage() {
  // The run, kept when the page is left.
  const [folder, setFolder] = useStoredState("pac.petro.folder", "");
  // Back on the page while its job runs: its run, so that its run bar shows the job.
  useEffect(() => {
    let cancelled = false;
    runningJob("petro_inversion").then((job) => {
      if (!cancelled && job) setFolder(job.target);
    });
    return () => {
      cancelled = true;
    };
  }, [setFolder]);
  const [xmidsM, setXmidsM] = useState<number[]>([]);
  const [positionPicks, setPositionPicks] = useState<
    { xmid_m: number; modes: number[] }[]
  >([]);
  // Each run's positions, the model and the workers, kept when the page is left.
  const [selections, setSelections] = useStoredState<Record<string, number[]>>(
    "pac.petro.selections",
    {},
  );
  const selectedPositions: Record<number, boolean> = Object.fromEntries(
    (selections[folder] ?? []).map((xmidM) => [xmidM, true]),
  );
  const setSelectedPositions = (update: Update<Record<number, boolean>>) =>
    setSelections((all) => {
      const previous = Object.fromEntries(
        (all[folder] ?? []).map((xmidM) => [xmidM, true]),
      );
      const next = typeof update === "function" ? update(previous) : update;
      return {
        ...all,
        [folder]: Object.keys(next)
          .map(Number)
          .filter((xmidM) => next[xmidM]),
      };
    });
  const [models, setModels] = useState<SilexModel[]>([]);
  const [modelName, setModelName] = useStoredState("pac.petro.model", "");
  // A site's model on its way in: its zip chosen, sent, checked; what the check refused of it.
  const modelFile = useRef<HTMLInputElement>(null);
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [workerCount, setWorkerCount] = useStoredState("pac.petro.workers", 1);
  const [running, setRunning] = useState(false); // the settings frozen while their job runs
  const [error, setError] = useState<string | null>(null);
  // Which positions are inverted, and their checks, as Visualization shows them; again after a run.
  const [runs, setRuns] = useState(0);
  const { states, loading: statesLoading, legend } = useStageStates(
    folder,
    "petro",
    runs,
  );
  // The line's receivers: a window's cell is their spacing wide, whatever the step.
  const { receiverPositionsM, loading: receiversLoading } = useReceivers(folder);
  // Starts true so the first render after picking a folder doesn't flash
  // "No picked dispersion data found" before the effect below runs.
  const [loadingPicks, setLoadingPicks] = useState(true);
  const cpuCount = navigator.hardwareConcurrency || 1;

  useEffect(() => {
    fetch(`${API}/petro/models`)
      .then((res) => json<SilexModel[]>(res))
      .then((data) => {
        setModels(data);
        // The model kept from before while it is still listed, else the only one there is.
        setModelName((current) =>
          data.some((model) => model.card.name === current)
            ? current
            : data.length === 1
              ? data[0].card.name
              : "",
        );
      })
      .catch((err) =>
        setError(err instanceof Error ? err.message : String(err)),
      );
  }, [setModelName]);

  // Sends the zip of a model's folder: sigpipe checks it, PAC keeps it and lists it, and it is
  // the model chosen; or the check says what is wrong with it.
  const importModel = (zip: File) => {
    setImporting(true);
    setImportError(null);
    fetch(`${API}/petro/models`, {
      method: "POST",
      headers: { "Content-Type": "application/zip" },
      body: zip,
    })
      .then((res) => json<SilexModel>(res))
      .then((model) => {
        setModels((current) => [...current, model]);
        setModelName(model.card.name);
      })
      .catch((err) =>
        setImportError(err instanceof Error ? err.message : String(err)),
      )
      .finally(() => setImporting(false));
  };

  const refresh = useCallback((folderName: string) => {
    Promise.resolve().then(() => setLoadingPicks(true));
    fetch(`${API}/xmids/${encodeURIComponent(folderName)}`)
      .then((res) => json<number[]>(res))
      .then(setXmidsM)
      .catch((err) =>
        setError(err instanceof Error ? err.message : String(err)),
      );
    fetch(
      `${API}/dispersion_picks_by_position/${encodeURIComponent(folderName)}`,
    )
      .then((res) => json<{ xmid_m: number; modes: number[] }[]>(res))
      .then(setPositionPicks)
      .catch((err) =>
        setError(err instanceof Error ? err.message : String(err)),
      )
      .finally(() => setLoadingPicks(false));
  }, []);

  useEffect(() => {
    Promise.resolve().then(() => {
      setXmidsM([]);
      setPositionPicks([]);
      setError(null);
    });
    if (folder) refresh(folder);
  }, [folder, refresh]);

  const eligible = xmidsM.filter((xmidM) => {
    const picks = positionPicks.find((one) => one.xmid_m === xmidM);
    return !!picks && picks.modes.includes(0);
  });
  const selectedXmidsM = eligible.filter((xmidM) => selectedPositions[xmidM]);
  const maxWorkers =
    selectedXmidsM.length > 0 ? Math.min(cpuCount, selectedXmidsM.length) : cpuCount;
  // Fewer positions than workers: as many workers, for good (more positions later do not raise
  // them).
  if (workerCount > maxWorkers) setWorkerCount(maxWorkers);
  const cells: RailCell[] = xmidsM.map((xmidM) => {
    const can = eligible.includes(xmidM);
    const state = states.get(xmidKey(xmidM));
    const measured = judged(state);
    const lines = !can
      ? [`xmid ${num(xmidM, 4)} m`, "No fundamental mode picked"]
      : state && measured
        ? state.hover
        : [
            `xmid ${num(xmidM, 4)} m`,
            ...(state?.hover.slice(1) ?? ["Not inverted"]),
          ];
    return {
      xmidM,
      tone: !can ? "off" : (measured ?? "none"),
      title: lines.join("\n"),
    };
  });
  const tones = new Set(cells.map((cell) => cell.tone));

  const config = {
    folder,
    positions_m: selectedXmidsM,
    model_name: modelName,
    workers: workerCount,
  };
  const chosenModel = models.find((model) => model.card.name === modelName);
  const missing: string[] = [];
  if (!modelName) missing.push("a Silex model");
  if (selectedXmidsM.length === 0) missing.push("a window");

  return (
    <Page
      icon={<OutcropIcon size={24} />}
      title="Petrophysical inversion"
      subtitle="Invert the fundamental mode into soil types"
      art="petro"
      actions={
        <RunSelect folder={folder} onChange={setFolder} disabled={running} />
      }
    >
      {error && <Callout tone="error">{error}</Callout>}
      {folder && !loadingPicks && eligible.length === 0 && (
        <Callout tone="warn" title="No fundamental mode picked in this run">
          <Link to="/dispersion_picking">Pick {modeName(WAVE_TYPE, 0)} first.</Link>
        </Callout>
      )}

      {folder && eligible.length > 0 && (
        <div className="stack">
          <fieldset className="frozen" disabled={running}>
            <Card
              step={1}
              title="Curves to invert"
              hint={`Fundamental-mode curves (${modeName(WAVE_TYPE, 0)}) only.`}
              aside={
                <RailLegend
                  groups={[
                    { title: "Inverted", items: railItems(INVERTED_TONES, tones, legend) },
                    { items: railItems(OTHER_TONES, tones, legend) },
                  ].filter((group) => group.items.length > 0)}
                />
              }
            >
              <div className="rail-head" style={{ marginTop: 0 }}>
                <span className="muted">
                  <b>{selectedXmidsM.length}</b> of {eligible.length} windows
                </span>
                <span className="rail-actions">
                  <button
                    type="button"
                    className="ghost"
                    onClick={() =>
                      setSelectedPositions(
                        Object.fromEntries(
                          eligible.map((xmidM) => [xmidM, true]),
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
                  receiverPositionsM={receiverPositionsM}
                  isActive={(xmidM) =>
                    !!selectedPositions[xmidM] && eligible.includes(xmidM)
                  }
                  onPaint={(xmidM, on) =>
                    setSelectedPositions((prev) => ({ ...prev, [xmidM]: on }))
                  }
                />
              )}
            </Card>

            <Card
              step={2}
              title="Silex model"
              hint="The deep-learning model: sigpipe's, or your site's own, imported as a zip of its folder (network.keras, card.json and vocabulary.json)."
            >
              <div className="field-with-action">
                {models.length === 0 ? (
                  <Callout tone="warn">No Silex model found.</Callout>
                ) : (
                  <div style={{ maxWidth: 360, flex: 1 }}>
                    <SelectField
                      value={modelName}
                      onChange={setModelName}
                      icon={<CpuIcon size={15} />}
                      hint="Each model is trained for one site: every new site needs its own training and model."
                    >
                      <option value="">Choose a model…</option>
                      {models.map(({ card }) => (
                        <option key={card.name} value={card.name}>
                          {card.name}
                        </option>
                      ))}
                    </SelectField>
                  </div>
                )}
                <button
                  type="button"
                  className="secondary"
                  disabled={importing}
                  data-tip={"A site's own Silex model\nThe zip of its folder: network.keras, card.json and vocabulary.json\nsigpipe checks it; PAC keeps it with its data, under its card's name"}
                  onClick={() => modelFile.current?.click()}
                >
                  {importing ? "Importing…" : "Import a model"}
                </button>
                <input
                  ref={modelFile}
                  type="file"
                  accept=".zip,application/zip"
                  hidden
                  onChange={(event) => {
                    const zip = event.target.files?.[0];
                    // The same file chosen again is a change too.
                    event.target.value = "";
                    if (zip) importModel(zip);
                  }}
                />
              </div>
              {chosenModel && (
                <p className="muted">
                  Trained on {range([chosenModel.card.min_frequency_hz, chosenModel.card.max_frequency_hz], "Hz")} ·{" "}
                  {range([chosenModel.card.min_velocity_m_per_s, chosenModel.card.max_velocity_m_per_s], "m/s")}
                  {chosenModel.source === "imported" && " · imported"}
                </p>
              )}
              {importError && (
                <Callout tone="error" title="This model was not imported">
                  <span style={{ whiteSpace: "pre-line" }}>{importError}</span>
                </Callout>
              )}
            </Card>
          </fieldset>

          <RunPanel
            onRunning={setRunning}
            config={config}
            runUrl="/petro_inversion/run"
            itemLabel="windows"
            itemLabelSingular="window"
            label="Invert"
            missing={missing}
            onDone={() => setRuns((previousCount) => previousCount + 1)}
            summary={
              <>
                <span>
                  <b>{selectedXmidsM.length}</b>{" "}
                  {selectedXmidsM.length === 1 ? "window" : "windows"} to
                  invert
                </span>
                <WorkersField
                  workers={workerCount}
                  setWorkers={setWorkerCount}
                  maxWorkers={maxWorkers}
                  tip="Windows inverted in parallel"
                />
              </>
            }
            after={() => (
              <span className="run-next">
                <Link
                  to={`/visualization?run=${encodeURIComponent(folder)}&tab=petro`}
                >
                  See the sections <ArrowRightIcon size={13} />
                </Link>
              </span>
            )}
          />
        </div>
      )}
    </Page>
  );
}
