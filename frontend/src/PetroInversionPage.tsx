import { useCallback, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { API, messageOf, fetchJson } from "./api";
import { PROCESSING_PLACE, useAddress } from "./components/address";
import { ArrowRightIcon, CpuIcon, OutcropIcon } from "./components/icons";
import {
  Callout,
  Card,
  Failed,
  Loading,
  Page,
  SelectField,
} from "./components/kit";
import { invertedCell, useRun } from "./components/railStates";
import { range } from "./components/viz/format";
import { WorkersField } from "./components/computing";
import { RunPanel } from "./components/RunPanel";
import { useStoredByRun, useStoredState } from "./components/stored";
import { RunSelect } from "./components/RunSelect";
import { useJson } from "./components/viz/useJson";
import { modeName, WAVE_TYPE } from "./components/modes";
import type { SchemaCell as Cell, SchemaSilexModel as SilexModel } from "./schema";
import { sameXmid, xmidIndex } from "./components/picking";
import { WindowsToInvert } from "./components/WindowsToInvert";

// Petrophysical inversion: the fundamental mode's curves, a Silex model (sigpipe's, or a site's
// own, imported), then the run. Its results are read in Visualization.

// None yet: the same list from one render to the next.
const NONE: never[] = [];

export default function PetroInversionPage() {
  // The run: the address's, shared with the picking page (its window kept for it).
  const [params, update] = useAddress(PROCESSING_PLACE);
  const folder = params.get("run") ?? "";
  // The window is the run's own: another run clears it.
  const setFolder = useCallback((next: string) => update({ run: next, xmid: null }), [update]);
  // The run's windows and picks by position.
  const run = useRun(folder);
  const { xmidsM, positionPicks } = run;
  // Each run's positions, the model and the workers, kept when the page is left.
  const [chosenXmidsM, chooseWindows] = useStoredByRun<number[]>("pac.petro.selections", folder, NONE);
  // The models (sigpipe's, and the site's imported), read again once one is imported.
  const [imports, setImports] = useState(0);
  const modelsLoad = useJson<SilexModel[]>(`${API}/petro_inversion/models`, imports);
  const models = modelsLoad.data ?? NONE;
  const [kept, setModelName] = useStoredState("pac.petro.model", "");
  // The model kept from before while it is still listed, else the only one there is.
  const modelName = models.some((model) => model.card.name === kept)
    ? kept
    : models.length === 1
      ? models[0].card.name
      : "";
  // A site's model on its way in: its zip chosen, sent, checked; what the check refused of it.
  const modelFile = useRef<HTMLInputElement>(null);
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [workerCount, setWorkerCount] = useStoredState("pac.petro.workers", 1);
  const [running, setRunning] = useState(false); // the settings frozen while their job runs
  // Which positions are inverted, and their checks, read again after a run.
  const [runs, setRuns] = useState(0);

  // Sends the zip of a model's folder: sigpipe checks it, PAC keeps it and lists it, and it is
  // the model chosen; or the check says what is wrong with it.
  const importModel = (zip: File) => {
    setImporting(true);
    setImportError(null);
    fetchJson<SilexModel>(`${API}/petro_inversion/models`, {
      method: "POST",
      headers: { "Content-Type": "application/zip" },
      body: zip,
    })
      .then((model) => {
        setImports((count) => count + 1);
        setModelName(model.card.name);
      })
      .catch((err) =>
        setImportError(messageOf(err)),
      )
      .finally(() => setImporting(false));
  };

  const eligible = xmidsM.filter((xmidM) => {
    const picks = positionPicks.find((one) => sameXmid(one.xmid_m, xmidM));
    return !!picks && picks.modes.includes(0);
  });
  const selectedXmidsM = eligible.filter((xmidM) => xmidIndex(chosenXmidsM, xmidM) >= 0);
  // A window's cell: not to invert without a fundamental mode; not inverted yet, in
  // Visualization's words.
  const cellOf = (xmidM: number, state: Cell | undefined) =>
    invertedCell(
      xmidM,
      state,
      xmidIndex(eligible, xmidM) >= 0 ? null : "No fundamental mode picked",
      state?.hover.slice(1) ?? ["Not inverted"],
    );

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
      {modelsLoad.error && <Failed title="The Silex models could not be listed">{modelsLoad.error}</Failed>}
      {run.error && <Failed title="The run's windows and picks could not be read">{run.error}</Failed>}
      {run.windows.data && run.picked.data && eligible.length === 0 && (
        <Callout tone="warn" title="No fundamental mode picked in this run">
          <Link to={`/dispersion_picking?run=${encodeURIComponent(folder)}`}>Pick {modeName(WAVE_TYPE, 0)} first.</Link>
        </Callout>
      )}

      {folder && (
        <div className="stack">
          {eligible.length > 0 && (
            <fieldset className="frozen" disabled={running}>
              <WindowsToInvert
                folder={folder}
                stage="petro"
                version={runs}
                hint={`Fundamental-mode curves (${modeName(WAVE_TYPE, 0)}) only.`}
                xmidsM={xmidsM}
                eligibleXmidsM={eligible}
                chosenXmidsM={selectedXmidsM}
                onChoose={chooseWindows}
                cellOf={cellOf}
              />

              <Card
                step={2}
                title="Silex model"
                hint="The deep-learning model: sigpipe's, or your site's own, imported as a zip of its folder (network.keras, card.json and vocabulary.json)."
              >
                <div className="field-with-action">
                  {modelsLoad.loading ? (
                    <Loading what="Listing the Silex models…" height={38} style={{ flex: 1, maxWidth: 360 }} />
                  ) : models.length === 0 ? (
                    <Callout tone="warn">No Silex model found.</Callout>
                  ) : (
                    <div style={{ maxWidth: 360, flex: 1 }}>
                      <SelectField
                        title="The site's trained model the petro inversion runs"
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
                  <Failed title="This model was not imported">
                    <span style={{ whiteSpace: "pre-line" }}>{importError}</span>
                  </Failed>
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
            kind="petro_inversion"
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
                {/* A worker a window at most. */}
                <WorkersField
                  workers={workerCount}
                  setWorkers={setWorkerCount}
                  most={selectedXmidsM.length || undefined}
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
