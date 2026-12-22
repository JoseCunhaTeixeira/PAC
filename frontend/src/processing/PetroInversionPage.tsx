import { useCallback, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { API, messageOf, fetchJson } from "../api";
import { PROCESSING_PLACE, useAddress } from "../components/address";
import { ArrowRightIcon, CpuIcon, OutcropIcon, TrashIcon } from "../kit/icons";
import {
  AskInPlace,
  Callout,
  Card,
  Failed,
  Loading,
  Page,
  SelectField,
} from "../kit/kit";
import { invertedCell, useRun } from "./railStates";
import { useRuns } from "../components/runs";
import { plural, range } from "../kit/numbers";
import { RunPanel, WorkersField } from "../components/RunPanel";
import { useStoredByRun, useStoredState } from "../kit/stored";
import { RunSelect, RunsLoading } from "../components/RunSelect";
import { holderEnd, holdSaid, holdTone, useRunHold } from "../components/runHold";
import { useJson } from "../kit/useJson";
import { modeName, WAVE_TYPE } from "../plots/modes";
import type { SchemaCell as Cell, SchemaSilexModel as SilexModel } from "../schema";
import { sameXmid, xmidIndex } from "./picking";
import { WindowsToInvert } from "./WindowsToInvert";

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
  // Which positions are inverted, and their checks, read again after a run.
  const [runs, setRuns] = useState(0);
  // What holds the run: Invert waits for its end, the run read again then; asked again as the
  // page's own job ends.
  const hold = useRunHold(folder, runs);
  const held = hold !== null;
  // The run's windows and picks by position, read again as a job holds it and
  // after the page's own (one too quick for the hold to see).
  const run = useRun(folder, `${held}:${runs}`);
  const runChoices = useRuns(held);
  const { xmidsM, positionPicks } = run;
  // Each run's positions and model, and the workers, kept when the page is left.
  const [chosenXmidsM, chooseWindows] = useStoredByRun<number[]>("pac.petro.selections", folder, NONE);
  // The models (sigpipe's, and the site's imported), read again once one is imported, and the
  // one covering the most of the run's windows' mode 0.
  const [imports, setImports] = useState(0);
  const modelsLoad = useJson<SilexModel[]>(`${API}/petro_inversion/models`, imports);
  const models = modelsLoad.data ?? NONE;
  const covering = useJson<string | null>(
    folder ? `${API}/petro_inversion/${encodeURIComponent(folder)}/covering_model` : null,
    imports,
  );
  const [kept, setModelName] = useStoredByRun("pac.petro.model@2", folder, "");
  const listed = (name: string | null) => models.some((model) => model.card.name === name);
  // The model chosen for the run while it is still listed, else the one covering the most of its
  // curves, else the only one there is.
  const modelName = listed(kept)
    ? kept
    : covering.data !== null && listed(covering.data)
      ? covering.data
      : models.length === 1
        ? models[0].card.name
        : "";
  // A site's model on its way in: its zip chosen, sent, checked; what the check refused of it.
  const modelFile = useRef<HTMLInputElement>(null);
  const [importing, setImporting] = useState(false);
  const [importError, setImportError] = useState<string | null>(null);
  const [workerCount, setWorkerCount] = useStoredState("pac.petro.workers", 1);
  const [running, setRunning] = useState(false); // the settings frozen while their job runs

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
  // An imported model removed, asked first: listed no more, one corrected imported again under
  // its name; a bundled one stays.
  const [removing, setRemoving] = useState(false);
  const [notRemoved, setNotRemoved] = useState<string | null>(null);
  const removeModel = (name: string) => {
    setRemoving(false);
    setNotRemoved(null);
    fetchJson<void>(`${API}/petro_inversion/models/${encodeURIComponent(name)}`, { method: "DELETE" }).then(
      () => {
        setModelName("");
        setImports((count) => count + 1);
      },
      (err: unknown) => setNotRemoved(messageOf(err)),
    );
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
  const missing: string[] = hold !== null ? [holderEnd(hold)] : [];
  if (!modelName) missing.push("a Silex model");
  if (selectedXmidsM.length === 0) missing.push("a window");

  return (
    <Page
      icon={<OutcropIcon size={24} />}
      title="Petrophysical inversion"
      subtitle="Invert the fundamental mode into soil columns"
      art="petro"
      actions={
        <RunSelect runs={runChoices} folder={folder} onChange={setFolder} disabled={running} />
      }
    >
      <RunsLoading runs={runChoices} />
      {run.loading && <Loading what="Reading the run…" height={160} />}
      {modelsLoad.error && <Failed title="Silex models could not be listed">{modelsLoad.error}</Failed>}
      {hold !== null && !running && <Callout tone={holdTone(hold)}>{holdSaid(hold, { choosing: true })}</Callout>}
      {run.error && hold !== "erased" && <Failed title="Windows and picks could not be read">{run.error}</Failed>}
      {run.windows.data && run.picked.data && eligible.length === 0 && (
        <Callout tone="warn" title="No fundamental mode picked in this run">
          <Link to={`/processing/dispersion-picking?run=${encodeURIComponent(folder)}`}>Pick {modeName(WAVE_TYPE, 0)} first.</Link>
        </Callout>
      )}

      {folder && (
        <div className="stack">
          {eligible.length > 0 && (
            <fieldset className="frozen" disabled={running}>
              <WindowsToInvert
                folder={folder}
                stage="petro"
                version={`${runs}:${held}`}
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
                hint={"The trained network\nFrom sigpipe, or one you import"}
              >
                <div className="field-with-action">
                  {modelsLoad.loading || covering.loading ? (
                    <Loading what="Listing the Silex models…" height={38} style={{ flex: 1, maxWidth: 360 }} />
                  ) : models.length === 0 ? (
                    <Callout tone="warn">No Silex model found.</Callout>
                  ) : (
                    <div style={{ maxWidth: 360, flex: 1 }}>
                      <SelectField
                        title="The Silex model to run"
                        value={modelName}
                        onChange={setModelName}
                        icon={<CpuIcon size={15} />}
                        hint="Each model is trained for one site."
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
                    data-tip={"Import a Silex model\nZip of its folder: network.keras, card.json, vocabulary.json\nListed under the name in card.json"}
                    onClick={() => modelFile.current?.click()}
                  >
                    {importing ? "Importing…" : "Import a model"}
                  </button>
                  {/* Its removal asked over its bin. */}
                  {chosenModel?.source === "imported" && (
                    <AskInPlace
                      asked={removing}
                      question="Remove this model?"
                      removeLabel="Delete it"
                      onKeep={() => setRemoving(false)}
                      onRemove={() => removeModel(chosenModel.card.name)}
                    >
                      <button
                        type="button"
                        className="icon danger"
                        aria-label="Remove this model"
                        data-tip={"Remove this model\nIts imported copy is deleted from data/silex_models"}
                        onClick={() => setRemoving(true)}
                      >
                        <TrashIcon size={16} />
                      </button>
                    </AskInPlace>
                  )}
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
                    {modelName === covering.data && " · covers the most windows"}
                  </p>
                )}
                {notRemoved && <Failed title="This model was not removed">{notRemoved}</Failed>}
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
            target={folder}
            missing={missing}
            onDone={() => setRuns((previousCount) => previousCount + 1)}
            summary={
              <>
                <span>
                  <b>{plural(selectedXmidsM.length, "window")}</b> to invert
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
                  to={`/processing/visualization?run=${encodeURIComponent(folder)}&tab=petro`}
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
