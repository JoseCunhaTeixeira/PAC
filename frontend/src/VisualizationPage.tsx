import { useCallback, useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { API, type Acquisition } from "./api";
import { DispersionPanel } from "./components/viz/DispersionPanel";
import { InversionPanel } from "./components/viz/InversionPanel";
import { MeasureProvider } from "./components/viz/Measure";
import { neighbours, useArrowKeys } from "./components/viz/cells";
import { PetroPanel } from "./components/viz/PetroPanel";
import { ProfilePlot } from "./components/viz/ProfilePlot";
import { Gather, RecordsPanel } from "./components/viz/RecordsPanel";
import { RECORDS_ONLY, RunPicker } from "./components/viz/RunPicker";
import { RunSummary } from "./components/viz/RunSummary";
import { StageHead, StepArrows } from "./components/viz/panel";
import { Steady } from "./components/viz/Steady";
import type {
  Overview,
  PartState,
  ProfileRuns,
  RecordCard,
  RunCard,
  StageKey,
  Status,
  Use,
  WindowSources,
} from "./components/viz/types";
import { Empty, ErrorBox, Skeleton } from "./components/viz/ui";
import { useJson } from "./components/viz/useJson";
import { readStored, writeStored } from "./components/stored";
import { EyeIcon, PulseIcon } from "./components/icons";
import { Page, SelectField, Stat } from "./components/kit";
import { xmidOf } from "./components/viz/format";
import { lineExtent } from "./components/viz/line";
import { vizPalette } from "./components/viz/palette";
import { useTheme } from "./theme";
import type { Range } from "./components/useZoom";

// Visualization: one run at a time. Its card (its windows' length and step, the shots they
// stack, every setting and who set it), its line from above, and its stages as tabs: the
// selected window's (or record's) card with its plots, then the line's sections. What is shown
// lives in the address (run, stage, window, record), so a reload or a link shows it again.

const TABS: { key: StageKey; label: string }[] = [
  { key: "records", label: "Records" },
  { key: "dispersion", label: "Dispersion" },
  { key: "inversion", label: "Seismic inversion" },
  { key: "petro", label: "Petrophysics" },
];

const STATUSES: Status[] = ["pass", "note", "fail", "none"];
// A part's states in the legend's order.
const PART_STATES: PartState[] = ["pass", "note", "fail", "hand", "none"];

const at = (folder: string) => encodeURIComponent(folder);
// Where the page was: its address's query, for this tab.
const VIEW_KEY = "pac.visualization.view";

function RecordsOnly({
  profile,
  file,
  onFile,
}: {
  profile: string;
  /** The record shown, the profile's first when none or another's. */
  file: string | null;
  onFile: (file: string) => void;
}) {
  const acquisition = useJson<Acquisition>(
    `${API}/acquisitions/${at(profile)}`,
  );
  const files = acquisition.data?.files ?? [];
  const index = file ? Math.max(0, files.indexOf(file)) : 0;
  const step = (offset: number) => {
    const next = files[index + offset];
    return next ? { key: next, name: next } : null;
  };
  useArrowKeys((direction) => {
    const next = step(direction);
    if (next) onFile(next.key);
  });
  if (acquisition.error) return <ErrorBox message={acquisition.error} />;
  if (!acquisition.data) return <Skeleton height={200} />;
  if (files.length === 0)
    return <Empty>The profile's folder holds no record.</Empty>;
  const shown = files[index];
  return (
    <section className="viz-card">
      {/* As the computing pages count them, the record shown chosen beside, or stepped to. */}
      <div className="viz-records-head">
        <Stat label="Records" value={files.length} />
        <SelectField
          label="Record"
          value={shown}
          onChange={onFile}
          icon={<PulseIcon size={15} />}
        >
          {files.map((one) => (
            <option key={one} value={one}>
              {one}
            </option>
          ))}
        </SelectField>
        <StepArrows before={step(-1)} after={step(1)} onSelect={onFile} />
      </div>
      <Gather profile={profile} file={shown} />
    </section>
  );
}

// The selected window's shots in the legend, by how it uses them: only the uses it has, and
// not those it leaves out by the geometry (inside it, out of its reach: grey, said on hover).
const SHOT_KEYS: { uses: Use[]; label: string; hollow?: boolean }[] = [
  { uses: ["used"], label: "used" },
  { uses: ["part"], label: "used, some traces left out", hollow: true },
  { uses: ["excluded"], label: "left out of every window" },
  { uses: ["failed"], label: "failed to preprocess" },
  { uses: ["traces"], label: "too few receivers" },
];

function LineLegend({
  overview,
  windows,
  uses,
}: {
  overview: Overview | null;
  windows: boolean;
  /** How the selected window uses its shots; null: no window selected, or no shot. */
  uses: Set<Use> | null;
  /** What each state means, as the cards' badges say it. */
}) {
  // The states' colours, then the marks of the selected window: its shots and its receivers.
  const palette = vizPalette(useTheme());
  return (
    <div className="viz-line-legend">
      {overview &&
        (overview.parts.length
          ? // The cells' parts apart (a window's image, its curve): a titled group each.
            overview.parts.map((part) => (
              <span key={part.title} className="viz-legend-group">
                <b>{part.title}</b>
                {PART_STATES.filter((state) => part.legend[state]).map((state) => (
                  <span key={state}>
                    <i className={`viz-swatch ${state}`} />
                    {part.legend[state]}
                  </span>
                ))}
              </span>
            ))
          : STATUSES.filter((status) => overview.legend[status]).map((status) => (
              <span key={status}>
                <i className={`viz-swatch ${status}`} />
                {overview.legend[status]}
              </span>
            )))}
      {windows && overview?.cells.some((cell) => cell.modes.length > 1) && (
        <span>
          <i className="viz-swatch count">2</i>
          {"> 1 mode picked"}
        </span>
      )}
      {windows && uses && (
        <>
          {SHOT_KEYS.filter((key) => key.uses.some((use) => uses.has(use))).map(
            (key) => (
              <span key={key.label}>
                <span style={{ color: palette.use[key.uses[0]] }}>
                  {key.hollow ? "☆" : "★"}
                </span>{" "}
                {key.label}
              </span>
            ),
          )}
          <span>
            <span style={{ color: palette.series }}>▼</span> the window's
            receivers
          </span>
        </>
      )}
      {!windows && (
        <span>
          <i className="viz-swatch series" />{" "}
          windows using the record
        </span>
      )}
    </div>
  );
}

export default function VisualizationPage() {
  const [params, setParams] = useSearchParams();
  // Opened from the menu (no address of its own): where it was, for this tab; kept as it goes.
  useEffect(() => {
    const here = params.toString();
    if (here) {
      writeStored(VIEW_KEY, here);
      return;
    }
    const last = readStored<string>(VIEW_KEY);
    if (last)
      Promise.resolve().then(() =>
        setParams(new URLSearchParams(last), { replace: true }),
      );
  }, [params, setParams]);
  const runs = useJson<ProfileRuns[]>(`${API}/quality/runs`);
  const profiles = runs.data ?? [];
  const newest = profiles
    .flatMap((one) => one.runs)
    .filter((run) => run.started_at !== null)
    .sort((a, b) => (b.started_at ?? "").localeCompare(a.started_at ?? ""))[0];
  const folder = params.get("run") ?? newest?.folder ?? RECORDS_ONLY;
  const profile =
    params.get("profile") ??
    profiles.find((one) => one.runs.some((run) => run.folder === folder))
      ?.profile ??
    profiles[0]?.profile ??
    "";

  function update(changes: Record<string, string | null>) {
    setParams(
      (previous) => {
        const next = new URLSearchParams(previous);
        for (const [key, value] of Object.entries(changes)) {
          if (value === null) next.delete(key);
          else next.set(key, value);
        }
        return next;
      },
      { replace: true },
    );
  }

  // Bumped once the run is measured again: what reads its units' reports reads them again (its
  // card, its overview, the unit's card, a record's spectra), what was shown staying until the
  // answer replaces it.
  const [measured, setMeasured] = useState(0);
  const onMeasured = useCallback(() => setMeasured((count) => count + 1), []);
  const card = useJson<RunCard>(
    folder ? `${API}/quality/run/${at(folder)}` : null,
    measured,
  );
  const run = card.data;
  const stages = run?.stages ?? [];
  const furthest =
    [...stages]
      .reverse()
      .find((stage) => stage.key !== "records" && stage.done > 0)?.key ??
    "dispersion";
  const tabParam = params.get("tab") as StageKey | null;
  const tab: StageKey =
    tabParam && stages.some((stage) => stage.key === tabParam)
      ? tabParam
      : furthest;
  const overview = useJson<Overview>(
    run ? `${API}/quality/${tab}/overview/${at(folder)}` : null,
    measured,
  );
  const cells = useMemo(() => overview.data?.cells ?? [], [overview.data]);
  const records = tab === "records";

  const firstResult = cells.find((cell) => cell.status !== "none") ?? cells[0];
  const windowKey =
    params.get("x") ??
    (!records && firstResult
      ? firstResult.key
      : (run?.windows[0]?.key ?? null));
  const recordKey =
    params.get("rec") ?? (records && firstResult ? firstResult.key : null);
  // The selected window's shots and the selected record's card; while the next loads, the
  // last one's, so that the page does not move.
  const sources = useJson<WindowSources>(
    run && run.run_id !== null && windowKey && !records
      ? `${API}/quality/sources/${at(folder)}/${xmidOf(windowKey)}`
      : null,
  ).shown;
  const recordCard = useJson<RecordCard>(
    records && recordKey
      ? `${API}/quality/records/card/${at(folder)}/${encodeURIComponent(recordKey)}`
      : null,
    measured,
  );

  const select = (key: string) => update(records ? { rec: key } : { x: key });

  // One zoom along the line for the line plot and the record's traces under it (their
  // spectrum zooms on its own), back to the whole line with another run, and on the records'
  // stage with another shot.
  const extent = useMemo((): Range => (run ? lineExtent(run) : [0, 1]), [run]);
  const [zoomed, setZoomed] = useState<{
    folder: string;
    rec: string | null;
    x: Range | null;
  }>({
    folder,
    rec: null,
    x: null,
  });
  const lineX =
    zoomed.folder === folder && (!records || zoomed.rec === recordKey)
      ? zoomed.x
      : null;
  const setLineX = (x: Range | null) =>
    setZoomed({ folder, rec: records ? recordKey : null, x });

  // ← and → step to the unit before and after, as the card's arrows.
  useArrowKeys((direction) => {
    if (!run) return;
    const { before, after } = neighbours(
      cells,
      records ? recordKey : windowKey,
    );
    const next = direction < 0 ? before : after;
    if (next) select(next.key);
  });

  // The windows holding the tab's stage's result, measured or not: what the run card counts.
  const done = stages.find((stage) => stage.key === tab)?.done ?? 0;
  const panel = !run ? null : tab === "records" ? (
    <RecordsPanel
      folder={folder}
      selected={recordKey}
      card={recordCard.shown}
      loading={recordCard.loading}
      cardError={recordCard.error}
      measured={measured}
      overview={overview.data}
      onSelect={select}
      extent={extent}
      xZoom={lineX}
      onXZoom={setLineX}
    />
  ) : tab === "dispersion" ? (
    <DispersionPanel
      folder={folder}
      selected={windowKey}
      measured={measured}
      overview={overview.data}
      sources={sources}
      onSelect={select}
    />
  ) : tab === "inversion" ? (
    <InversionPanel
      folder={folder}
      selected={windowKey}
      measured={measured}
      done={done}
      overview={overview.data}
      onSelect={select}
    />
  ) : (
    <PetroPanel
      folder={folder}
      selected={windowKey}
      measured={measured}
      done={done}
      overview={overview.data}
      onSelect={select}
    />
  );

  return (
    <div className="viz">
      <Page
        icon={<EyeIcon size={24} />}
        title="Visualization"
        subtitle="Review a run's windows, checks and models"
        art="visualization"
        actions={
          profiles.length > 0 && (
            <RunPicker
              profiles={profiles}
              profile={profile}
              folder={folder}
              onChange={(nextProfile, nextFolder) =>
                update({
                  profile: nextProfile,
                  run: nextFolder,
                  tab: null,
                  x: null,
                  rec: null,
                })
              }
            />
          )
        }
      >
        {runs.error && <ErrorBox message={runs.error} />}
        {!runs.data && !runs.error && <Skeleton height={160} />}
        {runs.data && profiles.length === 0 && (
          <Empty>
            No profile in the input folder and no run in the output folder yet.
          </Empty>
        )}
        {runs.data && folder === RECORDS_ONLY && profile && (
          <Steady reset={profile}>
            <RecordsOnly
              profile={profile}
              file={params.get("rec")}
              onFile={(file) => update({ rec: file })}
            />
          </Steady>
        )}

        {folder !== RECORDS_ONLY && card.error && (
          <ErrorBox message={card.error} />
        )}
        {folder !== RECORDS_ONLY && !run && !card.error && (
          <Skeleton height={190} />
        )}
        {/* The run's Measure job, its button wherever what only Measure saves is missing. */}
        {run && (
          <MeasureProvider key={folder} folder={folder} onMeasured={onMeasured}>
            <RunSummary card={run} />
            {/* The stages' tabs, the line, and the stage along it in a line, in one card; while
                another stage's loads, the last one's, dimmed. */}
            <section className={`viz-card viz-stage${overview.loading ? " viz-stale" : ""}`}>
              <nav className="viz-tabs" aria-label="Stages">
                {TABS.filter((one) =>
                  stages.some((stage) => stage.key === one.key),
                ).map((one) => {
                  const stage = stages.find((item) => item.key === one.key);
                  return (
                    <button
                      key={one.key}
                      type="button"
                      className={`viz-tab${tab === one.key ? " active" : ""}`}
                      onClick={() => update({ tab: one.key })}
                    >
                      {one.label}
                      {stage && (
                        <small
                          data-tip={`${stage.done} of ${stage.total} ${one.key === "records" ? "records used" : "windows with a result"}`}
                        >
                          {stage.done}/{stage.total}
                        </small>
                      )}
                    </button>
                  );
                })}
              </nav>
              {(run.windows.length > 0 ||
                Object.keys(run.source_positions_m).length > 0) && (
                <>
                  <ProfilePlot
                    card={run}
                    cells={overview.shown?.cells ?? null}
                    mode={records ? "records" : "windows"}
                    selected={records ? recordKey : windowKey}
                    sources={records ? null : sources}
                    stacking={records ? (recordCard.shown?.windows ?? null) : null}
                    onSelect={select}
                    onShot={
                      run.records
                        ? (name) => update({ tab: "records", rec: name })
                        : undefined
                    }
                    onWindow={(key) => update({ tab: "dispersion", x: key })}
                  />
                  <LineLegend
                    overview={overview.shown}
                    windows={!records}
                    uses={
                      !records && sources?.shots.length
                        ? new Set(sources.shots.map((shot) => shot.use))
                        : null
                    }
                  />
                </>
              )}
              <StageHead overview={overview.shown} error={overview.error} />
            </section>
            {/* Stepping along the line, the page's end never rises (Steady). */}
            <div className="viz-section">
              <Steady reset={`${folder}|${tab}`}>{panel}</Steady>
            </div>
          </MeasureProvider>
        )}
      </Page>
    </div>
  );
}
