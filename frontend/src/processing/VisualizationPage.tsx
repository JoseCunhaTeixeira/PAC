import { useCallback, useEffect, useMemo, useState } from "react";
import { API, fetchJson, messageOf } from "../api";
import { useAddress } from "../components/address";
import { DispersionPanel } from "./visualization/DispersionPanel";
import { afterErasing, newestRun, RECORDS_ONLY } from "./visualization/format";
import { InversionPanel } from "./visualization/InversionPanel";
import { MeasureProvider } from "./visualization/Measure";
import { neighbours } from "./visualization/cells";
import { PetroPanel } from "./visualization/PetroPanel";
import { HOLD_EVERY_MS, useRunHold } from "./runHold";
import { ProfilePlot } from "../plots/ProfilePlot";
import { RecordsPanel } from "./visualization/RecordsPanel";
import { RecordsOnly } from "../plots/Gather";
import { RunPicker } from "./visualization/RunPicker";
import { RunSummary } from "./visualization/RunSummary";
import { StageHead } from "./visualization/panel";
import { Steady } from "./visualization/Steady";
import { useJson } from "../kit/useJson";
import { EyeIcon, TrashIcon } from "../kit/icons";
import { Callout, Card, Empty, Failed, Loading, Page, Tabs } from "../kit/kit";
import { useArrowKeys } from "../kit/useArrowKeys";
import { RailLegend, type LegendTone } from "./PositionRail";
import { lineExtent } from "../plots/line";
import { vizPalette } from "../plots/palette";
import { useTheme } from "../theme";
import type { Range } from "../plots/useZoom";
import type {
  SchemaOverview as Overview,
  SchemaProfileRuns as ProfileRuns,
  SchemaRecordCard as RecordCard,
  SchemaRunCard as RunCard,
  SchemaStageKey as StageKey,
  SchemaStatus as Status,
  SchemaUse as Use,
  SchemaWindowSources as WindowSources,
} from "../schema";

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

// The states in the legend's order, a unit's and each of its parts'.
const STATUSES: Status[] = ["pass", "beyond", "refused", "failed", "hand", "none"];

const at = (folder: string) => encodeURIComponent(folder);
// Where the page was: its address's query, for this tab.
const VIEW_KEY = "pac.visualization.view";
// The selected window's shots in the legend, by how it uses them: only the uses it has, and
// not those it leaves out by the geometry (inside it, out of its reach: grey, said in the readout).
const SHOT_KEYS: { uses: Use[]; label: string; hollow?: boolean }[] = [
  { uses: ["used"], label: "Used" },
  { uses: ["part"], label: "Used, some traces left out", hollow: true },
  { uses: ["excluded"], label: "Left out of every window" },
  { uses: ["failed"], label: "Failed to preprocess" },
  { uses: ["traces"], label: "Too few receivers" },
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
}) {
  // The states' colours, the rails' legend's (the cells' parts apart, a window's image and its
  // curve: a titled group each), then the marks of the selected window: its shots and its
  // receivers.
  const palette = vizPalette(useTheme());
  const groups = !overview
    ? []
    : overview.parts.length
      ? overview.parts.map((part) => ({
          title: part.title,
          items: STATUSES.filter((state) => part.legend[state]).map((state): [LegendTone, string] => [state, part.legend[state]]),
        }))
      : [{ items: STATUSES.filter((status) => overview.legend[status]).map((status): [LegendTone, string] => [status, overview.legend[status]]) }];
  return (
    <RailLegend groups={groups} modes={windows && !!overview?.cells.some((cell) => cell.modes.length > 1)}>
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
            <span style={{ color: palette.series }}>▼</span> The window's
            receivers
          </span>
        </>
      )}
      {!windows && (
        <span>
          <i className="series" />
          Windows using the record
        </span>
      )}
    </RailLegend>
  );
}

export default function VisualizationPage() {
  // Opened from the menu (no address of its own): where it was, for this tab; kept as it goes.
  const [params, update] = useAddress(VIEW_KEY);
  // Grows while the run shown is being computed: what reads it reads it again.
  const [reads, setReads] = useState(0);
  const runs = useJson<ProfileRuns[]>(`${API}/runs`, reads);
  const profiles = runs.data ?? [];
  const newest = newestRun(profiles);
  const folder = params.get("run") ?? newest?.folder ?? RECORDS_ONLY;
  const profile =
    params.get("profile") ??
    profiles.find((one) => one.runs.some((run) => run.folder === folder))
      ?.profile ??
    profiles[0]?.profile ??
    "";

  // Bumped once the run is measured again, and as a job holding it ends: what reads its units'
  // reports and its line reads them again (its card, its overview, the unit's card, a record's
  // spectra, the sections), what was shown staying until the answer replaces it.
  const [measured, setMeasured] = useState(0);
  const onMeasured = useCallback(() => setMeasured((count) => count + 1), []);
  // A run sigpipe's line runner computes (as its card says, the runs' list until it is read), or
  // one a job holds (useRunHold): read as it grows, its windows as they finish, every HOLD_EVERY_MS
  // and once more as it ends; a pick, a measure or an inversion on it waits for its end. Nothing
  // to read before its run.json.
  const entry = profiles.flatMap((one) => one.runs).find((run) => run.folder === folder);
  const starting = entry?.being_computed === true && entry.started_at === null;
  const card = useJson<RunCard>(
    folder && !starting ? `${API}/runs/${at(folder)}` : null,
    `${measured}:${reads}`,
  );
  const computing = card.data?.being_computed ?? entry?.being_computed ?? false;
  const hold = useRunHold(folder === RECORDS_ONLY ? "" : folder, measured);
  const held = computing ? "computing" : hold;
  // The run asked to be erased (asked on the page first), and why its erase was refused.
  const [erasing, setErasing] = useState(false);
  const [notErased, setNotErased] = useState<string | null>(null);
  const erase = () => {
    setErasing(false);
    fetchJson<void>(`${API}/runs/${at(folder)}`, { method: "DELETE" }).then(
      () => {
        setNotErased(null);
        update({ ...afterErasing(profiles, folder), tab: null, x: null, rec: null });
        setReads((count) => count + 1);
      },
      (failure: unknown) => setNotErased(messageOf(failure)),
    );
  };
  const busy = held !== null;
  useEffect(() => {
    if (!busy) return;
    const timer = window.setInterval(() => setReads((count) => count + 1), HOLD_EVERY_MS);
    return () => {
      window.clearInterval(timer);
      setReads((count) => count + 1);
      onMeasured();
    };
  }, [busy, onMeasured]);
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
    run ? `${API}/visualization/${at(folder)}/${tab}/overview` : null,
    `${measured}:${reads}`,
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
  // The selected window's middle, as the run's card sends it with the window's key.
  const xmidM = run?.windows.find((one) => one.key === windowKey)?.xmid_m ?? null;
  // The selected window's shots and the selected record's card; while the next loads, the
  // last one's, so that the page does not move.
  const sources = useJson<WindowSources>(
    xmidM !== null && !records ? `${API}/visualization/${at(folder)}/sources/${xmidM}` : null,
  ).shown;
  const recordCard = useJson<RecordCard>(
    records && recordKey
      ? `${API}/visualization/${at(folder)}/records/${encodeURIComponent(recordKey)}/card`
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
      xmidM={xmidM}
      measured={measured}
      overview={overview.data}
      sources={sources}
      onSelect={select}
    />
  ) : tab === "inversion" ? (
    <InversionPanel
      folder={folder}
      selected={windowKey}
      xmidM={xmidM}
      measured={measured}
      done={done}
      overview={overview.data}
      onSelect={select}
    />
  ) : (
    <PetroPanel
      folder={folder}
      selected={windowKey}
      xmidM={xmidM}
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
            <>
              <RunPicker
                profiles={profiles}
                profile={profile}
                folder={folder}
                onChange={(nextProfile, nextFolder) => {
                  setErasing(false);
                  setNotErased(null);
                  update({
                    profile: nextProfile,
                    run: nextFolder,
                    tab: null,
                    x: null,
                    rec: null,
                  });
                }}
              />
              {/* A run PAC reads, not while a job holds it: the job stopped or ended first. */}
              {entry && !entry.to_convert && !busy && (
                <button
                  type="button"
                  className="icon danger toolbar-icon"
                  aria-label="Erase the run shown"
                  data-tip={"Erase the run shown\nIts windows and results are erased"}
                  onClick={() => setErasing(true)}
                >
                  <TrashIcon size={16} />
                </button>
              )}
            </>
          )
        }
      >
        {erasing && entry && (
          <Callout
            tone="warn"
            title={`Erase ${entry.folder}?`}
            action={
              <>
                <button type="button" className="secondary" onClick={() => setErasing(false)}>
                  Keep it
                </button>
                <button type="button" className="danger" onClick={erase}>
                  Erase the run
                </button>
              </>
            }
          >
            This permanently erases the run's windows, picks, inversions and figures from data/processing.
          </Callout>
        )}
        {notErased && <Failed title="The run was not erased">{notErased}</Failed>}
        {runs.error && <Failed title="The runs could not be listed">{runs.error}</Failed>}
        {runs.loading && <Loading what="Listing the runs…" height={160} />}
        {runs.data && profiles.length === 0 && (
          <Empty title="No profile yet. Add records to data/records, or make a line in Modeling." />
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

        {starting && <Empty title={`Run ${folder} is starting. Its windows show here as they finish.`} />}
        {folder !== RECORDS_ONLY && card.error && (
          <Failed title="The run's card could not be read">{card.error}</Failed>
        )}
        {folder !== RECORDS_ONLY && card.loading && (
          <Loading what="Reading the run's card…" height={190} />
        )}
        {/* The run's Measure job, its button wherever what only Measure saves is missing. */}
        {run && (
          <MeasureProvider key={folder} folder={folder} holder={held} onMeasured={onMeasured}>
            <RunSummary card={run} holder={held} />
            {/* The stages' tabs, the line, and the stage along it in a line, in one card; while
                another stage's loads, the last one's, dimmed. */}
            <Card className={`viz-stage${overview.loading ? " stale" : ""}`}>
              <Tabs
                label="Stages"
                className="viz-tabs"
                tabClassName="viz-tab"
                value={tab}
                tabs={TABS.flatMap((one) => {
                  const stage = stages.find((item) => item.key === one.key);
                  return stage
                    ? [
                        {
                          value: one.key,
                          label: (
                            <>
                              {one.label}
                              <small>
                                {stage.done}/{stage.total}
                              </small>
                            </>
                          ),
                          title: `${stage.done} of ${stage.total} ${one.key === "records" ? "records used" : "windows with a result"}`,
                        },
                      ]
                    : [];
                })}
                onChange={(next) => update({ tab: next })}
              />
              {(run.windows.length > 0 ||
                Object.keys(run.source_positions_m).length > 0) && (
                <>
                  <ProfilePlot
                    line={run}
                    cells={overview.shown?.cells ?? null}
                    mode={records ? "records" : "windows"}
                    selected={records ? recordKey : windowKey}
                    sources={records ? null : sources}
                    stacking={records ? (recordCard.shown?.windows ?? null) : null}
                    onSelect={select}
                    onShot={
                      run.record_kind !== null
                        ? (name) => update({ tab: "records", rec: name })
                        : undefined
                    }
                    onWindow={(key) => update({ tab: "dispersion", x: key })}
                    legend={
                      <LineLegend
                        overview={overview.shown}
                        windows={!records}
                        uses={
                          !records && sources?.shots.length
                            ? new Set(sources.shots.map((shot) => shot.use))
                            : null
                        }
                      />
                    }
                  />
                </>
              )}
              <StageHead overview={overview.shown} error={overview.error} />
            </Card>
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
