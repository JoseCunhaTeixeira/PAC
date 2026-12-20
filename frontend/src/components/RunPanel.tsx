import { useEffect, useLayoutEffect, useRef, useState, type MouseEvent, type ReactNode } from "react";
import { API, fetchJson, sent, messageOf } from "../api";
import { AlertCircleIcon, CheckIcon, CpuIcon, PlayIcon, StopIcon } from "../kit/icons";
import { errorsTitle, followJob, isRefusal, jobUrl, live, notDoneText, runningJob, storedJobKey } from "./jobs";
import { bringFirstWrong } from "../kit/firstWrong";
import { Card, Failed, NumberInput } from "../kit/kit";
import { boundsOf, plural, tipOf, useWrongCount, xmidText } from "../kit/numbers";
import { readStored, writeStored } from "../kit/stored";
import { useJson } from "../kit/useJson";
import type {
  SchemaJob as Job,
  SchemaJobKind as JobKind,
  SchemaMachine as Machine,
  SchemaProcessingMode as ProcessingMode,
} from "../schema";

// How often a job running is asked how far it went.
const FOLLOW_EVERY_MS = 1_000;

function formatDuration(durationS: number): string {
  if (durationS < 60) return `${durationS.toFixed(1)} s`;
  if (durationS < 3_600) {
    const minutes = Math.floor(durationS / 60);
    const seconds = Math.round(durationS % 60);
    return `${minutes} min ${seconds} s`;
  }
  const hours = Math.floor(durationS / 3_600);
  const minutes = Math.round((durationS % 3_600) / 60);
  return `${hours} h ${minutes} min`;
}

/** Each kind of job in words: its button's (`label`), while it runs (`running`), before it counts
 * anything (`before`), what it counts (`items`, one `item`) and what is done of them (`done`). */
const JOB_WORDS: Record<
  JobKind,
  { label: string; running: string; before: string; items: string; item: string; done: string }
> = {
  processing: { label: "Compute", running: "Computing", before: "Reading the records", items: "windows", item: "window", done: "computed" },
  inversion: { label: "Invert", running: "Inverting", before: "Starting", items: "windows", item: "window", done: "inverted" },
  petro_inversion: { label: "Invert", running: "Inverting", before: "Starting", items: "windows", item: "window", done: "inverted" },
  measuring: { label: "Measure", running: "Measuring", before: "Starting", items: "windows", item: "window", done: "measured" },
  modeling: { label: "Make the line", running: "Making", before: "Starting", items: "SPECFEM2D runs", item: "SPECFEM2D run", done: "made" },
  timing: { label: "Check", running: "Checking", before: "Starting", items: "steps", item: "step", done: "done" },
  wavefield: { label: "Rerun this shot", running: "Rerunning", before: "Starting", items: "SPECFEM2D runs", item: "SPECFEM2D run", done: "made" },
};

/** A page's job: its kind, a computing page's of its processing mode (its jobs alone are its
 * own). */
type PageJob = { kind: "processing"; mode: ProcessingMode } | { kind: Exclude<JobKind, "processing">; mode?: undefined };

/** The page's main action, in a bar that stays at the bottom of the screen: what will run
 * (`summary`), the button, the job's progress and its Stop, its result, and what to do next
 * (`after`), each in its kind's words (JOB_WORDS). A page left while its job ran finds it again
 * when it comes back, and is told (`onFound`): a page with nothing chosen yet (no profile, no
 * drawing) shows its bar too, so that the job of its kind running is found and the page shows
 * what it runs on. */
export function RunPanel({
  config,
  kind,
  mode,
  target,
  summary,
  missing = [],
  refused,
  onFound,
  onStarted,
  whole,
  uncounted,
  onDone,
  onRunning,
  after,
  made,
  actions,
}: PageJob & {
  /** The job's request, started at its kind's route (POST /jobs/{kind}); null while the page has
   * nothing chosen. */
  config: unknown;
  /** What the job runs on, as the server names it (`job.target`): a computing page's profile, an
   * inversion page's run folder, a drawing, a shot's waves' line and record; null while the page
   * has nothing chosen. */
  target: string | null;
  summary?: ReactNode;
  /** What the run still needs: the button waits for it. */
  missing?: string[];
  /** The values the server refused, each said on the page (on its field, or atop its tab):
   * counted with the values to fix; `show` opens where the first is said (its tab) when no wrong
   * value is on the page. */
  refused?: { count: number; show(): void };
  /** The job found back on the page (its kind's running, or the last one the page started):
   * the page shows what it runs on (`job.target`). */
  onFound?: (job: Job) => void;
  /** The job accepted: what the page sent is the server's from now on (a drawing, saved before
   * its line is made). */
  onStarted?: (job: Job) => void;
  /** A job made whole or not (a line, a shot's waves): what its stop keeps, said on the Stop
   * button's tip and once it has stopped; without it, what had finished is kept. */
  whole?: { stop: string; stopped: string };
  /** Said of the job running (`job`: the page's, or another of its kind) in place of its count,
   * where it reports no progress: its bar then moves without measuring, and once done it says
   * when, not how many. */
  uncounted?: (job: Job) => ReactNode;
  onDone?: (job: Job) => void;
  /** Whether the page's job runs: its settings frozen meanwhile. */
  onRunning?: (running: boolean) => void;
  /** Links shown once the job has results: it succeeded, or was stopped with some kept. */
  after?: (job: Job) => ReactNode;
  /** What the page has made already, no job of this tab telling it (a line made before a
   * reload, or in another tab): said where a job's outcome shows, with its links; the button
   * then makes it again. */
  made?: ReactNode;
  /** The page's other buttons, before its main one (the Drawing page's Check), told whether the
   * bar's job waits for what it needs (`blocked`), for values to fix among it (`wrong`), or runs. */
  actions?: (bar: { blocked: boolean; wrong: boolean; running: boolean }) => ReactNode;
}) {
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const errorRef = useRef<HTMLDivElement>(null);
  // Read through refs: pages pass fresh callbacks on every render.
  const onDoneRef = useRef(onDone);
  const onFoundRef = useRef(onFound);
  useEffect(() => {
    onDoneRef.current = onDone;
    onFoundRef.current = onFound;
  }, [onDone, onFound]);
  const { label, running: runningWord, before, items, item, done } = JOB_WORDS[kind];
  // The last job this page started, kept for this tab: found again with its result.
  const jobKey = storedJobKey(kind, mode);
  // The job followed, by its id: followed while it has not ended.
  const followed = job && live(job) ? job.id : null;
  useEffect(() => {
    if (followed === null) return;
    return followJob(
      followed,
      FOLLOW_EVERY_MS,
      (ended) => {
        setJob(ended);
        onDoneRef.current?.(ended);
      },
      (why) => setError(why),
      setJob,
    );
  }, [followed]);

  // Back on the page: the job of its kind not ended (a computing page's, of its mode), its own
  // first, else the last one this page started, with its result, when it ran on what the page
  // shows; the page told, so that it shows what the job runs on.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      let found = await runningJob(kind, mode);
      const last = readStored<string>(jobKey);
      if (!found && last) {
        const kept = await fetchJson<Job>(`${API}/jobs/${last}`).catch(() => null);
        found = kept && kept.target === target ? kept : null;
      }
      if (cancelled || !found) return;
      setJob(found);
      onFoundRef.current?.(found);
    })();
    return () => {
      cancelled = true;
    };
  }, [kind, mode, target, jobKey]);

  // From the click until the server answers: a second click starts nothing.
  const [starting, setStarting] = useState(false);
  function compute() {
    setStarting(true);
    setError(null);
    setJob(null);
    fetchJson<Job>(jobUrl(kind), sent(config))
      .then(
        (started) => {
          writeStored(jobKey, started.id);
          setJob(started);
          onStarted?.(started);
        },
        (err: unknown) => setError(messageOf(err)),
      )
      .finally(() => setStarting(false));
  }

  // At once: what had finished kept, nothing half-written left.
  function stop() {
    if (!job) return;
    fetchJson<Job>(`${API}/jobs/${job.id}/stop`, { method: "POST" }).then(setJob, (err: unknown) =>
      setError(messageOf(err)),
    );
  }

  // Not ended: queued behind the job running, or running.
  const running = !!job && live(job);
  const queued = job?.state === "queued";
  const onRunningRef = useRef(onRunning);
  useEffect(() => {
    onRunningRef.current = onRunning;
  }, [onRunning]);
  useEffect(() => {
    onRunningRef.current?.(running);
  }, [running]);
  // The page's wrong number fields (left empty, beyond their bounds), and a number left empty
  // anywhere in the settings (NaN, which JSON would send as null): the run waits for them.
  const wrong = Math.max(useWrongCount(), unfilled(config) ? 1 : 0) + (refused?.count ?? 0);
  const blocked = missing.length > 0 || wrong > 0;
  const percent = job && job.total > 0 ? Math.round((job.completed / job.total) * 100) : 0;
  const failed = job?.errors.length ?? 0;
  // A stopped job keeps what had finished (a processing job a run only when windows had); one
  // made whole or not, nothing of its own.
  const kept = job?.state === "stopped" && !whole && job.completed > 0 && (job.kind !== "processing" || !!job.run);
  // Ended with every item refused or failed: nothing made, said as a failure.
  const noneMade = job?.state === "succeeded" && !uncounted && job.total > 0 && failed >= job.total;
  const results = (job?.state === "succeeded" && !noneMade) || kept;
  // The bar's height on its parent (--run-bar-height), for a page filling the window down to it
  // (the Drawing page's editor): one row or two as the window is wide, more lines once a job ran.
  const bar = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const element = bar.current;
    const page = element?.parentElement;
    if (!element || !page) return;
    const observer = new ResizeObserver(() => page.style.setProperty("--run-bar-height", `${element.offsetHeight}px`));
    observer.observe(element);
    return () => {
      observer.disconnect();
      page.style.removeProperty("--run-bar-height");
    };
  }, []);

  return (
    <>
      <div className="run-bar" ref={bar}>
        <div className="run-bar-info">
          {queued ? (
            <>
              <div className="progress unknown" aria-label="Queued, not started">
                <span />
              </div>
              <span>Queued behind the running job</span>
            </>
          ) : running && uncounted ? (
            <>
              <div className="progress unknown" aria-label="Progress, not measured">
                <span />
              </div>
              <span>{uncounted(job)}</span>
            </>
          ) : running && job.total === 0 ? (
            // Nothing counted yet (a computing job reading its records): no count of none.
            <>
              <div className="progress unknown" aria-label="Progress, not counted yet">
                <span />
              </div>
              <span>{before}</span>
            </>
          ) : running ? (
            <>
              <div className="progress" aria-label="Progress">
                <span style={{ width: `${percent}%` }} />
              </div>
              <span>
                <b>
                  {job.completed} / {job.total}
                </b>{" "}
                {items}
              </span>
            </>
          ) : (
            // The next run's settings (what it takes, the workers) always; the last run's
            // outcome under them, with its links.
            <div className="run-bar-lines">
              <div className="run-bar-next">{summary}</div>
              {!job && made && <div className="run-bar-last">{made}</div>}
              {job && (
                <div className="run-bar-last">
                  {job.state === "succeeded" && uncounted ? (
                    <span className="run-ok">
                      <CheckIcon size={15} />
                      Done{job.elapsed_s != null && ` in ${formatDuration(job.elapsed_s)}`}
                    </span>
                  ) : job.state === "succeeded" ? (
                    <span className={noneMade ? "run-bad" : failed ? "run-warn" : "run-ok"}>
                      {noneMade ? <AlertCircleIcon size={15} /> : <CheckIcon size={15} />}
                      <b>
                        {job.total - failed}/{job.total}
                      </b>{" "}
                      {items} {done}{job.elapsed_s != null && ` in ${formatDuration(job.elapsed_s)}`}
                      {failed > 0 && `, ${notDoneText(job.errors)}`}
                    </span>
                  ) : job.state === "stopped" ? (
                    <span className="run-warn">
                      <StopIcon size={13} />
                      {kept ? (
                        <>
                          Stopped: <b>{job.completed}/{job.total}</b> {items} kept
                        </>
                      ) : (
                        `Stopped: ${whole?.stopped ?? "nothing kept"}`
                      )}
                    </span>
                  ) : job.state === "failed" ? (
                    <span className="run-bad">
                      Failed{job.elapsed_s != null && ` after ${formatDuration(job.elapsed_s)}`}: {job.error}
                    </span>
                  ) : null}
                  {results && after?.(job)}
                </div>
              )}
            </div>
          )}
        </div>
        <div className="run-bar-actions">
          {!running && missing.length > 0 && (
            <span className="run-issue">
              <AlertCircleIcon size={14} />
              Needs {listed(missing)}
            </span>
          )}
          {/* Refused or lost by the server: said here, where Compute was clicked; its reason under the
              bar, brought into view. */}
          {error && (
            <button
              type="button"
              className="run-issue wrong"
              onClick={() => errorRef.current?.scrollIntoView({ block: "center", behavior: "smooth" })}
              data-moves-page
              data-tip="Go to why"
            >
              <AlertCircleIcon size={14} />
              {job ? "Cannot follow or stop" : "Cannot start"}
            </button>
          )}
          {!running && wrong > 0 && (
            <button
              type="button"
              className="run-issue wrong"
              onClick={(event) => toFirstWrong(event, refused?.show)}
              data-moves-page
              data-tip="Go to the first"
            >
              <AlertCircleIcon size={14} />
              {plural(wrong, "value")} to fix
            </button>
          )}
          {running && (
            <button
              type="button"
              className="secondary large"
              onClick={stop}
              disabled={job.stopping}
              data-tip={`Stop now\n${whole?.stop ?? "What finished is kept"}`}
            >
              {job.stopping ? (
                <>
                  <span className="spinner" /> Stopping…
                </>
              ) : (
                <>
                  <StopIcon size={14} /> Stop
                </>
              )}
            </button>
          )}
          {actions?.({ blocked, wrong: wrong > 0, running })}
          <button type="button" className="large" onClick={compute} disabled={running || blocked || starting}>
            {starting ? (
              <>
                <span className="spinner" /> Starting…
              </>
            ) : queued ? (
              <>
                <span className="spinner" /> Queued…
              </>
            ) : running ? (
              <>
                <span className="spinner" /> {runningWord}…
              </>
            ) : (
              <>
                <PlayIcon size={15} /> {job || made ? `${label} again` : label}
              </>
            )}
          </button>
        </div>
      </div>

      {error && (
        <div className="run-error" ref={errorRef}>
          <Failed title={job ? "Cannot follow or stop the job" : "Cannot start the job"}>{error}</Failed>
        </div>
      )}

      {failed > 0 && job && (
        <Card className="run-errors">
          <strong>{errorsTitle(job.errors, item, items)}</strong>
          {/* sigpipe's refusal its words alone; a failure its type, its traceback folded. */}
          {job.errors.map((e, i) =>
            isRefusal(e) ? (
              <p key={i} className="run-refusal">
                {xmidText(e.xmid_m)}: {e.message}
              </p>
            ) : (
              <details key={i} className="fold">
                <summary>
                  {xmidText(e.xmid_m)}, {e.error_type}: {e.message}
                </summary>
                <pre>{e.traceback}</pre>
              </details>
            ),
          )}
        </Card>
      )}
    </>
  );
}

/** `items` as a sentence's list: "a mode and a window". */
function listed(items: string[]): string {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`;
}

/** Brings the page's first wrong value into view, its field ready to be typed: a wrong field, or
 * what the server refused with no field of its own. None on the page: `show` opens where the
 * first refused is said, brought into view once drawn. */
function toFirstWrong(event: MouseEvent<HTMLElement>, show?: () => void) {
  const page = event.currentTarget.closest(".page");
  if (bringFirstWrong(page) || !show) return;
  show();
  requestAnimationFrame(() => bringFirstWrong(page));
}

/** Whether a number anywhere in `value` is NaN: a field left empty. */
function unfilled(value: unknown): boolean {
  if (typeof value === "number") return Number.isNaN(value);
  if (Array.isArray(value)) return value.some(unfilled);
  if (value && typeof value === "object") return Object.values(value).some(unfilled);
  return false;
}

/** The workers of a run bar, alike on every page: its icon, its number, its bounds on hover, its
 * `unit` (workers, or the Drawing page's cores). At most the cores the server may use (GET
 * /machine), and the job's own most (`most`: a worker a window, a chain); more than that, as
 * many, for good (more windows later do not raise them). */
export function WorkersField({
  workers,
  setWorkers,
  most,
  tip = "Windows computed in parallel",
  unit = "workers",
}: {
  workers: number;
  setWorkers: (workerCount: number) => void;
  most?: number;
  tip?: string;
  unit?: string;
}) {
  const cores = useJson<Machine>(`${API}/machine`).data?.core_count;
  const maxWorkers = cores === undefined ? most : Math.min(cores, most ?? cores);
  useEffect(() => {
    if (maxWorkers !== undefined && workers > maxWorkers) setWorkers(maxWorkers);
  }, [workers, maxWorkers, setWorkers]);
  // Its icon and its word say it as its number does: what it is, then its bounds.
  return (
    <label className="workers" data-tip={tipOf(tip, boundsOf({ min: 1, max: maxWorkers }))}>
      <CpuIcon size={15} />
      <NumberInput min={1} max={maxWorkers} value={workers} onChange={setWorkers} title={tip} whole />
      <span>{unit}</span>
    </label>
  );
}
