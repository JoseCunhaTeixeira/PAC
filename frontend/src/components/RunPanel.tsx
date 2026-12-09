import { useCallback, useEffect, useRef, useState, type MouseEvent, type ReactNode } from "react";
import { API } from "../api";
import { AlertCircleIcon, CheckIcon, PlayIcon, StopIcon } from "./icons";
import { live, runningJob, storedJobKey } from "./jobs";
import { useWrongCount } from "./numbers";
import { readStored, writeStored } from "./stored";

interface WindowError {
  xmid_m: number;
  error_type: string;
  message: string;
  traceback: string;
}

export interface Job {
  id: string;
  kind: "processing" | "inversion" | "petro_inversion" | "measuring" | "modeling" | "wavefield";
  mode?: string | null; // a processing job's mode
  target: string; // a processing job's profile, an inversion's or a measuring's run folder, a modeling's drawing, a wavefield's line
  state: "queued" | "running" | "succeeded" | "failed" | "stopped"; // queued: behind the one running
  stopping?: boolean; // a stop was asked, and the job has not ended yet
  completed: number;
  total: number;
  elapsed_s: number | null;
  error: string | null;
  errors: WindowError[];
  run?: string | null; // a processing job's run, <profile>/<run_id>, once it has ended
}

// The job a page starts, by where it posts it.
const KIND_OF: Record<string, Job["kind"]> = {
  "/run": "processing",
  "/inversion/run": "inversion",
  "/petro_inversion/run": "petro_inversion",
};

function formatDuration(durationS: number): string {
  if (durationS < 60) return `${durationS.toFixed(1)} s`;
  if (durationS < 3600) {
    const minutes = Math.floor(durationS / 60);
    const seconds = Math.round(durationS % 60);
    return `${minutes} min ${seconds} s`;
  }
  const hours = Math.floor(durationS / 3600);
  const minutes = Math.round((durationS % 3600) / 60);
  return `${hours} h ${minutes} min`;
}

function normalizeJob(j: Job): Job {
  return { ...j, errors: j.errors ?? [] };
}

/** The page's main action, in a bar that stays at the bottom of the screen: what will run
 * (`summary`), the button, the job's progress and its Stop, its result, and what to do next
 * (`after`). A page left while its job ran finds it again when it comes back. */
export function RunPanel({
  config,
  runUrl = "/run",
  kind: givenKind,
  target: givenTarget,
  itemLabel = "windows",
  itemLabelSingular = "window",
  label = "Compute",
  summary,
  missing = [],
  onStarted,
  whole,
  uncounted,
  onDone,
  onRunning,
  after,
}: {
  config: unknown;
  runUrl?: string;
  /** The job's kind and what it runs on, where its route and its config do not say them (a
   * drawing's line: its route names the drawing). */
  kind?: Job["kind"];
  target?: string;
  itemLabel?: string;
  itemLabelSingular?: string;
  label?: string;
  summary?: ReactNode;
  /** What the run still needs: the button waits for it. */
  missing?: string[];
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
}) {
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const pollRef = useRef<number | null>(null);
  // Read through a ref: pages pass a fresh callback on every render.
  const onDoneRef = useRef(onDone);
  useEffect(() => {
    onDoneRef.current = onDone;
  }, [onDone]);
  const kind = givenKind ?? KIND_OF[runUrl];
  const mode = (config as { processing?: { mode?: unknown } } | null)?.processing?.mode;
  // What the page runs on: a computing page's profile, an inversion page's run.
  const target =
    givenTarget ?? (config as { profile?: unknown; folder?: unknown } | null)?.profile ?? (config as { folder?: unknown } | null)?.folder;
  // The last job this page started, kept for this tab: found again with its result.
  const jobKey = storedJobKey(kind, mode);

  const stopPolling = () => {
    if (pollRef.current) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  };

  const poll = useCallback((id: string) => {
    stopPolling();
    pollRef.current = window.setInterval(() => {
      fetch(`${API}/jobs/${id}`)
        .then(async (res) => {
          if (!res.ok) {
            const body = await res.json().catch(() => null);
            throw new Error(body?.detail ?? `HTTP ${res.status}`);
          }
          return res.json();
        })
        .then((j: Job) => {
          const normalizedJob = normalizeJob(j);
          setJob(normalizedJob);
          if (!live(normalizedJob)) {
            stopPolling();
            onDoneRef.current?.(normalizedJob);
          }
        })
        .catch((err) => {
          setError(err instanceof Error ? err.message : String(err));
          stopPolling();
        });
    }, 1000);
  }, []);

  useEffect(() => stopPolling, []);

  // Back on the page: the job of its kind not ended (a computing page's, of its mode), its own
  // first, else the last one this page started, with its result, when it ran on what the page
  // shows.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      let found = await runningJob(kind, mode);
      const last = readStored<string>(jobKey);
      if (!found && last) {
        const res = await fetch(`${API}/jobs/${last}`).catch(() => null);
        const kept = res?.ok ? ((await res.json()) as Job) : null;
        found = kept && kept.target === target ? kept : null;
      }
      if (cancelled || !found) return;
      setJob(normalizeJob(found));
      if (live(found)) poll(found.id);
    })();
    return () => {
      cancelled = true;
    };
  }, [kind, mode, target, jobKey, poll]);

  function compute() {
    setError(null);
    setJob(null);
    stopPolling();
    fetch(`${API}${runUrl}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(config),
    })
      .then(async (res) => {
        if (res.status === 422) {
          const body = await res.json();
          const message = Array.isArray(body.detail)
            ? body.detail
                .map((e: { loc: (string | number)[]; msg: string }) => `${e.loc.slice(1).join(".")}: ${e.msg}`)
                .join("; ")
            : String(body.detail);
          throw new Error("Invalid settings: " + message);
        }
        if (!res.ok) {
          const body = await res.json().catch(() => null);
          throw new Error(body?.detail ?? `HTTP ${res.status}`);
        }
        return res.json();
      })
      .then((j: Job) => {
        const normalizedJob = normalizeJob(j);
        writeStored(jobKey, normalizedJob.id);
        setJob(normalizedJob);
        poll(normalizedJob.id);
        onStarted?.(normalizedJob);
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
  }

  // At once: what had finished kept, nothing half-written left.
  function stop() {
    if (!job) return;
    fetch(`${API}/jobs/${job.id}/stop`, { method: "POST" })
      .then((res) => (res.ok ? (res.json() as Promise<Job>) : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((j) => setJob(normalizeJob(j)))
      .catch((err) => setError(err instanceof Error ? err.message : String(err)));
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
  const wrong = Math.max(useWrongCount(), unfilled(config) ? 1 : 0);
  const blocked = missing.length > 0 || wrong > 0;
  const percent = job && job.total > 0 ? Math.round((job.completed / job.total) * 100) : 0;
  const failed = job?.errors.length ?? 0;
  // A stopped job keeps what had finished (a processing job a run only when windows had); one
  // made whole or not, nothing of its own.
  const kept = job?.state === "stopped" && !whole && job.completed > 0 && (job.kind !== "processing" || !!job.run);
  const results = job?.state === "succeeded" || kept;

  return (
    <>
      <div className="run-bar">
        <div className="run-bar-info">
          {queued ? (
            <>
              <div className="progress unknown" aria-label="Queued, not started">
                <span />
              </div>
              <span>Queued behind the job running</span>
            </>
          ) : running && uncounted ? (
            <>
              <div className="progress unknown" aria-label="Progress, not measured">
                <span />
              </div>
              <span>{uncounted(job)}</span>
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
                {itemLabel}
              </span>
            </>
          ) : (
            // The next run's settings (what it takes, the workers) always; the last run's
            // outcome under them, with its links.
            <div className="run-bar-lines">
              <div className="run-bar-next">{summary}</div>
              {job && (
                <div className="run-bar-last">
                  {job.state === "succeeded" && uncounted ? (
                    <span className="run-ok">
                      <CheckIcon size={15} />
                      Done{job.elapsed_s != null && ` in ${formatDuration(job.elapsed_s)}`}
                    </span>
                  ) : job.state === "succeeded" ? (
                    <span className={failed ? "run-warn" : "run-ok"}>
                      <CheckIcon size={15} />
                      <b>
                        {job.total - failed}/{job.total}
                      </b>{" "}
                      {itemLabel} computed{job.elapsed_s != null && ` in ${formatDuration(job.elapsed_s)}`}
                      {failed > 0 && `, ${failed} failed`}
                    </span>
                  ) : job.state === "stopped" ? (
                    <span className="run-warn">
                      <StopIcon size={13} />
                      {kept ? (
                        <>
                          Stopped: <b>{job.completed}/{job.total}</b> {itemLabel} kept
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
          {!running && wrong > 0 && (
            <button
              type="button"
              className="run-issue wrong"
              onClick={toFirstWrong}
              data-moves-page
              data-tip="Go to the first"
            >
              <AlertCircleIcon size={14} />
              {wrong} {wrong === 1 ? "value" : "values"} to fix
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
          <button type="button" className="large" onClick={compute} disabled={running || blocked}>
            {queued ? (
              <>
                <span className="spinner" /> Queued…
              </>
            ) : running ? (
              <>
                <span className="spinner" /> Computing…
              </>
            ) : (
              <>
                <PlayIcon size={15} /> {job ? `${label} again` : label}
              </>
            )}
          </button>
        </div>
      </div>

      {error && <div className="callout error run-error">{error}</div>}

      {failed > 0 && job && (
        <div className="card run-errors">
          <strong>
            {failed} {failed > 1 ? itemLabel : itemLabelSingular} failed
          </strong>
          {job.errors.map((e, i) => (
            <details key={i} className="fold">
              <summary>
                xmid {e.xmid_m.toFixed(2)}: {e.error_type}: {e.message}
              </summary>
              <pre>{e.traceback}</pre>
            </details>
          ))}
        </div>
      )}
    </>
  );
}

/** `items` as a sentence's list: "a mode and a window". */
function listed(items: string[]): string {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`;
}

/** Brings the page's first wrong number field into view, ready to be typed. */
function toFirstWrong(event: MouseEvent<HTMLElement>) {
  const first = event.currentTarget
    .closest(".page")
    ?.querySelector<HTMLInputElement>('input[aria-invalid="true"]');
  first?.scrollIntoView({ block: "center", behavior: "smooth" });
  first?.focus({ preventScroll: true });
}

/** Whether a number anywhere in `value` is NaN: a field left empty. */
function unfilled(value: unknown): boolean {
  if (typeof value === "number") return Number.isNaN(value);
  if (Array.isArray(value)) return value.some(unfilled);
  if (value && typeof value === "object") return Object.values(value).some(unfilled);
  return false;
}
