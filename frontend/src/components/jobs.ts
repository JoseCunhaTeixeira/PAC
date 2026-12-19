import { API, fetchJson, Refused } from "../api";
import type { SchemaJob as Job, SchemaJobKind as JobKind, SchemaWindowError as WindowError } from "../schema";
import { readStored } from "../kit/stored";

// PAC's jobs as the pages start and follow them: a job of a kind started at its route, followed
// to its end, and found again by a page left while it ran.

/** Whether `job` has not ended: queued behind the one running, or running. */
export function live(job: Job): boolean {
  return job.state === "queued" || job.state === "running";
}

/** Where a job of `kind` is started: POST its request there. */
export const jobUrl = (kind: JobKind) => `${API}/jobs/${kind}`;

/** Where this tab keeps the last job a page of `kind` started (a computing page's, of `mode`). */
export function storedJobKey(kind: JobKind, mode?: unknown): string {
  return `pac.job.${kind}.${typeof mode === "string" ? mode : "any"}`;
}

/** The job of `kind` not ended yet (a processing job, of `mode` when given), or null: the one
 * this tab's page started last when it is one of them, else the one running, else the first
 * queued. */
export async function runningJob(kind: JobKind, mode?: unknown): Promise<Job | null> {
  const jobs = (await fetchJson<Job[]>(`${API}/jobs`).catch(() => [] as Job[])).filter(
    (one) => one.kind === kind && live(one) && (mode === undefined || one.mode === mode),
  );
  const own = readStored<string>(storedJobKey(kind, mode));
  return jobs.find((one) => one.id === own) ?? jobs.find((one) => one.state === "running") ?? jobs[0] ?? null;
}

/** Call `ask` at once, then `everyMs` after each of its answers (never two at once, a slow answer
 * waited for), until stopped. Returns what stops it. */
export function askedEvery(ask: () => Promise<unknown>, everyMs: number): () => void {
  let stopped = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const asking = () => {
    void ask()
      .catch(() => undefined)
      .then(() => {
        if (!stopped) timer = setTimeout(asking, everyMs);
      });
  };
  asking();
  return () => {
    stopped = true;
    clearTimeout(timer);
  };
}

/** Ask `url()` for what it answers, `everyMs` after the last answer (never two questions at once),
 * each answer to `onAnswer`, until it has ended (`onAnswer` returns true) or the server refuses
 * (a 4xx, `onLost` with its refusal: gone). A question unanswered (the backend away) or failed on
 * the way (a 5xx: the server's, a forward's or a proxy's, passing) is asked again. Returns what
 * stops following it. */
export function follow<T>(
  url: () => string,
  everyMs: number,
  onAnswer: (answer: T) => boolean,
  onLost: (refused: Refused) => void,
): () => void {
  let stopped = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  const stop = () => {
    stopped = true;
    clearTimeout(timer);
  };
  const next = () => {
    timer = setTimeout(ask, everyMs);
  };
  function ask() {
    fetchJson<T>(url()).then(
      (answer) => {
        if (stopped) return;
        if (onAnswer(answer)) stop();
        else next();
      },
      (error) => {
        if (stopped) return;
        if (error instanceof Refused && error.status < 500) {
          stop();
          onLost(error);
        } else next();
      },
    );
  }
  next();
  return stop;
}

/** Follow job `id`, asked every `everyMs`, to its end: `onUpdate` with it at each answer while it
 * has not ended, `onEnd` with it ended, or `onLost` with why the backend no longer gives it
 * (restarted: it forgot its jobs). Returns what stops following it. */
export function followJob(
  id: string,
  everyMs: number,
  onEnd: (job: Job) => void,
  onLost: (why: string) => void,
  onUpdate: (job: Job) => void = () => undefined,
): () => void {
  return follow<Job>(
    () => `${API}/jobs/${id}`,
    everyMs,
    (job) => {
      if (live(job)) {
        onUpdate(job);
        return false;
      }
      onEnd(job);
      return true;
    },
    (refused) => onLost(refused.message),
  );
}

/** sigpipe's refusal of a window (what its data or settings cannot give), said so by the code that
 * caught it, not a failure. */
export const isRefusal = (error: WindowError) => error.refused;

/** A job's windows that did not end well, counted by kind: "2 refused, 1 failed". */
export function notDoneText(errors: WindowError[]): string {
  const refused = errors.filter(isRefusal).length;
  const failed = errors.length - refused;
  return [refused > 0 && `${refused} refused`, failed > 0 && `${failed} failed`].filter(Boolean).join(", ");
}

/** The title of a job's list of `errors`, its items named `item` (one) or `items`: "1 window
 * refused", "2 windows failed", "2 windows: 1 refused, 1 failed". */
export function errorsTitle(errors: WindowError[], item: string, items: string): string {
  const noun = errors.length > 1 ? items : item;
  const refused = errors.filter(isRefusal).length;
  if (refused === errors.length) return `${errors.length} ${noun} refused`;
  if (refused === 0) return `${errors.length} ${noun} failed`;
  return `${errors.length} ${noun}: ${notDoneText(errors)}`;
}
