import { API } from "../api";
import type { Job } from "./RunPanel";
import { readStored } from "./stored";

// PAC's jobs as the pages find them again: a page left while its job ran shows it on its return.

/** Whether `job` has not ended: queued behind the one running, or running. */
export function live(job: Job): boolean {
  return job.state === "queued" || job.state === "running";
}

/** Where this tab keeps the last job a page of `kind` started (a computing page's, of `mode`). */
export function storedJobKey(kind: Job["kind"], mode?: unknown): string {
  return `pac.job.${kind}.${typeof mode === "string" ? mode : "any"}`;
}

/** The job of `kind` not ended yet (a processing job, of `mode` when given), or null: the one
 * this tab's page started last when it is one of them, else the one running, else the first
 * queued. */
export async function runningJob(kind: Job["kind"], mode?: unknown): Promise<Job | null> {
  try {
    const res = await fetch(`${API}/jobs`);
    if (!res.ok) return null;
    const jobs = ((await res.json()) as Job[]).filter(
      (one) => one.kind === kind && live(one) && (mode === undefined || one.mode === mode),
    );
    const own = readStored<string>(storedJobKey(kind, mode));
    return jobs.find((one) => one.id === own) ?? jobs.find((one) => one.state === "running") ?? jobs[0] ?? null;
  } catch {
    return null;
  }
}

/** Follow job `id`, asked every `everyMs`, to its end: `onEnd` with it ended, or `onLost` with
 * why the backend no longer gives it (restarted: it forgot its jobs). A question unanswered (the
 * backend away) is asked again. Returns what stops following it. */
export function followJob(
  id: string,
  everyMs: number,
  onEnd: (job: Job) => void,
  onLost: (why: string) => void,
): () => void {
  const timer = setInterval(() => {
    fetch(`${API}/jobs/${id}`)
      .then(async (res) => {
        if (!res.ok) {
          const body = (await res.json().catch(() => null)) as { detail?: string } | null;
          clearInterval(timer);
          onLost(body?.detail ?? `HTTP ${res.status}`);
          return;
        }
        const job = (await res.json()) as Job;
        if (live(job)) return;
        clearInterval(timer);
        onEnd(job);
      })
      .catch(() => undefined);
  }, everyMs);
  return () => clearInterval(timer);
}
