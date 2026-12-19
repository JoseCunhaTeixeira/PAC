import { useEffect, useState } from "react";
import { API, fetchJson, Refused } from "../api";
import { askedEvery } from "../components/jobs";
import type { Tone } from "../kit/kit";
import type { SchemaRunHold as RunHold, SchemaRunHolder as RunHolder } from "../schema";

// What holds a run while it changes it (PAC's /runs/{run}/hold): sigpipe's line runner computing
// it, or PAC's job working on it. The pages that change a run (picking, the inversions,
// Visualization's Measure) ask it again and again: frozen while it holds the run, free again as it
// ends, without a reload; the server refuses what would change the run meanwhile.

/** How often a run's page asks what holds it, and reads a held run again (its card, the tab's
 * overview, the runs): each window shown as it finishes, each page free again as the job ends. */
export const HOLD_EVERY_MS = 3_000;

/** Each holder in words: what it does with the run, and what ends it. */
const HOLDS: Record<RunHolder, { doing: string; ending: string }> = {
  computing: { doing: "Being computed", ending: "the run" },
  inversion: { doing: "In use by an inversion job", ending: "the job" },
  petro_inversion: { doing: "In use by a petrophysical inversion job", ending: "the job" },
  measuring: { doing: "In use by a measuring job", ending: "the job" },
};

/** What a run's page knows of what holds it: a holder, or the run erased (in another tab, or by
 * another program): nothing of it left to show or change. */
export type RunState = RunHolder | "erased";

/** What holds run `folder` (null: nothing, or not known yet), asked HOLD_EVERY_MS after each answer
 * and at once at each `version`: a page's own job ended, none said of it until the answer comes;
 * "erased" once the server has no such run, asked no more. A failed ask keeps the last answer. */
export function useRunHold(folder: string, version: unknown = 0): RunState | null {
  const [answer, setAnswer] = useState<{ folder: string; version: unknown; holder: RunState | null } | null>(null);
  useEffect(() => {
    if (!folder) return;
    let cancelled = false;
    let erased = false;
    const ask = async () => {
      if (erased) return;
      await fetchJson<RunHold>(`${API}/runs/${encodeURIComponent(folder)}/hold`).then(
        (hold) => {
          if (!cancelled) setAnswer({ folder, version, holder: hold.holder });
        },
        (err: unknown) => {
          if (!(err instanceof Refused) || err.status !== 404) return;
          erased = true;
          if (!cancelled) setAnswer({ folder, version, holder: "erased" });
        },
      );
    };
    const stop = askedEvery(ask, HOLD_EVERY_MS);
    return () => {
      cancelled = true;
      stop();
    };
  }, [folder, version]);
  return answer !== null && answer.folder === folder && answer.version === version ? answer.holder : null;
}

/** While a job holds the run (`held`): `read` every HOLD_EVERY_MS, then once more and `ended` as
 * the hold ends. A page reads the run again so: its windows as they finish, the run as it ended.
 * Both stable (useCallback). */
export function useReadWhileHeld(held: boolean, read: () => void, ended?: () => void): void {
  useEffect(() => {
    if (!held) return;
    const timer = window.setInterval(read, HOLD_EVERY_MS);
    return () => {
      window.clearInterval(timer);
      read();
      ended?.();
    };
  }, [held, read, ended]);
}

/** A run held, said in its page's note: what holds it, `meanwhile` (what shows while it does),
 * and that nothing changes it until it ends; an erased run, that it is gone, and to choose
 * another where its page has runs to choose (`choosing`). */
export function holdSaid(holder: RunState, { meanwhile, choosing = false }: { meanwhile?: string; choosing?: boolean } = {}): string {
  if (holder === "erased") return choosing ? "This run was erased. Choose another." : "This run was erased.";
  return `${HOLDS[holder].doing}. ${meanwhile ? `${meanwhile} ` : ""}Picking, measuring and inversion wait for its end.`;
}

/** The note's tone: an erased run a warning, a run held news. */
export const holdTone = (holder: RunState): Tone => (holder === "erased" ? "warn" : "info");

/** What a section not saved says while the run is held: it shows once its holder ends. */
export const shownAtEnd = (holder: RunState) => (holder === "erased" ? "The run was erased." : `Shown when ${HOLDS[holder].ending} ends.`);

/** What a page's job waits for while the run is held (RunPanel's missing): an erased run, a run. */
export const holderEnd = (holder: RunState) => (holder === "erased" ? "a run" : `${HOLDS[holder].ending}'s end`);
