import { useEffect, useState } from "react";
import { API, fetchJson } from "../api";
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

/** What holds run `folder` (null: nothing, or not known yet), asked every HOLD_EVERY_MS and at
 * once at each `version`: a page's own job ended, none said of it until the answer comes. A
 * failed ask keeps the last answer. */
export function useRunHold(folder: string, version: unknown = 0): RunHolder | null {
  const [answer, setAnswer] = useState<{ folder: string; version: unknown; holder: RunHolder | null } | null>(null);
  useEffect(() => {
    if (!folder) return;
    let cancelled = false;
    const ask = () =>
      fetchJson<RunHold>(`${API}/runs/${encodeURIComponent(folder)}/hold`).then(
        (hold) => {
          if (!cancelled) setAnswer({ folder, version, holder: hold.holder });
        },
        () => undefined,
      );
    void ask();
    const timer = window.setInterval(() => void ask(), HOLD_EVERY_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [folder, version]);
  return answer !== null && answer.folder === folder && answer.version === version ? answer.holder : null;
}

/** A run held, said in its page's note: what holds it, `meanwhile` (what shows while it does),
 * and that nothing changes it until it ends. */
export function holdSaid(holder: RunHolder, meanwhile?: string): string {
  return `${HOLDS[holder].doing}. ${meanwhile ? `${meanwhile} ` : ""}Picking, measuring and inversion wait for its end.`;
}

/** What a section not saved says while the run is held: it shows once its holder ends. */
export const shownAtEnd = (holder: RunHolder) => `Shown when ${HOLDS[holder].ending} ends.`;

/** What a page's job waits for while the run is held (RunPanel's missing). */
export const holderEnd = (holder: RunHolder) => `${HOLDS[holder].ending}'s end`;
