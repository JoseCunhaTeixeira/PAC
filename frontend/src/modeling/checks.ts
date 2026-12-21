// The Drawing page's Check as its tab shows it (sigpipe's check_profile, PAC's check job): its checks
// sorted by what they found, the tab's mark, the shots that fail (red on the section), what to
// change in the page's words, the request a Check answers, and its button while it runs.

import type { SchemaCheck as Check, SchemaCheckPhase as CheckPhase, SchemaJob as Job } from "../schema";

// The order the tab lists the checks in: those that fail, then those that warn, then the others.
const RANKS: Record<Check["verdict"], number> = { fails: 0, warns: 1, holds: 2 };

// What to change where a check fails or warns, by its field's label (sigpipe's sentences say what
// was found, the page what to change). Time to model's tip is in its own sentence.
const ADVICE: Partial<Record<string, Partial<Record<Check["verdict"], string>>>> = {
  "Mesh resolution": { fails: "Raise Points per wavelength." },
  "Element shapes": { fails: "Smooth the drawn shapes where they have sharp corners or thin slivers." },
  "Time step": { fails: "Type a smaller Time step, or leave it empty." },
  Edges: { fails: "Raise Thickness.", warns: "Set Absorbed by to C-PML or Stacey." },
};

/** `checks` as the tab lists them: those that fail, then those that warn, then those that hold,
 * each kept in its order. */
export const sortedChecks = (checks: readonly Check[]): Check[] =>
  [...checks].sort((one, other) => RANKS[one.verdict] - RANKS[other.verdict]);

/** The mark on the tab's name: "fails" where a check fails, "warns" where one warns, none where
 * every one holds. */
export function checksMark(checks: readonly Check[]): "fails" | "warns" | null {
  if (checks.some((one) => one.verdict === "fails")) return "fails";
  return checks.some((one) => one.verdict === "warns") ? "warns" : null;
}

/** The shots (from 0) the failing checks name: drawn red on the section. */
export const failingShots = (checks: readonly Check[]): Set<number> =>
  new Set(checks.filter((one) => one.verdict === "fails").flatMap((one) => one.shot_indices));

/** What to change for `check`, in the page's words: none where it holds, or for the checks that
 * say it in their own sentence. */
export const adviceOf = (check: Check): string | null => ADVICE[check.name]?.[check.verdict] ?? null;

/** `value` as JSON whatever order its objects' fields come in, what is listed in its order. */
const sortedJson = (value: unknown): string =>
  JSON.stringify(value, (_key, held: unknown) =>
    held !== null && typeof held === "object" && !Array.isArray(held)
      ? Object.fromEntries(Object.entries(held).sort(([one], [other]) => (one < other ? -1 : 1)))
      : held,
  );

/** The request a Check answers, as JSON: the drawing, its profile and the cores, whichever shot is
 * chosen (a Check meshes every shot's run), whatever order their fields come in (a shape as the
 * page draws it and as the server reads it back). */
export const checkedRequest = <Request extends { shot: number }>(request: Request): string =>
  sortedJson({ ...request, shot: undefined });

/** What a Check counts while it runs, on its button: its shots meshed, then its modeling's trials. */
const PHASE_WORDS: Record<CheckPhase, string> = { meshing: "Meshing", timing: "Timing" };

/** The Check's button while it runs (`job`: its job, once accepted): queued behind the job
 * running, then its phase and its steps done of their total once counted. */
export function checkingText(job: Job | null): string {
  if (job?.state === "queued") return "Queued…";
  return job?.phase ? `${PHASE_WORDS[job.phase]} ${job.completed}/${job.total}` : "Checking…";
}
