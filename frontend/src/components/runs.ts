import { API } from "../api";
import { plural } from "../kit/numbers";
import { useJson } from "../kit/useJson";
import type { SchemaProfileRuns as ProfileRuns, SchemaRunEnd as RunEnd, SchemaRunEntry as RunEntry } from "../schema";

// The runs a page chooses from, in either app: their list, how a selector and a run's header say
// each, and which one a page works on.

/** The runs to choose from (RunSelect's), read again at each `version` (a job holding the chosen
 * run ended: its state and windows as they are now). */
export function useRuns(version: unknown = 0) {
  return useJson<ProfileRuns[]>(`${API}/runs`, version);
}

/** A run's start, as its selector and header show it: "26 Sep 2026, 15:13"; to the second with
 * `seconds` ("26 Sep 2026, 15:13:05"). */
export function runDate(iso: string, seconds = false): string {
  const date = new Date(iso);
  return date.toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    ...(seconds && { second: "2-digit" }),
  });
}

/** A run's state in words where it is not one that completed: being computed, stopped, failed,
 * or ended without a word (its end never written, nothing computing it: its process killed). */
export function runState(beingComputed: boolean, ended: RunEnd | null | undefined): string | null {
  if (beingComputed) return "being computed";
  return ended === "completed" ? null : (ended ?? "ended unexpectedly");
}

/** A run in a selector: when (to the second with `seconds`), how many windows, its state where it
 * did not complete (runState), whether the AI agent's line replaced it; a run being computed, its
 * windows so far (its folder alone until its run.json is written). */
export function runLabel(run: RunEntry, seconds = false): string {
  if (run.being_computed && run.started_at === null) return `${run.folder} · being computed`;
  if (run.to_convert || run.started_at === null) return `${run.folder} · from an earlier PAC, to convert`;
  const windows = `${plural(run.window_count, "window")} of ${run.window_receiver_count} receivers${run.being_computed ? " so far" : ""}`;
  const state = runState(run.being_computed, run.ended);
  return `${runDate(run.started_at, seconds)} · ${windows}${state ? ` · ${state}` : ""}${run.replaced ? " · replaced" : ""}`;
}

/** The runs of a selector, each its runLabel; to the second where two read the same to the minute. */
export function runLabels(runs: RunEntry[]): string[] {
  const labels = runs.map((run) => runLabel(run));
  const twice = (label: string) => labels.filter((one) => one === label).length > 1;
  return runs.map((run, i) => (twice(labels[i]) ? runLabel(run, true) : labels[i]));
}

/** How a run that did not complete ended (`ended`, its manifest's: null, its end never written;
 * `error`, a failed run's), its finished windows kept; null for one that completed. Not for a
 * run being computed, whose end is not yet. */
export function runEnded(ended: RunEnd | null, error: string | null | undefined): string | null {
  if (ended === "completed") return null;
  const how =
    ended === "failed"
      ? `Failed${error ? ` (${error})` : ""}`
      : ended === "stopped"
        ? "Stopped before its end"
        : "Ended unexpectedly. Its process was killed";
  return `${how}. The windows that finished are kept.`;
}

// A profile's records shown alone, no run of it chosen.
export const RECORDS_ONLY = "";

/** The newest run of `profiles`, a run to convert never; undefined without one. */
export function newestRun(profiles: ProfileRuns[]): RunEntry | undefined {
  const readable = (run: RunEntry): run is RunEntry & { started_at: string } =>
    !run.to_convert && run.started_at !== null;
  return profiles
    .flatMap((one) => one.runs)
    .filter(readable)
    .sort((a, b) => b.started_at.localeCompare(a.started_at))[0];
}

/** The run a page works on: `folder` once chosen, listed or not (one erased since is said so on
 * its page, none other opened), else the newest run (none: undefined). */
export function chosenOrNewest(profiles: ProfileRuns[], folder: string): string | undefined {
  return folder || newestRun(profiles)?.folder;
}

/** What Visualization shows once run `folder` is erased: its profile's next run, else its
 * records alone (a profile with records), else, the profile leaving the list, the newest run of
 * the others (none: the first one's records). */
export function afterErasing(profiles: ProfileRuns[], folder: string): { profile: string; run: string } {
  const owner = profiles.find((one) => one.runs.some((run) => run.folder === folder));
  const next = owner?.runs.find((run) => run.folder !== folder);
  if (owner && (next || owner.record_kind !== null)) return { profile: owner.profile, run: next?.folder ?? RECORDS_ONLY };
  const others = profiles.filter((one) => one !== owner);
  const newest = newestRun(others);
  const shown = others.find((one) => newest !== undefined && one.runs.includes(newest)) ?? others[0];
  return { profile: shown?.profile ?? "", run: newest?.folder ?? RECORDS_ONLY };
}
