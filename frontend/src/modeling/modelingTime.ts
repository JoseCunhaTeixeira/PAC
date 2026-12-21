// How long a drawing's profile takes to model, as its Check timed it (sigpipe's check_profile): its
// duration in words, and how its runs share the cores under the Checks tab's Time to model.

import { plural } from "../kit/numbers";
import type { SchemaJob as Job, SchemaModelingRound as ModelingRound, SchemaModelingTime as ModelingTime } from "../schema";

// Each unit a duration is said in, from the smallest, and the longest it says (s).
const DURATION_UNITS: [unit: string, seconds: number, longest: number][] = [
  ["s", 1, 90],
  ["min", 60, 90 * 60],
  ["h", 3_600, 48 * 3_600],
  ["days", 86_400, Infinity],
];

/** `seconds` as one reads a modeling's time: in seconds under 90 s, minutes under 90 min, hours
 * under 48 h, else days; two figures under ten, whole past it. */
export function durationText(seconds: number): string {
  const [unit, size] = DURATION_UNITS.find(([, , longest]) => seconds < longest) ?? DURATION_UNITS[3];
  const value = seconds / size;
  return `${value < 10 ? value.toPrecision(2) : Math.round(value)} ${unit}`;
}

/** How a modeling's runs share the cores and how long the meshing took, under Time to model: each
 * round of runs, the last ones split over the cores with Open MPI (`mpi`), else one core a run;
 * the meshing alone where every run is modeled already. */
export function timeDetails(time: ModelingTime, mpi: boolean): string {
  const meshing = `Meshing took ${durationText(time.preparing_s)}.`;
  if (time.rounds.length === 0) return meshing;
  const rounds = mpi
    ? time.rounds.map((round, index) => roundText(round, index > 0 && index === time.rounds.length - 1)).join(", then ")
    : "one core per run, because Open MPI is missing and a run cannot be split";
  return `${rounds[0].toUpperCase()}${rounds.slice(1)}. ${meshing}`;
}

/** A round of a modeling in words: how many runs at a time, a core each, or its runs split over the
 * cores (`last`: after the others). */
function roundText(round: ModelingRound, last: boolean): string {
  const atOnce = round.processes.length;
  if (round.processes.every((processes) => processes === 1)) return `${plural(atOnce, "run")} at a time, one core each`;
  const cores = round.processes.reduce((sum, processes) => sum + processes, 0);
  return `${last ? "the last " : ""}${plural(atOnce * round.round_count, "run")} split over the ${cores} cores`;
}

/** The Check's button while it runs (`job`: its job, once accepted): queued behind the job
 * running, or its steps done of their total once counted. */
export function checkingText(job: Job | null): string {
  if (job?.state === "queued") return "Queued…";
  return job && job.total > 0 ? `Checking ${job.completed}/${job.total}` : "Checking…";
}
