// How long a drawing's line takes to make, as its Check timed it (sigpipe's time_line): said in
// the run bar, with how its shots share the cores on hover.

import { plural } from "../kit/numbers";
import type { SchemaJob as Job, SchemaMakingRound as MakingRound, SchemaMakingTime as MakingTime } from "../schema";

// Each unit a duration is said in, from the smallest, and the longest it says (s).
const DURATION_UNITS: [unit: string, seconds: number, longest: number][] = [
  ["s", 1, 90],
  ["min", 60, 90 * 60],
  ["h", 3_600, 48 * 3_600],
  ["days", 86_400, Infinity],
];

/** `seconds` as one reads a making's time: in seconds under 90 s, minutes under 90 min, hours
 * under 48 h, else days; two figures under ten, whole past it. */
export function durationText(seconds: number): string {
  const [unit, size] = DURATION_UNITS.find(([, , longest]) => seconds < longest) ?? DURATION_UNITS[3];
  const value = seconds / size;
  return `${value < 10 ? value.toPrecision(2) : Math.round(value)} ${unit}`;
}

/** A making's time in the run bar (`said`) and its hover's lines (`tip`): the shots made
 * already, how the others share the cores round after round (split with MPI, `mpi`; a core each
 * without), and the meshing's time. */
export function makingTimeText(time: MakingTime, mpi: boolean): { said: string; tip: string } {
  const shots = time.run_count + time.kept_count;
  const lines = [
    time.run_count === 0
      ? "Every shot made already: read, not made again"
      : time.kept_count > 0 && `${time.kept_count} of ${plural(shots, "shot")} made already`,
    time.rounds.map((made, index) => roundText(made, index === 0)).join(", then "),
    `Meshing ${durationText(time.preparing_s)}`,
    !mpi && "No MPI: a core a shot",
  ];
  return { said: `About ${durationText(time.duration_s)}`, tip: lines.filter(Boolean).join("\n") };
}

/** A round of a making in words: its shots a core each and how many at a time (`first`: the
 * making's first round, its shots named), or its shots sharing the cores. */
function roundText(made: MakingRound, first: boolean): string {
  const count = made.processes.length * made.round_count;
  const cores = made.processes.reduce((sum, processes) => sum + processes, 0);
  const shots = first ? plural(count, "shot") : String(count);
  if (made.processes.some((processes) => processes > 1)) return `${shots} sharing the ${cores} cores`;
  if (!first) return `${shots} a core each`;
  return `${shots} a core each, ${made.processes.length === 1 ? "one" : made.processes.length} at a time`;
}

/** The Check's button while it runs (`job`: its timing, once started): queued behind the job
 * running, or its steps done of their total once counted. */
export function checkingText(job: Job | null): string {
  if (job?.state === "queued") return "Queued…";
  return job && job.total > 0 ? `Checking ${job.completed}/${job.total}` : "Checking…";
}
