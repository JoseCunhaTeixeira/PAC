// The agent's steps in words, as the chat page lists them: each of PACo's tools by its label
// when done, under way, and failed or refused, {name} standing for the call's argument of that
// name (UNGIVEN's word where the call gives none).

const LABELS: Record<string, readonly [string, string, string]> = {
  profiles: ["Listed the profiles", "Listing the profiles", "List the profiles"],
  settings: [
    "Read the settings for {mode} processing",
    "Reading the settings for {mode} processing",
    "Read the settings for {mode} processing",
  ],
  start: ["Started processing {profile}", "Starting processing {profile}", "Start processing {profile}"],
  keep: ["Kept your row", "Keeping your row", "Keep your row"],
  ask_again: ["Asked the step again", "Asking the step again", "Ask the step again"],
  give: ["Used your settings", "Using your settings", "Use your settings"],
  fix_picks: ["Fixed the picks", "Fixing the picks", "Fix the picks"],
  invert: ["Inverted the profile", "Inverting the profile", "Invert the profile"],
  run_status: ["Followed the run's progress", "Following the run's progress", "Follow the run's progress"],
  stop_run: ["Stopped the run", "Stopping the run", "Stop the run"],
  runs: ["Listed the runs of {profile}", "Listing the runs of {profile}", "List the runs of {profile}"],
  invert_petro: [
    "Ran the petrophysical inversion",
    "Running the petrophysical inversion",
    "Run the petrophysical inversion",
  ],
  guide: ["Read PAC's guide for {page}", "Reading PAC's guide for {page}", "Read PAC's guide for {page}"],
};
const UNGIVEN: Record<string, string> = { profile: "a profile", mode: "any", page: "a page" };

/** A step as the page shows it: done, under way, or not done (refused or failed). */
export type StepState = "done" | "running" | "refused" | "failed";

/** Tool `tool`'s step in `state`, called with `args` (its arguments, the JSON object PACo's loop
 * reports); the tool's name for a tool without a label. */
export function stepLabel(tool: string, args: string, state: StepState): string {
  const labels = LABELS[tool];
  if (!labels) return tool;
  const given = argumentsOf(args);
  return labels[state === "done" ? 0 : state === "running" ? 1 : 2].replace(/\{(\w+)\}/g, (_, name: string) => {
    const value = given[name];
    return typeof value === "string" && value ? value : UNGIVEN[name];
  });
}

/** A call's arguments; none where they are not a JSON object (a model may send anything). */
function argumentsOf(text: string): Record<string, unknown> {
  try {
    const parsed: unknown = JSON.parse(text || "{}");
    return typeof parsed === "object" && parsed !== null ? (parsed as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}
