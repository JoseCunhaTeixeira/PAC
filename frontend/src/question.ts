import { metresText, plural } from "./kit/numbers";
import { sameXmid } from "./processing/picking";
import type { SchemaAnswering as Answering, SchemaLowered as Lowered, SchemaWindowState as WindowState } from "./schema";

/** An answer to the assistant's question, as the choosing page gives it: a set's row kept, the
 * picks inverted with the windows left out, or text typed. */
export type Answer =
  | { kind: "row"; number: number; label: string }
  | { kind: "invert"; leftOutM: number[] }
  | { kind: "typed"; text: string };

/** The message `answer` sends in the chat, for the assistant to read: "Row 2: 9 receivers",
 * "Invert, leaving out 39 m and 42 m" (every window left out, by its middle, along the profile),
 * "Invert, leaving none out", or the text typed, trimmed. */
export function answerText(answer: Answer): string {
  switch (answer.kind) {
    case "row":
      return `Row ${answer.number}: ${answer.label}`;
    case "invert": {
      const windows = [...answer.leftOutM].sort((a, b) => a - b).map(metresText);
      return windows.length === 0 ? "Invert, leaving none out" : `Invert, leaving out ${listed(windows)}`;
    }
    case "typed":
      return answer.text.trim();
  }
}

/** What `answer` to the question `question` (its file, the chat's question event's text, as PACo
 * gave it) names for PACo's tools to check: the row kept, or the windows left out; a remark its
 * question alone. */
export function answeringOf(question: string, answer: Answer): Answering {
  switch (answer.kind) {
    case "row":
      return { question, row: answer.number };
    case "invert":
      return { question, left_out_m: answer.leftOutM };
    case "typed":
      return { question };
  }
}

/** The places (indexes of `placesM`) of the windows left out: those the question leaves out
 * (`leftOutM`, by their middles), as the user's clicks (`clicked`: by place, left out or not)
 * change them. */
export function leftOutPlaces(
  placesM: readonly number[],
  leftOutM: readonly number[],
  clicked: Readonly<Record<number, boolean>>,
): Set<number> {
  const places = new Set<number>();
  placesM.forEach((placeM, place) => {
    if (clicked[place] ?? leftOutM.some((leftM) => sameXmid(leftM, placeM))) places.add(place);
  });
  return places;
}

/** A window's check at the picks: its verdict and what PACo's checks found (a WindowState's). */
type Judged = Pick<WindowState, "verdict" | "marks">;

// A curve picked by hand once PACo checked it: the user's, passed, as PACo judges it (its
// BY_HAND: a curve saved after its checks).
export const PICKED_BY_YOU: Judged = { verdict: "passed", marks: [{ check: "by_hand", said: "Picked by you", refuses: false }] };
// A window whose curve PACo checked is gone (deleted by hand): no curve, as PACo says one.
export const NO_CURVE: Judged = { verdict: "refused", marks: [{ check: "no_curve", said: "No curve picked.", refuses: true }] };

/** A window's check as the picks show it (`judged`; undefined, none): its badge, Refused or
 * Marked, and its hover's lines, what it is and then each mark's own; a curve picked by hand its
 * mark alone. */
export function windowCheck(judged: Judged | undefined): { badge: "Refused" | "Marked" | null; lines: string[] } {
  if (judged === undefined) return { badge: null, lines: [] };
  const byHand = judged.marks.find((mark) => mark.check === "by_hand");
  if (byHand !== undefined) return { badge: null, lines: [byHand.said] };
  const said = judged.marks.map((mark) => mark.said);
  switch (judged.verdict) {
    case "refused":
      return { badge: "Refused", lines: ["Refused", ...said] };
    case "marked":
      return { badge: "Marked", lines: ["Marked", ...said] };
    case "passed":
      return { badge: null, lines: ["Passed", ...said] };
  }
}

/** "a", "a and b", "a, b and c". */
function listed(items: string[]): string {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/** The row of a set (`question`) a step's line of a run's history kept (`line`: at the step's
 * title, the row's label its what); null where it names none. */
export function keptRow(
  question: { title: string; rows: { label: string }[] },
  line: { where: string; said: string },
): number | null {
  const found = line.where === question.title ? question.rows.findIndex((row) => row.label === line.said) : -1;
  return found < 0 ? null : found;
}

/** A missing picture's hover: why its window failed (`error`, PACo's), else why none is there: a
 * set's row with no window at the place (past the profile's end, or no shot in its range), or a
 * window of the picks (`picks`) that failed. */
export function noPictureTip(error: string | null | undefined, picks: boolean): string {
  if (error) return `Failed: ${error}`;
  return picks ? "This window failed: it has no image" : "No window of this row here";
}

// The places a hover names at most, the others counted.
const HOVER_PLACE_COUNT = 3;

/** The chip of a set imaged with a lower segment selection than the profile's: the row it was made
 * with, and on hover the profile's threshold, in how many windows it kept no segment and where (a
 * few places at most). */
export function loweredChip(lowered: Lowered): { text: string; tip: string } {
  const counted = `This set only: threshold ${lowered.threshold} kept no segment in ${lowered.failed_count} of ${plural(lowered.window_count, "window")}`;
  const places = lowered.failed_m.map((placeM) => metresText(placeM));
  const named = places.slice(0, HOVER_PLACE_COUNT);
  const others = places.length - named.length;
  const where = others > 0 ? `${named.join(", ")} and ${plural(others, "other")}` : listed(named);
  return {
    text: `Segment selection ${lowered.row.label.toLowerCase()}`,
    tip: places.length > 0 ? `${counted}\nAt xmid ${where}` : counted,
  };
}
