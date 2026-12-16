import { metresText, samePosition } from "./kit/numbers";

/** An answer to the assistant's question, as the choosing page gives it: a set's row kept, the
 * picks inverted with the windows left out, or text typed. */
export type Answer =
  | { kind: "row"; number: number; label: string }
  | { kind: "invert"; leftOutM: number[] }
  | { kind: "typed"; text: string };

/** The message `answer` sends in the chat, for the assistant to read: "Row 2: 9 receivers",
 * "Invert, leaving out 39 m and 42 m" (every window left out, by its middle, along the line),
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
    if (clicked[place] ?? leftOutM.some((leftM) => samePosition(leftM, placeM))) places.add(place);
  });
  return places;
}

/** "a", "a and b", "a, b and c". */
function listed(items: string[]): string {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}
