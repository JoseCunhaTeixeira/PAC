import { metresText } from "./kit/numbers";

/** An answer to the assistant's question, as the choosing page gives it: a set's row kept, the
 * picks inverted with the windows left out, or text typed. */
export type Answer =
  | { kind: "row"; number: number; label: string }
  | { kind: "invert"; leftOutM: number[] }
  | { kind: "typed"; text: string };

/** The message `answer` sends in the chat, for the assistant to read: "Row 2: 9 receivers",
 * "Invert", "Invert, leaving out 39 m and 42 m" (the windows by their middles, along the line),
 * or the text typed, trimmed. */
export function answerText(answer: Answer): string {
  switch (answer.kind) {
    case "row":
      return `Row ${answer.number}: ${answer.label}`;
    case "invert": {
      const windows = [...answer.leftOutM].sort((a, b) => a - b).map(metresText);
      return windows.length === 0 ? "Invert" : `Invert, leaving out ${listed(windows)}`;
    }
    case "typed":
      return answer.text.trim();
  }
}

/** "a", "a and b", "a, b and c". */
function listed(items: string[]): string {
  return items.length < 2 ? items.join("") : `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}
