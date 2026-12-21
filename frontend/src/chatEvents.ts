import type {
  SchemaChatEvent as ChatEvent,
  SchemaInvertedRun as InvertedRun,
  SchemaTokens as Tokens,
} from "./schema";

/** The conversation's events `held`, then those `arrived` that come next, each by its index: one
 * already held (an answer arriving late) or past a gap (one missing before it) dropped, the next
 * question asking after the events held. `held` itself when none comes next. */
export function mergedEvents(held: ChatEvent[], arrived: readonly ChatEvent[]): ChatEvent[] {
  const merged = [...held];
  for (const event of arrived) if (event.index === merged.length) merged.push(event);
  return merged.length === held.length ? held : merged;
}

// A tool call the agent made. PACo's loop reports it as "-> name(arguments)", its arguments the
// JSON object the model sent, followed by " refused: why" when it left the call unmade; a line
// "failed: why" follows a call that failed.
export interface Step {
  tool: string;
  args: string;
  state: "done" | "refused" | "failed";
  note: string | null;
}

// A question, the steps taken for it, the assistant's question it ended on (its file in the
// processing folder), and the answer, the error, or the stop, with the runs its tools read
// inverted.
export interface Turn {
  key: number;
  question: string | null;
  steps: Step[];
  asked: string | null;
  answer: string | null;
  tokens: Tokens | null;
  error: string | null;
  stopped: string | null;
  runs: InvertedRun[];
}

// A step as PACo's loop reports a call: its tool, its arguments, and why it was left unmade.
const CALL = /^-> (\w+)\((.*)\)(?: refused: (.*))?$/s;

/** The conversation's `events` as its turns: each question with the steps taken for it and how it ended. */
export function turnsOf(events: ChatEvent[]): Turn[] {
  const turns: Turn[] = [];
  for (const event of events) {
    if (event.kind === "user" || turns.length === 0) {
      turns.push({
        key: event.index,
        question: event.kind === "user" ? event.text : null,
        steps: [],
        asked: null,
        answer: null,
        tokens: null,
        error: null,
        stopped: null,
        runs: [],
      });
      if (event.kind === "user") continue;
    }
    const turn = turns[turns.length - 1];
    if (event.kind === "step") {
      const call = CALL.exec(event.text);
      const last = turn.steps[turn.steps.length - 1];
      if (call) {
        turn.steps.push({ tool: call[1], args: call[2], state: call[3] ? "refused" : "done", note: call[3] ?? null });
      } else if (event.text.startsWith("failed:") && last) {
        last.state = "failed";
        last.note = event.text.slice("failed:".length).trim();
      }
    } else if (event.kind === "question") {
      turn.asked = event.text;
    } else if (event.kind === "answer") {
      turn.answer = event.text;
      turn.tokens = event.tokens ?? null;
      turn.runs = event.runs ?? [];
    } else if (event.kind === "stopped") {
      turn.stopped = event.text;
      turn.runs = event.runs ?? [];
    } else {
      turn.error = event.text;
      turn.runs = event.runs ?? [];
    }
  }
  return turns;
}

/** The question the assistant waits on: the last one asked, unless a later answer inverted its
 * profile (the inversion ends it). An answer that asks nothing, fails or is stopped leaves it
 * waiting. */
export function waitingOf(turns: Turn[]): string | null {
  let waiting: string | null = null;
  for (const turn of turns) {
    const inverted = turn.steps.some((step) => step.tool === "invert" && step.state === "done");
    if (inverted && turn.stopped === null && turn.error === null) waiting = null;
    if (turn.asked) waiting = turn.asked;
  }
  return waiting;
}
