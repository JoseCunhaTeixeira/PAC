import { expect, it } from "vitest";
import { mergedEvents, turnsOf, waitingOf } from "./chatEvents";
import type { SchemaChatEvent as ChatEvent } from "./schema";

const event = (index: number): ChatEvent => ({ index, kind: "step", text: `-> step ${index}()` });
const indexes = (events: readonly ChatEvent[]) => events.map((one) => one.index);
const upTo = (last: number) => Array.from({ length: last + 1 }, (_, index) => index);

it("mergedEvents takes each event once, in order", () => {
  let held = upTo(7).map(event);

  // Event 8, then 8 again (a late answer), then 10 past the gap: 8 once, 10 dropped.
  for (const arrived of [[8], [8], [10]]) held = mergedEvents(held, arrived.map(event));

  expect(indexes(held)).toEqual(upTo(8));
  held = mergedEvents(held, [9, 10].map(event));
  expect(indexes(held)).toEqual(upTo(10));
});

it("the picks' question waits on after an answer that called invert and failed", () => {
  const QUESTION = "shots/assistant/1/questions/6.json";
  const said = (kind: ChatEvent["kind"], text: string) => ({ kind, text });
  const conversation = (...events: { kind: ChatEvent["kind"]; text: string }[]): ChatEvent[] =>
    events.map((one, index) => ({ index, ...one }));
  const asked = [said("user", "Take shots, active."), said("question", QUESTION), said("answer", "Check the picks.")];
  const inverting = [said("user", "Invert."), said("step", "-> invert({})")];

  // The call lost with an error: nothing inverted, the question waits.
  expect(waitingOf(turnsOf(conversation(...asked, ...inverting, said("error", "RuntimeError: lost"))))).toBe(QUESTION);
  // Stopped: the same.
  expect(waitingOf(turnsOf(conversation(...asked, ...inverting, said("stopped", "Stopped."))))).toBe(QUESTION);
  // Answered: the inversion ended it.
  expect(waitingOf(turnsOf(conversation(...asked, ...inverting, said("answer", "Inverted."))))).toBeNull();
});
