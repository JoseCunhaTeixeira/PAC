import { expect, it } from "vitest";
import { mergedEvents } from "./chatEvents";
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
