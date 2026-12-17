import type { SchemaChatEvent as ChatEvent } from "./schema";

/** The conversation's events `held`, then those `arrived` that come next, each by its index: one
 * already held (an answer arriving late) or past a gap (one missing before it) dropped, the next
 * question asking after the events held. `held` itself when none comes next. */
export function mergedEvents(held: ChatEvent[], arrived: readonly ChatEvent[]): ChatEvent[] {
  const merged = [...held];
  for (const event of arrived) if (event.index === merged.length) merged.push(event);
  return merged.length === held.length ? held : merged;
}
