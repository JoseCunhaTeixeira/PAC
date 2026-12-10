import { useEffect, useState } from "react";
import type { Conversation } from "./running";
import { readStored, writeStored } from "../kit/stored";

// Whether the assistant answered while its page was not open, for the side menu. Opening the
// page sees the answers. What was seen is kept in this tab's session storage: a reload keeps
// it, and a new tab takes what is there as seen.

const KEY = "assistant.seen";

/** The answers seen, by conversation. */
type Seen = Record<string, number>;

function counted(conversations: readonly Conversation[]): Seen {
  return Object.fromEntries(conversations.map((one) => [one.id, one.answer_count]));
}

/** Whether the assistant answered since its page was last open (never while it is open, or
 * before the conversations are first heard of). */
export function useAgentNews(conversations: readonly Conversation[] | null, onPage: boolean): boolean {
  const [seen, setSeen] = useState<Seen | undefined>(() => readStored<Seen>(KEY));
  // The page open, or the first answers this tab hears of: all seen.
  if (conversations !== null && (onPage || seen === undefined)) {
    const now = counted(conversations);
    if (seen === undefined || !sameCounts(seen, now)) setSeen(now);
  }

  useEffect(() => {
    if (seen !== undefined) writeStored(KEY, seen);
  }, [seen]);

  if (conversations === null || onPage || seen === undefined) return false;
  return conversations.some((one) => !one.busy && one.answer_count > (seen[one.id] ?? 0));
}

function sameCounts(a: Seen, b: Seen): boolean {
  const keys = Object.keys(b);
  return keys.length === Object.keys(a).length && keys.every((key) => a[key] === b[key]);
}
