import { useCallback, useEffect } from "react";
import { useSearchParams } from "react-router-dom";
import { readStored, writeStored } from "../kit/stored";

// What a page shows, held in its address's query: a reload or a link (a run's "next" links, the
// assistant's answers) shows it again. The query is kept for the tab under the page's key; the
// page opened without one (from the menu) shows the last one kept again. Pages that share a key
// share what they show: Processing's picking and inversion pages, the run and the window.

/** The address's values the picking and inversion pages share: the run worked on (`run`, its
 * folder) and the window (`xmid`, its middle in m). */
export const PROCESSING_PLACE = "pac.processing.place";

/** `params` with `changes` made: a value set, or removed where null. */
export function withChanges(params: URLSearchParams, changes: Record<string, string | null>): URLSearchParams {
  const next = new URLSearchParams(params);
  for (const [name, value] of Object.entries(changes)) {
    if (value === null) next.delete(name);
    else next.set(name, value);
  }
  return next;
}

/** The page's address values and how to change some of them (null: removed), kept under `key`
 * for the tab. */
export function useAddress(key: string) {
  const [params, setParams] = useSearchParams();
  useEffect(() => {
    const here = params.toString();
    if (here) {
      writeStored(key, here);
      return;
    }
    const last = readStored<string>(key);
    if (last) Promise.resolve().then(() => setParams(new URLSearchParams(last), { replace: true }));
  }, [key, params, setParams]);
  const update = useCallback(
    (changes: Record<string, string | null>) =>
      setParams((previous) => withChanges(previous, changes), { replace: true }),
    [setParams],
  );
  return [params, update] as const;
}
