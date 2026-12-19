import { useCallback, useEffect } from "react";
import { useLocation, useSearchParams } from "react-router-dom";
import { readStored, writeStored } from "../kit/stored";

// What a page shows, held in its address's query: a reload or a link (a run's "next" links, the
// agent's answers) shows it again. The query is kept for the tab under the page's key; the
// page opened without one (from the menu) shows the last one kept again. Processing's pages
// share the run looked at and its window: picking and inversion keep their query under
// PROCESSING_PLACE, Visualization its own, its run and window under PROCESSING_PLACE too.

/** The address's values Processing's pages share: the run looked at (`run`, its folder) and its
 * window (`xmid`, its middle in m). */
export const PROCESSING_PLACE = "pac.processing.place";
const SHARED_NAMES = ["run", "xmid"];
// A page's values that name what its run holds (its profile, a record): left out with its run.
const RUN_HELD_NAMES = ["profile", "rec"];

/** The run and window a page's address (`params`) gives Processing's pages to share: an empty run
 * too (a profile's records alone, a run erased: none looked at); null where it names no run. */
export function sharedPlace(params: URLSearchParams): string | null {
  if (!params.has("run")) return null;
  return new URLSearchParams(SHARED_NAMES.flatMap((name) => (params.has(name) ? [[name, params.get(name)!]] : []))).toString();
}

/** A page's address restored from its own last query (`own`) and the run and window Processing's
 * pages share (`shared`, their last): the shared in place of its own, what named its own run's
 * left out where that run is another; its own where the shared names no run. */
export function restoredAddress(own: string, shared: string): URLSearchParams {
  const restored = new URLSearchParams(own);
  const sharing = new URLSearchParams(shared);
  if (!sharing.get("run")) return restored;
  if (restored.get("run") !== sharing.get("run")) for (const name of RUN_HELD_NAMES) restored.delete(name);
  for (const name of SHARED_NAMES) {
    const value = sharing.get(name);
    if (value === null) restored.delete(name);
    else restored.set(name, value);
  }
  return restored;
}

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
 * for the tab; its run and window under `shared` too where it is another key (restoredAddress). */
export function useAddress(key: string, shared: string = key) {
  const [params, setSearchParams] = useSearchParams();
  const { pathname } = useLocation();
  // Written while the address is still the page's alone: a page left, still drawn while the one
  // taking its place is (a link followed changes the address first), names nothing in that one's.
  const setParams = useCallback(
    (...given: Parameters<typeof setSearchParams>) => {
      if (window.location.pathname === pathname) setSearchParams(...given);
    },
    [pathname, setSearchParams],
  );
  useEffect(() => {
    const here = params.toString();
    if (here) {
      writeStored(key, here);
      const sharing = sharedPlace(params);
      if (shared !== key && sharing !== null) writeStored(shared, sharing);
      return;
    }
    const last = shared === key ? new URLSearchParams(readStored<string>(key) ?? "") : restoredAddress(readStored<string>(key) ?? "", readStored<string>(shared) ?? "");
    if (last.size > 0) Promise.resolve().then(() => setParams(last, { replace: true }));
  }, [key, shared, params, setParams]);
  const update = useCallback(
    (changes: Record<string, string | null>) =>
      setParams((previous) => withChanges(previous, changes), { replace: true }),
    [setParams],
  );
  return [params, update] as const;
}
