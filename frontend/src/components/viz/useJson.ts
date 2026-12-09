import { useEffect, useState } from "react";
import { fetchJson, Refused, messageOf } from "../../api";

interface Loaded<T> {
  url: string;
  data: T | null;
  error: string | null;
  status: number | null; // a failed answer's HTTP status
  needsMeasuring: boolean; // not saved, what only the run's Measure saves
}

/** GET `url`'s JSON; null `url` fetches nothing. `data` belongs to `url`, null while it loads.
 * `shown` is `data`, or while it loads the last one's: a view stepping from one unit to the
 * next keeps its place instead of collapsing to a placeholder, which would move the page.
 * `version` fetches it again. `missing`: the server has none (404, as a section of fewer than
 * two windows), `needsMeasuring` when only the run's Measure saves it; any other failure is an
 * `error` only, to be said as one. */
export function useJson<T>(url: string | null, version: unknown = 0) {
  const [loaded, setLoaded] = useState<Loaded<T> | null>(null);

  useEffect(() => {
    if (!url) return;
    let cancelled = false;
    fetchJson<T>(url).then(
      (data) => {
        if (!cancelled) setLoaded({ url, data, error: null, status: null, needsMeasuring: false });
      },
      (err: unknown) => {
        if (cancelled) return;
        const refused = err instanceof Refused ? err : null;
        setLoaded({
          url,
          data: null,
          error: messageOf(err),
          status: refused?.status ?? null,
          needsMeasuring: refused?.needsMeasuring ?? false,
        });
      },
    );
    return () => {
      cancelled = true;
    };
  }, [url, version]);

  const current = loaded && loaded.url === url ? loaded : null;
  return {
    data: current?.data ?? null,
    error: current?.error ?? null,
    missing: current?.status === 404,
    needsMeasuring: current?.needsMeasuring ?? false,
    loading: url !== null && current === null,
    shown: current ? current.data : url !== null ? (loaded?.data ?? null) : null,
  };
}

/** `unit` once its data is shown, the last one while it loads (`loading`): a plot keyed by it
 * starts afresh (its own zoom) with its unit's data, not over the last one's. */
export function useShownUnit<T>(unit: T, loading: boolean): T {
  const [shown, setShown] = useState(unit);
  if (!loading && shown !== unit) setShown(unit);
  return loading ? shown : unit;
}
