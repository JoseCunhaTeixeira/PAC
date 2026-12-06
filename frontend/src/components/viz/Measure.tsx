import { createContext, useCallback, useContext, useEffect, useMemo, useState, type ReactNode } from "react";
import { API } from "../../api";
import { Callout } from "../kit";
import { runningJob } from "../jobs";
import type { Job } from "../RunPanel";

// The run's Measure job, one for the run wherever its button shows: its card, a unit's card
// without its report, a view of what only Measure saves. Its progress and its error alike in each.

const EVERY_MS = 1_000; // how often a measuring job is asked how it goes

interface Measuring {
  running: boolean;
  error: string | null;
  measure: () => void;
}

const MeasuringContext = createContext<Measuring | null>(null);

/** Run `folder`'s Measure job, for every button under it; `onMeasured` once it is done. A page
 * left while it measured finds it again. */
export function MeasureProvider({
  folder,
  onMeasured,
  children,
}: {
  folder: string;
  onMeasured: () => void;
  children: ReactNode;
}) {
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const running = job?.state === "running";

  useEffect(() => {
    let cancelled = false;
    void runningJob("measuring").then((found) => {
      if (!cancelled && found?.target === folder) setJob(found);
    });
    return () => {
      cancelled = true;
    };
  }, [folder]);

  useEffect(() => {
    if (!job || job.state !== "running") return;
    const timer = setInterval(() => {
      fetch(`${API}/jobs/${job.id}`)
        .then((res) => (res.ok ? (res.json() as Promise<Job>) : null))
        .then((next) => {
          if (!next || next.state === "running") return;
          setJob(next);
          if (next.state === "succeeded") onMeasured();
          else setError(next.error ?? `The measuring ${next.state}.`);
        })
        .catch(() => undefined);
    }, EVERY_MS);
    return () => clearInterval(timer);
  }, [job, onMeasured]);

  const measure = useCallback(() => {
    setError(null);
    fetch(`${API}/quality/measure/${encodeURIComponent(folder)}`, { method: "POST" })
      .then(async (res) => {
        const body = await res.json();
        if (!res.ok) throw new Error(body?.detail ?? `HTTP ${res.status}`);
        setJob(body as Job);
      })
      .catch((err: unknown) => setError(err instanceof Error ? err.message : String(err)));
  }, [folder]);

  const measuring = useMemo(() => ({ running, error, measure }), [running, error, measure]);
  return <MeasuringContext.Provider value={measuring}>{children}</MeasuringContext.Provider>;
}

/** What only the run's Measure shows, said (`children`), with its button on its right; without
 * a run to measure (a profile's records alone), said alone. */
export function MeasureCallout({ children }: { children: ReactNode }) {
  const measuring = useContext(MeasuringContext);
  const button = measuring && (
    <button type="button" className="secondary" onClick={measuring.measure} disabled={measuring.running}>
      {measuring.running ? (
        <>
          <span className="spinner" /> Measuring…
        </>
      ) : (
        "Measure"
      )}
    </button>
  );
  return (
    <Callout tone="warn" action={button}>
      {children}
      {measuring?.error && <div className="viz-measure-error">{measuring.error}</div>}
    </Callout>
  );
}
