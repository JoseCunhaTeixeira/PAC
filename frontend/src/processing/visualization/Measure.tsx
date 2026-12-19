import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { fetchJson, messageOf, sent } from "../../api";
import { Callout, Empty } from "../../kit/kit";
import { followJob, jobUrl, live, runningJob } from "../../components/jobs";
import { shownAtEnd } from "../../components/runHold";
import type { SchemaJob as Job, SchemaRunHolder as RunHolder } from "../../schema";

// The run's Measure job, one for the run wherever its button shows: its card, a unit's card
// without its report, a view of what only Measure saves. Its progress and its error alike in each;
// none while a job holds the run.

const EVERY_MS = 1_000; // how often a measuring job is asked how it goes

interface Measuring {
  running: boolean;
  error: string | null;
  measure: () => void;
  holder: RunHolder | null;
}

const MeasuringContext = createContext<Measuring | null>(null);

/** Run `folder`'s Measure job, for every button under it; `onMeasured` once it is done, its
 * buttons busy until the page has read the run again (`shown`, what it shows of it, changed). A
 * page left while it measured finds it again. While `holder` holds the run (useRunHold), no
 * button: its own Measure followed, nothing else measured. */
export function MeasureProvider({
  folder,
  holder,
  shown,
  onMeasured,
  children,
}: {
  folder: string;
  holder: RunHolder | null;
  shown: unknown;
  onMeasured: () => void;
  children: ReactNode;
}) {
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  // What the page showed of the run as a Measure ended: until it reads it again, its button stays
  // busy, never offered on what was read before.
  const [endedOn, setEndedOn] = useState<{ shown: unknown } | null>(null);
  const shownNow = useRef(shown);
  useEffect(() => {
    shownNow.current = shown;
  }, [shown]);
  const settling = endedOn !== null && endedOn.shown === shown;
  const running = (job !== null && live(job)) || settling;

  useEffect(() => {
    let cancelled = false;
    void runningJob("measuring").then((found) => {
      if (!cancelled && found?.target === folder) setJob(found);
    });
    return () => {
      cancelled = true;
    };
  }, [folder]);

  // Followed while it waits behind another job, then runs.
  useEffect(() => {
    if (!job || !live(job)) return;
    return followJob(
      job.id,
      EVERY_MS,
      (ended) => {
        setJob(ended);
        if (ended.state === "succeeded") {
          setEndedOn({ shown: shownNow.current });
          onMeasured();
        } else setError(ended.error ?? `The measuring ${ended.state}.`);
      },
      (why) => {
        setJob(null);
        setError(`PAC lost track of this job (${why}). Measure again.`);
      },
    );
  }, [job, onMeasured]);

  const measure = useCallback(() => {
    setError(null);
    fetchJson<Job>(jobUrl("measuring"), sent({ folder })).then(setJob, (err: unknown) => setError(messageOf(err)));
  }, [folder]);

  const measuring = useMemo(() => ({ running, error, measure, holder }), [running, error, measure, holder]);
  return <MeasuringContext.Provider value={measuring}>{children}</MeasuringContext.Provider>;
}

/** What only the run's Measure shows, said (`children`), with its button on its right; without
 * a run to measure (a profile's records alone), said alone; while a job holds the run, said shown
 * once it ends (its own Measure still followed). */
export function MeasureCallout({ children }: { children: ReactNode }) {
  const measuring = useContext(MeasuringContext);
  if (measuring !== null && !measuring.running && measuring.holder !== null) {
    return <Empty title={shownAtEnd(measuring.holder)} />;
  }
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
