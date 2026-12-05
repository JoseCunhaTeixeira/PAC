import { useEffect, useState } from "react";
import { API } from "../../api";
import { Callout } from "../kit";
import { runningJob } from "../jobs";
import type { Job } from "../RunPanel";
import { runDate } from "./format";
import { FolderIcon } from "../icons";
import type { RunCard, Setting } from "./types";
import { OriginTag, SEP } from "./ui";

// A run at a glance, for someone who does not know how it was made: its settings in a strip, in
// the order its records went through them, each with who set it; its units saved without their
// report, and the job that measures them.

const EVERY_MS = 1_000; // how often a measuring job is asked how it goes

function Tile({ setting }: { setting: Setting }) {
  return (
    <div className="viz-tile">
      <div className="viz-tile-label">{setting.label}</div>
      <div className="viz-tile-value">{setting.value}</div>
      {setting.detail
        .split(SEP)
        .filter(Boolean)
        .map((line) => (
          <div key={line} className="viz-tile-sub">
            {line}
          </div>
        ))}
      {setting.origin && <OriginTag origin={setting.origin} />}
    </div>
  );
}

/** The run's units saved without their report (`count`: a run from before its units' reports)
 * and the job measuring them, its progress and its error; `onMeasured` once it is done. A page
 * left while it measured finds it again. */
function MeasureRun({ folder, count, onMeasured }: { folder: string; count: number; onMeasured: () => void }) {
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

  const measure = () => {
    setError(null);
    fetch(`${API}/quality/measure/${encodeURIComponent(folder)}`, { method: "POST" })
      .then(async (res) => {
        const body = await res.json();
        if (!res.ok) throw new Error(body?.detail ?? `HTTP ${res.status}`);
        setJob(body as Job);
      })
      .catch((err: unknown) => setError(err instanceof Error ? err.message : String(err)));
  };

  const one = count === 1;
  return (
    <Callout tone="warn" title={`${count} ${one ? "unit" : "units"} saved without ${one ? "its" : "their"} report`}>
      <div className="viz-measure">
        <span>{one ? "Its checks are" : "Their checks are"} not shown until the run is measured.</span>
        <button type="button" className="secondary" onClick={measure} disabled={running}>
          {running ? (
            <>
              <span className="spinner" /> Measuring…
            </>
          ) : (
            "Measure"
          )}
        </button>
      </div>
      {error && <div className="viz-measure-error">{error}</div>}
    </Callout>
  );
}

export function RunSummary({ card, onMeasured }: { card: RunCard; onMeasured: () => void }) {
  return (
    <section className="viz-card">
      <div className="viz-run-title">
        <span className="card-icon">
          <FolderIcon size={17} />
        </span>
        <strong>{card.profile}</strong>
        {card.mode && (
          <span className="viz-chip" data-tip={"Processing mode"}>
            {card.mode}
          </span>
        )}
        {card.started_at && <span className="viz-chip">{runDate(card.started_at)}</span>}
        {card.run_id === null && <span className="viz-chip">older layout: no run.json</span>}
      </div>
      {card.unmeasured > 0 && <MeasureRun folder={card.folder} count={card.unmeasured} onMeasured={onMeasured} />}
      {card.settings.length > 0 && (
        <div className="viz-tiles">
          {card.settings.map((one) => (
            <Tile key={one.key} setting={one} />
          ))}
        </div>
      )}
    </section>
  );
}
