// The Drawing page's Check: the drawing's checks it found and, with SPECFEM2D, its line's making
// timed on the cores chosen (a PAC job, POST /jobs/timing): started, followed until it ends, found
// again on the page come back, stopped. A making of the drawing ended since lets its time go (its
// runs kept, the line takes less to make again), not its checks.

import { useEffect, useState } from "react";
import { API, fetchJson, messageOf, sent as body } from "../api";
import { followJob, jobUrl, live } from "../components/jobs";
import { readStored, writeStored } from "../kit/stored";
import type { SchemaCheck as Check, SchemaJob as Job } from "../schema";

// How often a Check running is asked how far it went.
const FOLLOW_EVERY_MS = 1_000;
// Where this tab keeps the last Check of drawing `target`: found again with it.
const checkKey = (target: string) => `pac.modeling.check.${target}`;

/** A Check as this tab keeps it: what it asked (its request's JSON), the checks it found, and its
 * timing's job (null: none, its time gone). */
interface Kept {
  sent: string;
  checks: Check[];
  id: string | null;
}

/** The Check of drawing `target`: what it asked (`sent`: its request's JSON, which the checks and
 * the time shown must be the page's; null before one, or for another tab's Check running), the
 * checks it found, its timing's job (null: none, or its time gone) and why that could not start or
 * be followed (`error`). `start` keeps a Check's checks and, where `timed`, posts its timing (the
 * job accepted, or null), `stop` stops the job, `drop` lets its time go (a making ended). */
export function useCheck(target: string) {
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sent, setSent] = useState<string | null>(null);
  const [checks, setChecks] = useState<Check[] | null>(null);

  const followed = job && live(job) ? job.id : null;
  useEffect(() => {
    if (followed === null) return;
    return followJob(
      followed,
      FOLLOW_EVERY_MS,
      setJob,
      (why) => {
        setJob(null);
        setError(`PAC lost track of this check (${why}). Check again.`);
      },
      setJob,
    );
  }, [followed]);

  // Back on the page (its editor made anew for each drawing): another tab's Check of the drawing
  // not ended, else the last Check this tab made of it, its time gone where a making of the drawing
  // has ended since (the jobs listed in the order they were asked).
  useEffect(() => {
    let cancelled = false;
    (async () => {
      const last = readStored<Kept>(checkKey(target));
      const jobs = await fetchJson<Job[]>(`${API}/jobs`).catch(() => [] as Job[]);
      if (cancelled) return;
      const other = jobs.find((one) => one.kind === "timing" && one.target === target && live(one) && one.id !== last?.id);
      if (other) {
        setJob(other);
        return;
      }
      if (!last) return;
      const at = jobs.findIndex((one) => one.id === last.id);
      const made = jobs.slice(at + 1).some((one) => one.kind === "modeling" && one.target === target && !live(one));
      setSent(last.sent);
      setChecks(last.checks);
      setJob(at >= 0 && !made ? jobs[at] : null);
    })();
    return () => {
      cancelled = true;
    };
  }, [target]);

  function start(request: unknown, found: Check[], timed: boolean): Promise<Job | null> {
    const asked = JSON.stringify(request);
    const keep = (id: string | null) => writeStored(checkKey(target), { sent: asked, checks: found, id } satisfies Kept);
    setError(null);
    setJob(null);
    setSent(asked);
    setChecks(found);
    keep(null);
    if (!timed) return Promise.resolve(null);
    return fetchJson<Job>(jobUrl("timing"), body(request)).then(
      (started) => {
        keep(started.id);
        setJob(started);
        return started;
      },
      (failure: unknown) => {
        setError(messageOf(failure));
        return null;
      },
    );
  }

  function stop() {
    if (!job) return;
    fetchJson<Job>(`${API}/jobs/${job.id}/stop`, { method: "POST" }).then(setJob, (failure: unknown) =>
      setError(messageOf(failure)),
    );
  }

  function drop() {
    const last = readStored<Kept>(checkKey(target));
    if (last) writeStored(checkKey(target), { ...last, id: null } satisfies Kept);
    setJob(null);
    setError(null);
  }

  return { job, error, sent, checks, start, stop, drop };
}
