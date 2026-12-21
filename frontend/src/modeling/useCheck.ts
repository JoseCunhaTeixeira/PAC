// The Drawing page's Check: one PAC job (POST /jobs/check) that meshes every shot's run, checks it
// and, with SPECFEM2D, times the profile's modeling on the cores chosen; started, followed until it
// ends, found again on the page come back, stopped. What it found is kept for the tab with the
// request it answered (checkedRequest: whichever shot is chosen), the page showing it current while
// the drawing and cores are those, out of date else. A modeling of the drawing ended since lets its
// time go (its runs kept, the profile takes less to model again), not its other checks.

import { useEffect, useState } from "react";
import { API, fetchJson, messageOf, sent as body } from "../api";
import { followJob, jobUrl, live } from "../components/jobs";
import { readStored, writeStored } from "../kit/stored";
import { namedIn, said } from "./api";
import { checkedRequest } from "./checks";
import type { SchemaDrawingAndProfile as DrawingAndProfile, SchemaJob as Job, SchemaProfileCheck as ProfileCheck } from "../schema";

// How often a Check running is asked how far it went.
const FOLLOW_EVERY_MS = 1_000;
// Where this tab keeps the last Check of drawing `target`: found again with it.
const checkKey = (target: string) => `pac.modeling.check@4.${target}`;

/** A Check as this tab keeps it: the request it answered (checkedRequest), its job (null until
 * accepted) and what it found (null until it succeeds). */
interface Kept {
  sent: string;
  id: string | null;
  found: ProfileCheck | null;
}

/** Why a Check failed: what could not be done (`title`) and the server's reason. */
export interface CheckFailure {
  title: string;
  reason: string;
}

/** What a Check found, without its time: a modeling ended since, its runs kept. */
const untimed = (found: ProfileCheck): ProfileCheck => ({
  checks: found.checks.filter((check) => check.name !== "Time to model"),
  modeling_time: null,
});

/** The Check of drawing `target`: its job (another tab's too, running), the request it answered
 * (`sent`; null before one), what it found (null until it succeeds) and why it failed (refused,
 * lost, or its job failed). `start` posts a Check of `request` (the job accepted, or null), `stop`
 * stops it, `drop` lets its time go (a modeling ended). */
export function useCheck(target: string) {
  const [job, setJob] = useState<Job | null>(null);
  const [error, setError] = useState<CheckFailure | null>(null);
  const [kept, setKept] = useState<Kept | null>(null);

  // A Check's job ended: what it found kept for the tab, where it is the tab's last Check's.
  const ended = (done: Job) => {
    setJob(done);
    const last = readStored<Kept>(checkKey(target));
    if (done.state !== "succeeded" || !done.profile_check || last?.id !== done.id) return;
    const next = { ...last, found: done.profile_check };
    writeStored(checkKey(target), next);
    setKept(next);
  };

  const followed = job && live(job) ? job.id : null;
  useEffect(() => {
    if (followed === null) return;
    return followJob(
      followed,
      FOLLOW_EVERY_MS,
      ended,
      (why) => {
        setJob(null);
        setError({ title: "PAC lost the check", reason: `${why}. Check again.` });
      },
      setJob,
    );
    // `ended` reads the tab's storage and sets state alone: following it anew each render would
    // ask the job again.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [followed]);

  // Back on the page (its editor made anew for each drawing): another tab's Check of the drawing
  // not ended, else the last Check this tab made of it, its time gone where a modeling of the drawing
  // has ended since (the jobs listed in the order they were asked).
  useEffect(() => {
    let cancelled = false;
    (async () => {
      const last = readStored<Kept>(checkKey(target));
      const jobs = await fetchJson<Job[]>(`${API}/jobs`).catch(() => [] as Job[]);
      if (cancelled) return;
      const other = jobs.find((one) => one.kind === "check" && one.target === target && live(one) && one.id !== last?.id);
      if (other) {
        setJob(other);
        return;
      }
      if (!last) return;
      const at = last.id === null ? -1 : jobs.findIndex((one) => one.id === last.id);
      if (at < 0) {
        setKept(last);
        return;
      }
      const ran = jobs[at];
      const modeled = jobs.slice(at + 1).some((one) => one.kind === "modeling" && one.target === target && !live(one));
      const found = last.found ?? (ran.state === "succeeded" ? (ran.profile_check ?? null) : null);
      const next = { ...last, found: found && modeled ? untimed(found) : found };
      writeStored(checkKey(target), next);
      setKept(next);
      setJob(ran);
    })();
    return () => {
      cancelled = true;
    };
  }, [target]);

  function start(request: DrawingAndProfile & { name: string; workers: number }): Promise<Job | null> {
    const keep = (next: Kept) => {
      writeStored(checkKey(target), next);
      setKept(next);
    };
    const sent = checkedRequest(request);
    setError(null);
    setJob(null);
    keep({ sent, id: null, found: null });
    return fetchJson<Job>(jobUrl("check"), body(request)).then(
      (started) => {
        keep({ sent, id: started.id, found: null });
        if (live(started)) setJob(started);
        else ended(started);
        return started;
      },
      (failure: unknown) => {
        setError({ title: "Could not check the drawing", reason: said(failure, namedIn(request)).join(" ") });
        return null;
      },
    );
  }

  function stop() {
    if (!job) return;
    fetchJson<Job>(`${API}/jobs/${job.id}/stop`, { method: "POST" }).then(setJob, (failure: unknown) =>
      setError({ title: "Could not stop the check", reason: messageOf(failure) }),
    );
  }

  function drop() {
    const last = readStored<Kept>(checkKey(target));
    if (!last?.found) return;
    const next = { ...last, found: untimed(last.found) };
    writeStored(checkKey(target), next);
    setKept(next);
  }

  // The job's failure, where it is this tab's last Check's.
  const failed =
    job?.state === "failed" && job.id === kept?.id ? { title: "Could not check the drawing", reason: job.error ?? "" } : null;
  return { job, failure: error ?? failed, sent: kept?.sent ?? null, found: kept?.found ?? null, start, stop, drop };
}
