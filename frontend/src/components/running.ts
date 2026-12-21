import { useEffect, useState } from "react";
import { API, fetchJson } from "../api";
import { askedEvery, live } from "./jobs";
import type { SchemaJob as Job } from "../schema";

// What runs, for the side menu to show beside each page: PAC's jobs (a processing job by its
// mode, a run measured on Processing's Visualization, a profile's modeling or its Check on the Drawing
// page, a shot's run modeled again for its waves on Modeling's Visualization)
// and the agent's conversations still answering, with the answers each has given.
// Asked a few seconds after each answer.

/** A conversation of the agent, and its answers so far. */
export interface Conversation {
  id: string;
  busy: boolean;
  answer_count: number;
}

export interface Running {
  processing: ReadonlySet<string>; // the modes a processing job runs in
  inversion: boolean;
  petro: boolean;
  measuring: boolean;
  modeling: boolean;
  wavefield: boolean;
  agent: boolean;
  conversations: readonly Conversation[] | null; // null until first heard of
}

const NOTHING: Running = {
  processing: new Set(),
  inversion: false,
  petro: false,
  measuring: false,
  modeling: false,
  wavefield: false,
  agent: false,
  conversations: null,
};
const EVERY_MS = 3_000;

/** What runs now: the jobs not ended (queued or running) by kind, and the agent's conversations. */
export async function running(): Promise<Running> {
  const jobs = await fetchJson<Job[]>(`${API}/jobs`).catch(() => [] as Job[]);
  // Not heard of when the agent's conversations do not answer.
  const sessions = await fetchJson<Conversation[]>(`${API}/agent/sessions`).catch(() => null);
  const unended = jobs.filter(live);
  return {
    processing: new Set(unended.filter((job) => job.kind === "processing").map((job) => job.mode ?? "")),
    inversion: unended.some((job) => job.kind === "inversion"),
    petro: unended.some((job) => job.kind === "petro_inversion"),
    measuring: unended.some((job) => job.kind === "measuring"),
    modeling: unended.some((job) => job.kind === "modeling" || job.kind === "check"),
    wavefield: unended.some((job) => job.kind === "wavefield"),
    agent: sessions?.some((one) => one.busy) ?? false,
    conversations: sessions,
  };
}

/** What runs now, asked a few seconds after each answer. */
export function useRunning(): Running {
  const [now, setNow] = useState<Running>(NOTHING);
  useEffect(() => {
    let cancelled = false;
    const ask = () =>
      running().then((found) => {
        if (!cancelled) setNow(found);
      });
    const stop = askedEvery(ask, EVERY_MS);
    return () => {
      cancelled = true;
      stop();
    };
  }, []);
  return now;
}

/** Whether the page at `to` has work running. */
export function runsAt(to: string, now: Running): boolean {
  switch (to) {
    case "/processing/active":
      return now.processing.has("active");
    case "/processing/passive":
      return now.processing.has("passive");
    case "/processing/passive-active":
      return now.processing.has("passive-active");
    case "/processing/seismic-inversion":
      return now.inversion;
    case "/processing/petro-inversion":
      return now.petro;
    case "/processing/visualization":
      return now.measuring;
    case "/modeling/drawing":
      return now.modeling;
    case "/modeling/visualization":
      return now.wavefield;
    case "/processing/agent":
      return now.agent;
    default:
      return false;
  }
}
