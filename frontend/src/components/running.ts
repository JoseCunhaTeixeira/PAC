import { useEffect, useState } from "react";
import { API } from "../api";
import { live } from "./jobs";
import type { Job } from "./RunPanel";

// What runs, for the side menu to show beside each page: PAC's jobs (a processing job by its
// mode, a line's making on the Computing page, a shot's waves watched on Modeling's Visualization)
// and the assistant's conversations still answering, with the answers each has given.
// Asked every few seconds.

/** A conversation of the assistant, and its answers so far. */
export interface Conversation {
  id: string;
  busy: boolean;
  answer_count: number;
}

export interface Running {
  processing: ReadonlySet<string>; // the modes a processing job runs in
  inversion: boolean;
  petro: boolean;
  modeling: boolean;
  wavefield: boolean;
  assistant: boolean;
  conversations: readonly Conversation[] | null; // null until first heard of
}

const NOTHING: Running = {
  processing: new Set(),
  inversion: false,
  petro: false,
  modeling: false,
  wavefield: false,
  assistant: false,
  conversations: null,
};
const EVERY_MS = 3000;

/** What runs now: the jobs not ended (queued or running) by kind, and the agent's conversations. */
export async function running(): Promise<Running> {
  const jobs = await fetch(`${API}/jobs`)
    .then((res) => (res.ok ? (res.json() as Promise<Job[]>) : []))
    .catch(() => [] as Job[]);
  // Not heard of when the assistant's conversations do not answer.
  const sessions = await fetch(`${API}/agent/sessions`)
    .then((res) => (res.ok ? (res.json() as Promise<Conversation[]>) : null))
    .catch(() => null);
  const unended = jobs.filter(live);
  return {
    processing: new Set(unended.filter((job) => job.kind === "processing").map((job) => job.mode ?? "")),
    inversion: unended.some((job) => job.kind === "inversion"),
    petro: unended.some((job) => job.kind === "petro_inversion"),
    modeling: unended.some((job) => job.kind === "modeling"),
    wavefield: unended.some((job) => job.kind === "wavefield"),
    assistant: sessions?.some((one) => one.busy) ?? false,
    conversations: sessions,
  };
}

/** What runs now, asked every few seconds. */
export function useRunning(): Running {
  const [now, setNow] = useState<Running>(NOTHING);
  useEffect(() => {
    let cancelled = false;
    const ask = () =>
      running().then((found) => {
        if (!cancelled) setNow(found);
      });
    void ask();
    const timer = window.setInterval(() => void ask(), EVERY_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, []);
  return now;
}

/** Whether the page at `to` has work running. */
export function runsAt(to: string, now: Running): boolean {
  switch (to) {
    case "/active":
      return now.processing.has("active");
    case "/passive":
      return now.processing.has("passive");
    case "/passive-active":
      return now.processing.has("passive-active");
    case "/seismic_inversion":
      return now.inversion;
    case "/petro_inversion":
      return now.petro;
    case "/modeling":
      return now.modeling;
    case "/modeling/visualization":
      return now.wavefield;
    case "/assistant":
      return now.assistant;
    default:
      return false;
  }
}
