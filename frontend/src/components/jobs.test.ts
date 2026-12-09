import { afterEach, expect, it, vi } from "vitest";
import { follow, followJob } from "./jobs";
import type { SchemaJob as Job } from "../schema";

const job = (state: Job["state"]): Job => ({
  id: "job_1",
  kind: "measuring",
  target: "line/run_1",
  state,
  stopping: false,
  completed: 0,
  total: 0,
  elapsed_s: null,
  error: null,
  errors: [],
});

/** The backend answering each question with the next of `answers`: a job, or a status and its
 * detail. */
function backend(answers: (Job | [number, string])[]) {
  const asked = vi.fn(async () => {
    const next = answers.shift();
    if (Array.isArray(next)) return new Response(JSON.stringify({ detail: next[1] }), { status: next[0] });
    return new Response(JSON.stringify(next));
  });
  vi.stubGlobal("fetch", asked);
  return asked;
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

it("follows a job queued behind another, then running, to its end, and asks no more", async () => {
  vi.useFakeTimers();
  const asked = backend([job("queued"), job("running"), job("succeeded")]);
  const ended: Job["state"][] = [];

  followJob("job_1", 1_000, (one) => ended.push(one.state), () => undefined);
  await vi.advanceTimersByTimeAsync(5_000);

  expect(ended).toEqual(["succeeded"]);
  expect(asked).toHaveBeenCalledTimes(3);
});

it("says why a job the backend no longer knows is lost (restarted), and asks no more", async () => {
  vi.useFakeTimers();
  const asked = backend([job("running"), [404, "Unknown job: job_1"]]);
  const lost: string[] = [];

  followJob("job_1", 1_000, () => undefined, (why) => lost.push(why));
  await vi.advanceTimersByTimeAsync(5_000);

  expect(lost).toEqual(["Unknown job: job_1"]);
  expect(asked).toHaveBeenCalledTimes(2);
});

it("keeps asking through a backend that does not answer, and stops when told", async () => {
  vi.useFakeTimers();
  const asked = vi.fn(async () => {
    throw new TypeError("Failed to fetch");
  });
  vi.stubGlobal("fetch", asked);

  const stop = followJob("job_1", 1_000, () => undefined, () => undefined);
  await vi.advanceTimersByTimeAsync(3_000);
  stop();
  await vi.advanceTimersByTimeAsync(3_000);

  expect(asked).toHaveBeenCalledTimes(3);
});

it("tells each answer while the job runs, its progress counted, then its end", async () => {
  vi.useFakeTimers();
  backend([job("queued"), { ...job("running"), completed: 1, total: 3 }, job("succeeded")]);
  const told: string[] = [];

  followJob(
    "job_1",
    1_000,
    (one) => told.push(`ended ${one.state}`),
    () => undefined,
    (one) => told.push(`${one.state} ${one.completed}/${one.total}`),
  );
  await vi.advanceTimersByTimeAsync(5_000);

  expect(told).toEqual(["queued 0/0", "running 1/3", "ended succeeded"]);
});

it("follows anything the backend says has ended or not, as a conversation answering", async () => {
  vi.useFakeTimers();
  const answers = [{ busy: true }, { busy: true }, { busy: false }];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => new Response(JSON.stringify({ ...answers.shift(), url }))),
  );
  const asked: string[] = [];
  let seen = 0;

  follow<{ busy: boolean; url: string }>(
    () => `/events?after=${seen}`,
    1_000,
    (answer) => {
      asked.push(answer.url);
      seen += 1;
      return !answer.busy;
    },
    () => undefined,
  );
  await vi.advanceTimersByTimeAsync(5_000);

  expect(asked).toEqual(["/events?after=0", "/events?after=1", "/events?after=2"]);
});
