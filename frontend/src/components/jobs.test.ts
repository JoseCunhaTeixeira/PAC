import { afterEach, expect, it, vi } from "vitest";
import { askedEvery, errorsTitle, follow, followJob, notDoneText } from "./jobs";
import type { SchemaJob as Job } from "../schema";

const job = (state: Job["state"]): Job => ({
  id: "job_1",
  kind: "measuring",
  target: "profile/run_1",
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

it("keeps asking through a passing failure of the server or a proxy, lost on 404 and 410 alone", async () => {
  vi.useFakeTimers();
  const asked = backend([job("running"), [502, "Bad Gateway"], [504, "Gateway Timeout"], job("succeeded")]);
  const ended: Job["state"][] = [];
  const lost: string[] = [];

  followJob("job_1", 1_000, (one) => ended.push(one.state), (why) => lost.push(why));
  await vi.advanceTimersByTimeAsync(10_000);

  expect(lost).toEqual([]);
  expect(ended).toEqual(["succeeded"]);
  expect(asked).toHaveBeenCalledTimes(4);
  backend([[410, "This conversation has ended."]]);
  followJob("job_1", 1_000, () => undefined, (why) => lost.push(why));
  await vi.advanceTimersByTimeAsync(2_000);
  expect(lost).toEqual(["This conversation has ended."]);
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

it("follow never asks again before its answer: the next asked an interval after it", async () => {
  vi.useFakeTimers();
  // Each answer comes 2.5 intervals after its question.
  const asked = vi.fn(
    () =>
      new Promise<Response>((resolve) => {
        setTimeout(() => resolve(new Response(JSON.stringify({ busy: true }))), 2_500);
      }),
  );
  vi.stubGlobal("fetch", asked);

  const stop = follow<{ busy: boolean }>(() => "/events", 1_000, (answer) => !answer.busy, () => undefined);
  // Asked at 1 s, answered at 3.5 s: one question in flight meanwhile.
  await vi.advanceTimersByTimeAsync(3_400);
  expect(asked).toHaveBeenCalledTimes(1);
  // The next asked an interval after the answer, at 4.5 s.
  await vi.advanceTimersByTimeAsync(1_000);
  expect(asked).toHaveBeenCalledTimes(1);
  await vi.advanceTimersByTimeAsync(200);
  expect(asked).toHaveBeenCalledTimes(2);
  stop();
});

it("askedEvery asks at once, then an interval after each answer: never two at once, a slow one waited for", async () => {
  vi.useFakeTimers();
  let going = 0;
  let most = 0;
  let asked = 0;
  // Each answer 5 s in coming.
  const ask = () => {
    asked++;
    most = Math.max(most, ++going);
    return new Promise<void>((resolve) =>
      setTimeout(() => {
        going--;
        resolve();
      }, 5_000),
    );
  };

  const stop = askedEvery(ask, 1_000);
  expect(asked).toBe(1);
  await vi.advanceTimersByTimeAsync(12_000);
  stop();
  await vi.advanceTimersByTimeAsync(10_000);

  // Asked at 0, 6 and 12 s.
  expect(asked).toBe(3);
  expect(most).toBe(1);
});

it("counts a job's windows refused (said so by the code that caught them) apart from those that failed", () => {
  const error = (errorType: string, refused: boolean) => ({ xmid_m: 1, error_type: errorType, message: "", traceback: "", refused });
  // sigpipe's own refusal under its own name; an error not said refused counts as failed, whatever its name.
  const [refused, failed] = [error("NoSegmentSelected", true), error("ValueError", false)];
  expect(notDoneText([refused])).toBe("1 refused");
  expect(notDoneText([failed, failed])).toBe("2 failed");
  expect(notDoneText([refused, failed, refused])).toBe("2 refused, 1 failed");
  expect(errorsTitle([refused], "window", "windows")).toBe("1 window refused");
  expect(errorsTitle([failed, failed], "window", "windows")).toBe("2 windows failed");
  expect(errorsTitle([refused, failed], "window", "windows")).toBe("2 windows: 1 refused, 1 failed");
});
