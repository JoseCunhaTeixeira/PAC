import { describe, expect, test } from "vitest";
import { checkingText, durationText, makingTimeText } from "./making";
import type { SchemaJob as Job, SchemaMakingTime as MakingTime } from "../schema";

/** A making's time as sigpipe's making_time builds it: the meshing, then each round's runs. */
function making(time: Omit<MakingTime, "duration_s">): MakingTime {
  const rounds = time.rounds.reduce((sum, made) => sum + made.round_count * (made.start_s + made.step_count * made.step_s), 0);
  return { ...time, duration_s: time.preparing_s + rounds };
}

describe("a making's time", () => {
  test("a duration as one reads a making's: two figures under ten, whole past it", () => {
    expect(durationText(45)).toBe("45 s");
    expect(durationText(3_180)).toBe("53 min");
    expect(durationText(17_640)).toBe("4.9 h");
    expect(durationText(267_840)).toBe("3.1 days");
    expect(durationText(100.5)).toBe("1.7 min");
  });

  test("its rounds, split over the cores with MPI, and its meshing", () => {
    const split = makingTimeText(
      making({
        cores: 11,
        run_count: 97,
        kept_count: 0,
        preparing_s: 60,
        rounds: [
          { processes: Array<number>(11).fill(1), round_count: 8, start_s: 5, step_s: 0.141, step_count: 211_168 },
          { processes: [2, 2, 1, 1, 1, 1, 1, 1, 1], round_count: 1, start_s: 5, step_s: 0.09, step_count: 211_168 },
        ],
      }),
      true,
    );
    expect(split.said).toBe("About 3.0 days");
    expect(split.tip).toBe("88 shots a core each, 11 at a time, then 9 sharing the 11 cores\nMeshing 60 s");
  });

  test("the shots made already left out, and a core a shot without MPI", () => {
    const serial = makingTimeText(
      making({
        cores: 4,
        run_count: 6,
        kept_count: 3,
        preparing_s: 2,
        rounds: [
          { processes: [1, 1, 1, 1], round_count: 1, start_s: 1, step_s: 0.1, step_count: 1_000 },
          { processes: [1, 1], round_count: 1, start_s: 1, step_s: 0.08, step_count: 1_000 },
        ],
      }),
      false,
    );
    expect(serial.said).toBe("About 3.1 min");
    expect(serial.tip).toBe(
      "3 of 9 shots made already\n4 shots a core each, 4 at a time, then 2 a core each\nMeshing 2.0 s\nNo MPI: a core a shot",
    );
  });

  test("every shot made already: the meshing alone", () => {
    const kept = makingTimeText(making({ cores: 2, run_count: 0, kept_count: 5, preparing_s: 3, rounds: [] }), true);
    expect(kept).toEqual({ said: "About 3.0 s", tip: "Every shot made already: read, not made again\nMeshing 3.0 s" });
  });

  test("one core: one shot at a time", () => {
    const alone = makingTimeText(
      making({
        cores: 1,
        run_count: 2,
        kept_count: 0,
        preparing_s: 1,
        rounds: [{ processes: [1], round_count: 2, start_s: 1, step_s: 0.1, step_count: 100 }],
      }),
      true,
    );
    expect(alone.tip).toBe("2 shots a core each, one at a time\nMeshing 1.0 s");
  });
});

/** A Check's job (timing) in `state`, `completed` of its `total` steps done. */
const timing = (state: Job["state"], completed = 0, total = 0): Job => ({
  id: "job_1",
  kind: "timing",
  target: "room",
  state,
  stopping: false,
  completed,
  total,
  elapsed_s: null,
  error: null,
  errors: [],
});

describe("a Check's button", () => {
  test("queued behind the job running, then its steps done once counted", () => {
    expect(checkingText(null)).toBe("Checking…"); // its checks, before its job
    expect(checkingText(timing("queued"))).toBe("Queued…");
    expect(checkingText(timing("running"))).toBe("Checking…");
    expect(checkingText(timing("running", 3, 12))).toBe("Checking 3/12");
  });
});
