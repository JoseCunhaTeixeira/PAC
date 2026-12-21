import { describe, expect, test } from "vitest";
import { checkingText, durationText, timeDetails } from "./modelingTime";
import type { SchemaJob as Job, SchemaModelingTime as ModelingTime } from "../schema";

/** A modeling's time as sigpipe's modeling_time builds it: the meshing, then each round's runs. */
function modeling(time: Omit<ModelingTime, "duration_s">): ModelingTime {
  const rounds = time.rounds.reduce((sum, round) => sum + round.round_count * (round.start_s + round.step_count * round.step_s), 0);
  return { ...time, duration_s: time.preparing_s + rounds };
}

describe("a modeling's time", () => {
  test("a duration as one reads a modeling's: two figures under ten, whole past it", () => {
    expect(durationText(45)).toBe("45 s");
    expect(durationText(3_180)).toBe("53 min");
    expect(durationText(17_640)).toBe("4.9 h");
    expect(durationText(267_840)).toBe("3.1 days");
    expect(durationText(100.5)).toBe("1.7 min");
  });
});

describe("a modeling's details under its time", () => {
  /** 97 runs on 11 cores: 88 a core each, 11 at a time, then the last 9 split over the cores. */
  const split = modeling({
    cores: 11,
    run_count: 97,
    kept_count: 0,
    preparing_s: 60,
    rounds: [
      { processes: Array<number>(11).fill(1), round_count: 8, start_s: 5, step_s: 0.141, step_count: 211_168 },
      { processes: [2, 2, 1, 1, 1, 1, 1, 1, 1], round_count: 1, start_s: 5, step_s: 0.09, step_count: 211_168 },
    ],
  });

  test("its rounds, the last split over the cores with Open MPI, then its meshing", () => {
    expect(timeDetails(split, true)).toBe(
      "11 runs at a time, one core each, then the last 9 runs split over the 11 cores. Meshing took 60 s.",
    );
  });

  test("without Open MPI, one core a run, whatever its rounds", () => {
    const serial = modeling({
      cores: 4,
      run_count: 6,
      kept_count: 3,
      preparing_s: 2,
      rounds: [
        { processes: [1, 1, 1, 1], round_count: 1, start_s: 1, step_s: 0.1, step_count: 1_000 },
        { processes: [1, 1], round_count: 1, start_s: 1, step_s: 0.08, step_count: 1_000 },
      ],
    });
    expect(timeDetails(serial, false)).toBe(
      "One core per run, because Open MPI is missing and a run cannot be split. Meshing took 2.0 s.",
    );
  });

  test("a round of its own, fewer runs than cores split over them, or one core", () => {
    const fewer = modeling({
      cores: 11,
      run_count: 6,
      kept_count: 0,
      preparing_s: 1,
      rounds: [{ processes: [2, 2, 2, 2, 2, 1], round_count: 1, start_s: 1, step_s: 0.1, step_count: 100 }],
    });
    expect(timeDetails(fewer, true)).toBe("6 runs split over the 11 cores. Meshing took 1.0 s.");
    const alone = modeling({
      cores: 1,
      run_count: 2,
      kept_count: 0,
      preparing_s: 1,
      rounds: [{ processes: [1], round_count: 2, start_s: 1, step_s: 0.1, step_count: 100 }],
    });
    expect(timeDetails(alone, true)).toBe("1 run at a time, one core each. Meshing took 1.0 s.");
    const once = modeling({
      cores: 4,
      run_count: 3,
      kept_count: 0,
      preparing_s: 1,
      rounds: [{ processes: [1, 1, 1], round_count: 1, start_s: 1, step_s: 0.1, step_count: 100 }],
    });
    expect(timeDetails(once, true)).toBe("3 runs at a time, one core each. Meshing took 1.0 s.");
  });

  test("every run modeled already: its meshing alone", () => {
    expect(timeDetails(modeling({ cores: 2, run_count: 0, kept_count: 5, preparing_s: 3, rounds: [] }), false)).toBe(
      "Meshing took 3.0 s.",
    );
  });
});

/** A Check's job in `state`, `completed` of its `total` steps done. */
const checking = (state: Job["state"], completed = 0, total = 0): Job => ({
  id: "job_1",
  kind: "check",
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
    expect(checkingText(null)).toBe("Checking…"); // asked, before its job
    expect(checkingText(checking("queued"))).toBe("Queued…");
    expect(checkingText(checking("running"))).toBe("Checking…");
    expect(checkingText(checking("running", 3, 12))).toBe("Checking 3/12");
  });
});
