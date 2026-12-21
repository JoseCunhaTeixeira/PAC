import { describe, expect, it } from "vitest";
import { afterErasing, chosenOrNewest, newestRun, RECORDS_ONLY, runEnded, runLabel, runLabels } from "./runs";
import type { SchemaRunEntry as RunEntry } from "../schema";

// A run whose manifest an earlier PAC wrote: listed, to convert.
const earlier: RunEntry = {
  folder: "profile/run_0",
  run_id: "run_0",
  started_at: null,
  mode: null,
  window_count: 3,
  window_receiver_count: null,
  to_convert: true,
  being_computed: false,
  replaced: false,
};
const run = (folder: string, started_at: string): RunEntry => ({
  folder,
  run_id: folder.split("/")[1],
  started_at,
  mode: "active",
  window_count: 3,
  window_receiver_count: 6,
  to_convert: false,
  being_computed: false,
  replaced: false,
});

describe("a run in a selector", () => {
  it("says how many windows, of how many receivers", () => {
    const label = runLabel({
      folder: "profile/run_1",
      run_id: "run_1",
      started_at: "2026-09-26T12:00:00Z",
      mode: "active",
      window_count: 12,
      window_receiver_count: 24,
      to_convert: false,
      being_computed: false,
      ended: "completed",
      replaced: false,
    });
    expect(label).toMatch(/^26 Sept? 2026, \d\d:\d\d · 12 windows of 24 receivers$/);
  });

  it("says a run being computed, its windows so far, and how a run ended short", () => {
    // Being computed, its run.json not yet written: its folder alone; then as it grows.
    const starting = { ...earlier, folder: "profile/20261210-030844-d5b0", window_count: 0, to_convert: false, being_computed: true };
    expect(runLabel(starting)).toBe("profile/20261210-030844-d5b0 · being computed");
    const run = { ...earlier, started_at: "2026-09-26T12:00:00Z", window_receiver_count: 24, to_convert: false };
    expect(runLabel({ ...run, window_count: 1, being_computed: true, ended: null })).toMatch(
      /^26 Sept? 2026, \d\d:\d\d · 1 window of 24 receivers so far · being computed$/,
    );
    expect(runLabel({ ...run, ended: "stopped" })).toMatch(/ · 3 windows of 24 receivers · stopped$/);
    expect(runLabel({ ...run, ended: "failed" })).toMatch(/ · failed$/);
    // Its end never written, nothing computing it: its process killed.
    expect(runLabel({ ...run, ended: null })).toMatch(/ · 3 windows of 24 receivers · ended unexpectedly$/);
  });

  it("tells apart, by their seconds, runs that read the same to the minute", () => {
    const one = { ...earlier, started_at: "2026-09-26T12:00:05Z", window_receiver_count: 24, to_convert: false, ended: "completed" as const };
    const labels = runLabels([
      one,
      { ...one, folder: "profile/run_2", started_at: "2026-09-26T12:00:41Z" },
      { ...one, folder: "profile/run_3", started_at: "2026-09-26T12:07:00Z" },
    ]);
    expect(labels[0]).toMatch(/^26 Sept? 2026, \d\d:\d\d:05 · 3 windows of 24 receivers$/);
    expect(labels[1]).toMatch(/^26 Sept? 2026, \d\d:\d\d:41 · 3 windows of 24 receivers$/);
    expect(labels[2]).toMatch(/^26 Sept? 2026, \d\d:\d\d · 3 windows of 24 receivers$/);
  });

  it("says a run the AI agent replaced", () => {
    const run = { ...earlier, started_at: "2026-09-26T12:00:00Z", window_receiver_count: 24, to_convert: false };
    expect(runLabel({ ...run, ended: "completed", replaced: true })).toMatch(/ · 3 windows of 24 receivers · replaced$/);
    expect(runLabel({ ...run, ended: "stopped", replaced: true })).toMatch(/ · stopped · replaced$/);
  });

  it("says how a run that did not complete ended, its finished windows kept", () => {
    expect(runEnded("completed", null)).toBeNull();
    expect(runEnded("stopped", null)).toBe("Stopped before its end. The windows that finished are kept.");
    expect(runEnded("failed", "MemoryError: out of memory")).toBe(
      "Failed (MemoryError: out of memory). The windows that finished are kept.",
    );
    expect(runEnded(null, null)).toBe(
      "Ended unexpectedly. Its process was killed. The windows that finished are kept.",
    );
  });

  it("says a run from an earlier PAC is to convert", () => {
    expect(runLabel(earlier)).toBe("profile/run_0 · from an earlier PAC, to convert");
  });

  it("chooses the newest run, a run to convert never", () => {
    const runs = [run("profile/run_1", "2026-09-26T12:00:00Z"), earlier, run("profile/run_2", "2026-09-27T08:00:00Z")];

    expect(newestRun([{ profile: "profile", record_kind: null, runs }])?.folder).toBe("profile/run_2");
    expect(newestRun([{ profile: "profile", record_kind: null, runs: [earlier] }])).toBeUndefined();
  });

  it("keeps the run a page works on, listed or not (an erased one is said so), else takes the newest", () => {
    const profiles = [
      { profile: "profile", record_kind: null, runs: [run("profile/run_2", "2026-09-27T08:00:00Z"), run("profile/run_1", "2026-09-26T12:00:00Z")] },
    ];

    expect(chosenOrNewest(profiles, "profile/run_1")).toBe("profile/run_1");
    expect(chosenOrNewest(profiles, "profile/erased")).toBe("profile/erased");
    expect(chosenOrNewest(profiles, "")).toBe("profile/run_2");
    expect(chosenOrNewest([], "")).toBeUndefined();
  });

  it("shows, once a run is erased, its profile's next run, else its records, else the newest run left", () => {
    const [second, first, other] = [
      run("a/run_2", "2026-09-27T08:00:00Z"),
      run("a/run_1", "2026-09-26T12:00:00Z"),
      run("b/run_3", "2026-09-28T08:00:00Z"),
    ];
    const a = { profile: "a", record_kind: "field" as const, runs: [second, first] };
    const b = { profile: "b", record_kind: null, runs: [other] };

    expect(afterErasing([a, b], "a/run_2")).toEqual({ profile: "a", run: "a/run_1" });
    expect(afterErasing([{ ...a, runs: [first] }, b], "a/run_1")).toEqual({ profile: "a", run: RECORDS_ONLY });
    // b's records gone, its last run erased: b leaves the list.
    expect(afterErasing([a, b], "b/run_3")).toEqual({ profile: "a", run: "a/run_2" });
    expect(afterErasing([b], "b/run_3")).toEqual({ profile: "", run: RECORDS_ONLY });
  });
});
