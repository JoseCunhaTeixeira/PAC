import { afterEach, expect, it, vi } from "vitest";
import { running, runsAt } from "./running";

afterEach(() => vi.unstubAllGlobals());

it("counts a job queued behind another as one that runs", async () => {
  const jobs = [
    { id: "a", kind: "processing", mode: "active", state: "running" },
    { id: "b", kind: "processing", mode: "passive", state: "queued" },
    { id: "c", kind: "inversion", state: "queued" },
    { id: "d", kind: "modeling", state: "succeeded" },
  ];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => new Response(JSON.stringify(url.endsWith("/jobs") ? jobs : []))),
  );

  const now = await running();

  expect([...now.processing].sort()).toEqual(["active", "passive"]);
  expect([now.inversion, now.modeling]).toEqual([true, false]);
});

it("marks Processing's Visualization while a run is measured", async () => {
  const jobs = [{ id: "a", kind: "measuring", state: "running" }];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string) => new Response(JSON.stringify(url.endsWith("/jobs") ? jobs : []))),
  );

  const now = await running();

  expect(runsAt("/processing/visualization", now)).toBe(true);
  expect(runsAt("/modeling/visualization", now)).toBe(false);
});
