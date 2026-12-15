import { expect, it } from "vitest";
import { stepLabel } from "./agentSteps";

it("says a step by its tool's label in its state, each argument it names the call's", () => {
  const args = JSON.stringify({ profile: "line_a", mode: "active" });

  expect(stepLabel("start", args, "done")).toBe("Started line_a's line");
  expect(stepLabel("start", args, "running")).toBe("Starting line_a's line");
  expect(stepLabel("start", args, "failed")).toBe("Start line_a's line");
  expect(stepLabel("start", args, "refused")).toBe("Start line_a's line");
  expect(stepLabel("settings", JSON.stringify({ mode: "passive-active" }), "done")).toBe(
    "Read the settings for passive-active processing",
  );
});

it("says a word for an argument the call does not give, and a tool without a label by its name", () => {
  expect(stepLabel("runs", "{}", "done")).toBe("Listed the runs of a profile");
  expect(stepLabel("runs", JSON.stringify({ profile: 3 }), "done")).toBe("Listed the runs of a profile");
  // Arguments that are no JSON object, as a model may send.
  expect(stepLabel("runs", "not JSON", "running")).toBe("Listing the runs of a profile");
  expect(stepLabel("settings", "", "done")).toBe("Read the settings for any processing");
  expect(stepLabel("another_tool", "{}", "done")).toBe("another_tool");
});

it("says a reading of PAC's guide by its page, a word for a page the call does not name", () => {
  const args = JSON.stringify({ page: "Dispersion picking" });

  expect(stepLabel("guide", args, "done")).toBe("Read PAC's guide for Dispersion picking");
  expect(stepLabel("guide", args, "running")).toBe("Reading PAC's guide for Dispersion picking");
  expect(stepLabel("guide", "{}", "refused")).toBe("Read PAC's guide for a page");
});
