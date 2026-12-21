import { describe, expect, test } from "vitest";
import { adviceOf, checkedRequest, checkingText, checksMark, failingShots, sortedChecks } from "./checks";
import type { SchemaCheck as Check, SchemaJob as Job } from "../schema";

/** A check named `name` that found `verdict`, in the shots `shots` (from 0). */
const check = (name: string, verdict: Check["verdict"], shots: number[] = []): Check => ({
  name,
  found: `${name} found`,
  verdict,
  shot_indices: shots,
});

describe("a Check's checks", () => {
  test("sorted: those that fail, then those that warn, then those that hold, in their order", () => {
    const [a, b, c, d] = [check("A", "holds"), check("B", "warns"), check("C", "fails"), check("D", "holds")];
    expect(sortedChecks([a, b, c, d])).toEqual([c, b, a, d]);
  });

  test("the tab's mark: red where one fails, amber where one warns, none where all hold", () => {
    expect(checksMark([check("A", "fails"), check("B", "warns")])).toBe("fails");
    expect(checksMark([check("B", "warns"), check("A", "holds")])).toBe("warns");
    expect(checksMark([check("A", "holds")])).toBeNull();
  });

  test("the shots that fail: those of the checks that fail alone", () => {
    expect(failingShots([check("A", "fails", [5, 6]), check("B", "warns", [2]), check("C", "fails", [6])])).toEqual(
      new Set([5, 6]),
    );
  });

  test("what to change, by its field's name, where a check fails or warns", () => {
    expect(adviceOf(check("Mesh resolution", "fails"))).toBe("Raise Points per wavelength.");
    expect(adviceOf(check("Element shapes", "fails"))).toBe(
      "Smooth the drawn shapes where they have sharp corners or thin slivers.",
    );
    expect(adviceOf(check("Time step", "fails"))).toBe("Type a smaller Time step, or leave it empty.");
    expect(adviceOf(check("Edges", "fails"))).toBe("Raise Thickness.");
    expect(adviceOf(check("Edges", "warns"))).toBe("Set Absorbed by to C-PML or Stacey.");
    expect(adviceOf(check("Mesh resolution", "holds"))).toBeNull();
    expect(adviceOf(check("Time to model", "warns"))).toBeNull(); // its tip is its own sentence
  });

  test("the request a Check answers: the same whichever shot is chosen, not with other cores or another drawing", () => {
    const asked = { name: "room", drawing: { depth_m: 20 }, profile: { seed: 3 }, shot: 0, workers: 4 };
    expect(checkedRequest({ ...asked, shot: 5 })).toBe(checkedRequest(asked));
    expect(checkedRequest({ ...asked, workers: 8 })).not.toBe(checkedRequest(asked));
    expect(checkedRequest({ ...asked, drawing: { depth_m: 25 } })).not.toBe(checkedRequest(asked));
  });

  test("the request a Check answers whatever order its fields come in: a shape drawn on the page as the server reads it back", () => {
    // A shape as the page writes it when drawn, and as the server reads it back once saved.
    const drawn = { kind: "circle", name: "circle", center_m: [10, 2], radius_m: 1.5, material: { kind: "elastic", vs_m_per_s: 150 } };
    const saved = { name: "circle", material: { vs_m_per_s: 150, kind: "elastic" }, kind: "circle", center_m: [10, 2], radius_m: 1.5 };
    const asked = (shapes: object[]) => ({ name: "room", drawing: { depth_m: 20, shapes }, profile: { seed: 3 }, shot: 0, workers: 4 });
    expect(checkedRequest(asked([saved]))).toBe(checkedRequest(asked([drawn])));
    const { workers, ...rest } = asked([saved]);
    expect(checkedRequest({ workers, ...rest })).toBe(checkedRequest(asked([drawn])));
    // What is listed keeps its order: shapes lie one over the other.
    const other = { ...saved, name: "square" };
    expect(checkedRequest(asked([saved, other]))).not.toBe(checkedRequest(asked([other, saved])));
  });
});

/** A Check's job in `state`, in its `phase`, `completed` of its `total` steps done. */
const checking = (state: Job["state"], completed = 0, total = 0, phase: Job["phase"] = null): Job => ({
  id: "job_1",
  kind: "check",
  target: "room",
  state,
  stopping: false,
  completed,
  total,
  phase,
  elapsed_s: null,
  error: null,
  errors: [],
});

describe("a Check's button", () => {
  test("queued behind the job running, then its phase: its shots meshed, then its trial runs timed", () => {
    expect(checkingText(null)).toBe("Checking…"); // asked, before its job
    expect(checkingText(checking("queued"))).toBe("Queued…");
    expect(checkingText(checking("running"))).toBe("Checking…");
    expect(checkingText(checking("running", 1, 3, "meshing"))).toBe("Meshing 1/3");
    expect(checkingText(checking("running", 1, 2, "timing"))).toBe("Timing 1/2");
  });
});
