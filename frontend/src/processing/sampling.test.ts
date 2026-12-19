import { describe, expect, it } from "vitest";
import { fewestIterations } from "./sampling";

describe("fewestIterations", () => {
  // GET /inversion/defaults, as sigpipe answers it.
  const defaults = { iterations_per_kept_model: 150, fewest_iteration_count: 199 };

  it("leaves a kept model's iterations after the burn-in given", () => {
    expect(fewestIterations(25, defaults)).toBe(175);
  });

  it("is sigpipe's own with its burn-in, none given", () => {
    expect(fewestIterations(null, { ...defaults, fewest_iteration_count: 4 })).toBe(4);
  });
});
