import { describe, expect, it } from "vitest";
import { fewestIterations } from "./sampling";

describe("fewestIterations", () => {
  it("leaves a kept model's iterations after the burn-in given", () => {
    expect(fewestIterations(25, 150)).toBe(175);
  });

  it("with the burn-in left to a quarter of the iterations, as sigpipe takes it", () => {
    // 199 - 49 = 150, 198 - 49 = 149.
    expect(fewestIterations(null, 150)).toBe(199);
    expect(fewestIterations(null, 3)).toBe(4);
  });
});
