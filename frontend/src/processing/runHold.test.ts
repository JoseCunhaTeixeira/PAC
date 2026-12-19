import { describe, expect, it } from "vitest";
import { holdSaid, holdTone } from "./runHold";

describe("holdSaid", () => {
  it("says an erased run gone, and to choose another only where its page has runs to choose", () => {
    expect(holdSaid("erased")).toBe("This run was erased.");
    expect(holdSaid("erased", { choosing: true })).toBe("This run was erased. Choose another.");
    expect(holdTone("erased")).toBe("warn");
  });
});
