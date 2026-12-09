import { describe, expect, it } from "vitest";
import { shearVelocityColor } from "./colors";

describe("the ground's colours", () => {
  it("are cividis from the least Vs to the most", () => {
    expect(shearVelocityColor(100, 100, 500)).toBe("rgb(0 34 78)");
    expect(shearVelocityColor(500, 100, 500)).toBe("rgb(254 232 56)");
  });
});
