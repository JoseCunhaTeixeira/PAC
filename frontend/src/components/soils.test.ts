import { expect, it } from "vitest";
import { soilColors } from "./soils";

it("colours the soils found as sigpipe's figures do: the types first, in sigpipe's order, then their own", () => {
  const colors = soilColors(["sand", "", "own soil (sand 0.6)", "clay", "sand", "own soil (sand 0.2)"]);
  expect([...colors.keys()]).toEqual(["clay", "sand", "own soil (sand 0.2)", "own soil (sand 0.6)"]);
  expect(colors.get("clay")).toBe("#8B5A2B");
  expect(colors.get("own soil (sand 0.2)")).toBe("#4C78A8");
  expect(colors.get("own soil (sand 0.6)")).toBe("#72B7B2");
});
