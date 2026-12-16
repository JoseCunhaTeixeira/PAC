import { describe, expect, it } from "vitest";
import { atBottom } from "./following";

describe("atBottom", () => {
  it("is at the bottom within its margin, and not above it", () => {
    expect(atBottom({ scrollTop: 952, scrollHeight: 2_000, clientHeight: 1_000 })).toBe(true);
    expect(atBottom({ scrollTop: 900, scrollHeight: 2_000, clientHeight: 1_000 })).toBe(false);
  });
});
