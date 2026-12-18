import { describe, expect, it } from "vitest";
import { recordTime } from "./records";

describe("recordTime", () => {
  it("says a record's time to a tenth of a millisecond, as every page shows it", () => {
    expect(recordTime(1.998)).toBe(1.998);
    expect(recordTime(0.39800000000000002)).toBe(0.398);
    expect(recordTime(2)).toBe(2);
    expect(recordTime(0.12345678)).toBe(0.1235);
  });
});
