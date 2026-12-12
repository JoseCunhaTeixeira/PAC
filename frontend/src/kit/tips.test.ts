import { describe, expect, it } from "vitest";
import { capitalized, reading } from "./tips";

describe("a part of what a plot reads under the pointer", () => {
  it("is its axis's name, the value, then the axis's unit", () => {
    expect(reading("Vs (m/s)", "612")).toBe("Vs 612 m/s");
    expect(reading("Uncertainty (%)", "12")).toBe("Uncertainty 12 %");
    expect(reading("Elevation (m)", "−3.1")).toBe("Elevation −3.1 m");
    expect(reading("Phase velocity (m/s)", "200 ± 12")).toBe("Phase velocity 200 ± 12 m/s");
  });

  it("is the name and the value where the axis has no unit", () => {
    expect(reading("Amplitude", "0.87")).toBe("Amplitude 0.87");
  });
});

describe("a text a plot or a page shows", () => {
  it("begins with a capital", () => {
    expect(capitalized("picked by hand")).toBe("Picked by hand");
    expect(capitalized("")).toBe("");
  });
});
