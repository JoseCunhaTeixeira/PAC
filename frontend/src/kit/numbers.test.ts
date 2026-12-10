import { describe, expect, it } from "vitest";
import { bound, boundsOf, issueOf, num, pct, range, thousands, tipOf, within, written } from "./numbers";

describe("a field's value as sent", () => {
  it("is none when the field is left empty", () => {
    expect(bound(Number.NaN)).toBeNull();
    expect(bound(null)).toBeNull();
    expect(bound(undefined)).toBeNull();
  });

  it("is the number otherwise, zero too", () => {
    expect(bound(0)).toBe(0);
    expect(bound(-2.5)).toBe(-2.5);
  });
});

describe("a number within its bounds", () => {
  it("may sit on an inclusive bound, not on a strict one", () => {
    expect(within(0, { min: 0 })).toBe(true);
    expect(within(0, { gt: 0 })).toBe(false);
    expect(within(10, { max: 10 })).toBe(true);
    expect(within(10, { lt: 10 })).toBe(false);
  });

  it("takes no bound from NaN", () => {
    expect(within(-5, { min: Number.NaN, max: Number.NaN })).toBe(true);
  });

  it("keeps to each side's tighter bound", () => {
    // min above gt: min is the side's bound.
    expect(within(1.5, { min: 2, gt: 1 })).toBe(false);
    expect(within(2, { min: 2, gt: 1 })).toBe(true);
    // gt at min: the value itself is out.
    expect(within(1, { min: 1, gt: 1 })).toBe(false);
    expect(within(4, { max: 5, lt: 4 })).toBe(false);
  });
});

describe("a field's bounds in its hover", () => {
  it("says a side a line, with the unit", () => {
    expect(boundsOf({ min: 0, max: 2.999 }, "s")).toBe("≥ 0 s\n≤ 2.999 s");
    expect(boundsOf({ gt: 300 }, "m/s")).toBe("> 300 m/s");
    expect(boundsOf({ lt: 1 })).toBe("< 1");
  });

  it("says nothing without a bound", () => {
    expect(boundsOf({})).toBeUndefined();
    expect(boundsOf({ min: Number.NaN })).toBeUndefined();
  });
});

describe("what is wrong with a field's number", () => {
  it("is nothing within its bounds", () => {
    expect(issueOf(1, { min: 0, max: 2 }, {})).toBeNull();
  });

  it("is that it is required, when left empty and not optional", () => {
    expect(issueOf(Number.NaN, {}, {})).toBe("Required");
    expect(issueOf(Number.NaN, { min: 0 }, { optional: "auto" })).toBeNull();
  });

  it("is a fraction where a count is asked", () => {
    expect(issueOf(1.5, { min: 1 }, { whole: true })).toBe("A whole number");
    expect(issueOf(2, { min: 1 }, { whole: true })).toBeNull();
  });

  it("is the bound it breaks, as its hover's line says it", () => {
    expect(issueOf(3, { min: 0, max: 2.999 }, { unit: "s" })).toBe("≤ 2.999 s");
    expect(issueOf(-1, { min: 0, max: 2.999 }, { unit: "s" })).toBe("≥ 0 s");
    expect(issueOf(0, { gt: 0 }, {})).toBe("> 0");
  });
});

describe("a hover's lines", () => {
  it("are its meaning, then its bounds, those given", () => {
    expect(tipOf("The window's length", undefined, "≥ 2")).toBe("The window's length\n≥ 2");
    expect(tipOf(undefined, "")).toBeUndefined();
  });
});

describe("a number written out", () => {
  it("groups its thousands as SI writes them, from five digits on", () => {
    expect(thousands("1000")).toBe("1000");
    expect(thousands("12500")).toBe("12 500");
    expect(thousands("-1234567.25")).toBe("-1 234 567.25");
  });

  it("has no trailing zeros and six decimals at most", () => {
    expect(written(0.5)).toBe("0.5");
    expect(written(2)).toBe("2");
    expect(written(1 / 3)).toBe("0.333333");
    expect(written(12_500)).toBe("12 500");
  });
});

describe("a value as the pages write it", () => {
  it("keeps about three significant digits, without trailing zeros", () => {
    expect(num(0.5)).toBe("0.5");
    expect(num(3.14159)).toBe("3.14");
    expect(num(0.012345)).toBe("0.0123");
    expect(num(103.5, 4)).toBe("103.5");
    expect(num(0)).toBe("0");
  });

  it("groups its thousands as SI writes them", () => {
    expect(num(12_499.6)).toBe("12 500");
  });

  it("writes a dash for none", () => {
    expect(num(null)).toBe("—");
    expect(num(undefined)).toBe("—");
    expect(num(Number.NaN)).toBe("—");
  });

  it("writes fractions in percents and ranges with their unit", () => {
    expect(pct(0.25)).toBe("25 %");
    expect(pct(null)).toBe("—");
    expect(range([5, 40], "Hz")).toBe("5–40 Hz");
    expect(range(null, "Hz")).toBe("—");
  });
});
