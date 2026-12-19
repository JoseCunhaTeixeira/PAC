import { describe, expect, it } from "vitest";
import {
  bound,
  boundsOf,
  issueOf,
  metresNumber,
  num,
  pct,
  plural,
  range,
  roundHalfToEven,
  thousands,
  tipOf,
  within,
  written,
  xmidText,
} from "./numbers";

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

  it("writes a bound to four significant digits, inwards: every value it allows is allowed", () => {
    expect(boundsOf({ min: 4 / 3 }, "Hz")).toBe("≥ 1.334 Hz");
    expect(boundsOf({ gt: Math.SQRT2 })).toBe("> 1.415");
    expect(boundsOf({ max: 2 / 3 }, "s")).toBe("≤ 0.6666 s");
    expect(boundsOf({ min: 0, max: 2.999 }, "s")).toBe("≥ 0 s\n≤ 2.999 s");
    expect(boundsOf({ max: 12_500 })).toBe("≤ 12\u202f500");
  });

  it("writes a whole bound whole, however many its digits: the bound the field holds", () => {
    expect(boundsOf({ min: 12_495 })).toBe("≥ 12\u202f495");
    expect(boundsOf({ max: 1_234_567 })).toBe("≤ 1\u202f234\u202f567");
    // A float's sum a hair off a whole one is that one.
    expect(boundsOf({ min: 0.1 * 3 * 10_000 })).toBe("≥ 3000");
  });

  it("says a count's word as it reads after its number", () => {
    expect(boundsOf({ min: 1, max: 40 }, "receivers")).toBe("≥ 1 receiver\n≤ 40 receivers");
    expect(boundsOf({ min: 1 }, "window lengths")).toBe("≥ 1 window length");
    // The last of its words that is a count's: "spacings out", "points per wavelength".
    expect(boundsOf({ min: 1, max: 10 }, "spacings out")).toBe("≥ 1 spacing out\n≤ 10 spacings out");
    expect(boundsOf({ min: 1 }, "points per wavelength")).toBe("≥ 1 point per wavelength");
    // A unit's symbol stays as it is.
    expect(boundsOf({ min: 1 }, "s")).toBe("≥ 1 s");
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

  it("writes a negative value too small for its digits as 0, not -0", () => {
    expect(num(-0.00001, 2)).toBe("0");
    expect(num(-0)).toBe("0");
    expect(num(-0.5)).toBe("-0.5");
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
    // To its significant digits, as every number: the one way a fraction is written.
    expect(pct(0.234)).toBe("23.4 %");
    expect(pct(0.234, 2)).toBe("23 %");
    expect(pct(0.000_4, 2)).toBe("0.04 %");
    expect(pct(0)).toBe("0 %");
    expect(pct(Number.NaN)).toBe("—");
    expect(range([5, 40], "Hz")).toBe("5–40 Hz");
    expect(range(null, "Hz")).toBe("—");
  });
});

describe("a number rounded as numpy rounds", () => {
  it("goes to the nearest whole number, a half to the even one", () => {
    expect([8.5, 7.5, 9.4, 9.6, 3, -2.5].map(roundHalfToEven)).toEqual([8, 8, 9, 10, 3, -2]);
  });
});

describe("a place", () => {
  it("is said to the millimetre on every plot, without trailing zeros, its thousands as SI writes them", () => {
    expect([67.8812, -12.8, 9.4334, 16.66, -63.0912, 15, 12_345.5].map(metresNumber)).toEqual([
      "67.881",
      "-12.8",
      "9.433",
      "16.66",
      "-63.091",
      "15",
      "12\u202f345.5",
    ]);
  });
});

describe("a window's place", () => {
  it("is said to the millimetre, without trailing zeros, its thousands as SI writes them", () => {
    expect([2.5, 103.25, 0.125, 100, 12_345.5, 0.1 + 0.2].map(xmidText)).toEqual([
      "xmid 2.5 m",
      "xmid 103.25 m",
      "xmid 0.125 m",
      "xmid 100 m",
      "xmid 12\u202f345.5 m",
      "xmid 0.3 m",
    ]);
  });
});

describe("a count of things", () => {
  it("says the word for one, its plural for any other count", () => {
    expect([plural(1, "window"), plural(3, "window"), plural(0, "window"), plural(12_500, "sample")]).toEqual([
      "1 window",
      "3 windows",
      "0 windows",
      "12\u202f500 samples",
    ]);
    expect(plural(2, "child", "children")).toBe("2 children");
  });
});
