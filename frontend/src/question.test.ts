import { describe, expect, it } from "vitest";
import { answerText, leftOutPlaces } from "./question";

describe("answerText", () => {
  it("names a row kept by its number and its label", () => {
    expect(answerText({ kind: "row", number: 2, label: "9 receivers" })).toBe("Row 2: 9 receivers");
  });

  it("says none is left out when none is: those left out before taken back too", () => {
    expect(answerText({ kind: "invert", leftOutM: [] })).toBe("Invert, leaving none out");
  });

  it("names the windows left out by their middles, in order along the line", () => {
    expect(answerText({ kind: "invert", leftOutM: [42, 39] })).toBe("Invert, leaving out 39 m and 42 m");
    expect(answerText({ kind: "invert", leftOutM: [45, 2.5, 39] })).toBe("Invert, leaving out 2.5 m, 39 m and 45 m");
  });

  it("sends the text typed, trimmed", () => {
    expect(answerText({ kind: "typed", text: "  Go back to the mute.\n" })).toBe("Go back to the mute.");
  });
});

describe("leftOutPlaces", () => {
  const placesM = [4, 6, 8, 10];

  it("starts from the windows the question leaves out", () => {
    expect([...leftOutPlaces(placesM, [6, 10.000_000_1], {})]).toEqual([1, 3]);
  });

  it("follows the user's clicks over them", () => {
    expect([...leftOutPlaces(placesM, [6, 10], { 1: false, 2: true })].sort()).toEqual([2, 3]);
  });
});
