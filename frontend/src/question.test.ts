import { describe, expect, it } from "vitest";
import { answerText } from "./question";

describe("answerText", () => {
  it("names a row kept by its number and its label", () => {
    expect(answerText({ kind: "row", number: 2, label: "9 receivers" })).toBe("Row 2: 9 receivers");
  });

  it("inverts every window when none is left out", () => {
    expect(answerText({ kind: "invert", leftOutM: [] })).toBe("Invert");
  });

  it("names the windows left out by their middles, in order along the line", () => {
    expect(answerText({ kind: "invert", leftOutM: [42, 39] })).toBe("Invert, leaving out 39 m and 42 m");
    expect(answerText({ kind: "invert", leftOutM: [45, 2.5, 39] })).toBe("Invert, leaving out 2.5 m, 39 m and 45 m");
  });

  it("sends the text typed, trimmed", () => {
    expect(answerText({ kind: "typed", text: "  Go back to the mute.\n" })).toBe("Go back to the mute.");
  });
});
