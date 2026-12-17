import { describe, expect, it } from "vitest";
import { answeringOf, answerText, keptRow, leftOutPlaces, PICKED_BY_YOU, windowCheck } from "./question";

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

describe("answeringOf", () => {
  const question = "shots/assistant/3/questions/2.json";

  it("names the question as given, and the row kept or the windows left out; a remark nothing more", () => {
    expect(answeringOf(question, { kind: "row", number: 4, label: "11 receivers" })).toEqual({ question, row: 4 });
    expect(answeringOf(question, { kind: "invert", leftOutM: [42, 39] })).toEqual({ question, left_out_m: [42, 39] });
    expect(answeringOf(question, { kind: "invert", leftOutM: [] })).toEqual({ question, left_out_m: [] });
    expect(answeringOf(question, { kind: "typed", text: "Go back a step" })).toEqual({ question });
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

describe("windowCheck", () => {
  const air = { check: "air_wave", said: "40 % of its points at 300-380 m/s: the air wave.", refuses: true };
  const note = { check: "a_change", said: "A change shared with its right side.", refuses: false };

  it("badges a refused or marked curve, its hover what it is and then each mark", () => {
    expect(windowCheck({ verdict: "refused", marks: [air, note] })).toEqual({
      badge: "Refused",
      lines: ["Refused", air.said, note.said],
    });
    expect(windowCheck({ verdict: "marked", marks: [note] })).toEqual({ badge: "Marked", lines: ["Marked", note.said] });
  });

  it("badges no curve that passed, its notes still said", () => {
    expect(windowCheck({ verdict: "passed", marks: [] })).toEqual({ badge: null, lines: [] });
    expect(windowCheck({ verdict: "passed", marks: [note] })).toEqual({ badge: null, lines: ["Passed", note.said] });
  });

  it("says a curve picked by hand is yours, alone", () => {
    expect(windowCheck(PICKED_BY_YOU)).toEqual({ badge: null, lines: ["Picked by you"] });
  });

  it("says nothing of a window not checked", () => {
    expect(windowCheck(undefined)).toEqual({ badge: null, lines: [] });
  });
});

describe("keptRow", () => {
  const set = { title: "Window length", rows: [{ label: "12 receivers" }, { label: "24 receivers" }] };

  it("finds the row a step's line of the history kept, at its step and by its label", () => {
    expect(keptRow(set, { where: "Window length", said: "24 receivers" })).toBe(1);
  });

  it("finds none where the line names no row of the set, or another step", () => {
    expect(keptRow(set, { where: "Window length", said: "36 receivers" })).toBeNull();
    expect(keptRow(set, { where: "Shots used", said: "24 receivers" })).toBeNull();
  });
});
