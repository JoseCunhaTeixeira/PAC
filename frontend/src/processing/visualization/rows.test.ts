import { describe, expect, it } from "vitest";
import { checkRows } from "./rows";
import type { SchemaFact as Fact, SchemaMeasure as Measure } from "../../schema";

const measure = (changes: Partial<Measure>): Measure => ({
  name: "snr_db",
  kind: "number",
  value: 12,
  threshold: 6,
  bound: "min",
  passed: true,
  unit: "dB",
  of: "signal",
  over: "",
  ...changes,
});
const fact = (changes: Partial<Fact>): Fact => ({ label: "Stacked", value: "2 shots", of: "shots", tip: "", level: "neutral", ...changes });

describe("a card's Checks rows without a limit", () => {
  it("write one mark in the limit's cell, a fact's as a measure's reported only", () => {
    const rows = checkRows([measure({ threshold: null, bound: null })], [fact({}), fact({ label: "Refused by", level: "error" })], []);
    expect(rows.map((row) => row.limit)).toEqual(["—", "—", "—"]);
  });
});

describe("a card's Checks rows, in the four levels", () => {
  it("say a measure within its limit or without one nothing, beyond a limit for information an information, beyond any other a warning", () => {
    const within = measure({});
    const unlimited = measure({ name: "pulse_s", threshold: null, bound: null });
    const informing = measure({ name: "band_at_min_frequency", kind: "boolean", value: 1, threshold: 0, bound: "max", passed: false });
    const beyond = measure({ value: 3, passed: false });
    const rows = checkRows([within, unlimited, informing, beyond], [], ["band_at_min_frequency"]);
    expect(rows.map((row) => row.state)).toEqual(["pass", null, "info", "warning"]);
  });

  it("say a limit for information so, never as a rule broken", () => {
    const edge = measure({ name: "band_at_min_frequency", kind: "boolean", value: 1, threshold: 0, bound: "max", passed: false, unit: "" });
    const ridges = measure({ name: "competing_ridges", kind: "fraction", value: 0.036, threshold: 0.7, bound: "max", unit: "" });
    const rows = checkRows([edge, ridges, measure({})], [], ["band_at_min_frequency", "competing_ridges"]);
    expect(rows.map((row) => row.limit)).toEqual(["for information", "at most 70 % · for information", "at least 6 dB"]);
  });

  it("say a fact at its level: PACo's note an information, its mark a warning, its refusal an error", () => {
    const rows = checkRows(
      [],
      [fact({}), fact({ level: "info" }), fact({ level: "warning" }), fact({ level: "error" })],
      [],
    );
    expect(rows.map((row) => row.state)).toEqual([null, "info", "warning", "error"]);
  });
});
