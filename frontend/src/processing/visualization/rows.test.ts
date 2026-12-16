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

describe("a card's Checks rows, in the four levels", () => {
  it("say a measure within its limit or without one nothing, beyond a limit for information an information, beyond any other a warning", () => {
    const within = measure({});
    const unlimited = measure({ name: "pulse_s", threshold: null, bound: null });
    const informing = measure({ name: "band_at_min_frequency", kind: "boolean", value: 1, threshold: 0, bound: "max", passed: false });
    const beyond = measure({ value: 3, passed: false });
    const rows = checkRows([within, unlimited, informing, beyond], [], ["band_at_min_frequency"]);
    expect(rows.map((row) => row.state)).toEqual(["pass", null, "info", "warning"]);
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
