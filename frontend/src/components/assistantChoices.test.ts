import { expect, test } from "vitest";
import { Refused } from "../api";
import type { SchemaChoices as Choices } from "../schema";
import { CHOICE_FIELDS, DECIMAL_COMMA, choicesOf, reasonsOf, textsOf } from "./assistantChoices";

// PACo's choices.yaml, as /agent/choices gives it.
const PACOS: Choices = {
  place_count: 12,
  window_receiver_counts: [5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47],
  reach_fractions: [null, [1, 8], [1, 4], [1, 2], [1, 1]],
  nearest_window_lengths: [null, 0.5, 1.0],
  correlated_nearest_window_lengths: [0.0, 0.5, 1.0],
  correlated_farthest_window_lengths: [1.0, 2.0, 3.0, 4.0],
  standard_mute_min_velocity_m_per_s: 80.0,
  standard_mute_max_velocity_m_per_s: 1500.0,
  mute_cone_widening: 1.5,
  segment_crossing_counts: [3, 5, 7, 10, 15],
  selection_thresholds: [null, 0.05, 0.1, 0.2, 0.3, 0.4],
  image_min_frequency_hz: 0.0,
  image_max_frequency_hz: 100.0,
  image_min_velocity_m_per_s: 1.0,
  image_max_velocity_m_per_s: 1000.0,
};

test("every choice a field, in PACo's order", () => {
  expect(CHOICE_FIELDS.map(({ key }) => key)).toEqual(Object.keys(PACOS));
});

test("PACo's values as text", () => {
  const texts = textsOf(PACOS);

  expect(texts.window_receiver_counts).toBe("5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47");
  expect(texts.reach_fractions).toBe("usual, 1/8, 1/4, 1/2, 1/1");
  expect(texts.nearest_window_lengths).toBe("none, 0.5, 1");
  expect(texts.selection_thresholds).toBe("off, 0.05, 0.1, 0.2, 0.3, 0.4");
  expect([texts.standard_mute_min_velocity_m_per_s, texts.mute_cone_widening, texts.place_count]).toEqual(["80", "1.5", "12"]);
  expect([texts.image_min_frequency_hz, texts.image_max_frequency_hz, texts.image_max_velocity_m_per_s]).toEqual(["0", "100", "1000"]);
});

test("text read back gives the values", () => {
  expect(choicesOf(textsOf(PACOS)).choices).toEqual(PACOS);
});

test("words and fractions read whatever their spacing and case", () => {
  const read = choicesOf({ ...textsOf(PACOS), reach_fractions: "Usual ,1 / 8, 1", selection_thresholds: "OFF 0.1" });

  expect(read.choices?.reach_fractions).toEqual([null, [1, 8], [1, 1]]);
  expect(read.choices?.selection_thresholds).toEqual([null, 0.1]);
});

test("a decimal comma is refused, never read as two values", () => {
  const read = choicesOf({ ...textsOf(PACOS), correlated_farthest_window_lengths: "1, 1,5, 2", mute_cone_widening: "1,5" });

  expect(read.unreadable).toEqual({ correlated_farthest_window_lengths: DECIMAL_COMMA, mute_cone_widening: DECIMAL_COMMA });
});

test("a fraction's parts are whole numbers, as PACo takes them", () => {
  expect(choicesOf({ ...textsOf(PACOS), reach_fractions: "0.5" }).unreadable).toEqual({ reach_fractions: "Not a fraction: 0.5" });
  expect(choicesOf({ ...textsOf(PACOS), reach_fractions: "1/2.5" }).unreadable).toEqual({ reach_fractions: "Not a fraction: 1/2.5" });
  expect(choicesOf({ ...textsOf(PACOS), reach_fractions: "2, 3/4" }).choices?.reach_fractions).toEqual([
    [2, 1],
    [3, 4],
  ]);
});

test("what is not a value is said at its field", () => {
  const read = choicesOf({
    ...textsOf(PACOS),
    window_receiver_counts: "5, usual",
    reach_fractions: "1/x",
    standard_mute_max_velocity_m_per_s: "80 90",
  });

  expect(read.unreadable).toEqual({
    window_receiver_counts: "Not a number: usual",
    reach_fractions: "Not a fraction: 1/x",
    standard_mute_max_velocity_m_per_s: "One number",
  });
});

test("PACo's refusal sorted by field, a field's first reason, the rest whole", () => {
  const refused = new Refused(422, [
    { loc: ["body", "window_receiver_counts", 0], msg: "Input should be greater than or equal to 3" },
    { loc: ["body", "window_receiver_counts"], msg: "Tuple should have at least 1 item after validation, not 0" },
    { loc: ["body"], msg: "Input should be a valid dictionary or object to extract fields from" },
  ]);

  expect(reasonsOf(refused)).toEqual({
    byKey: { window_receiver_counts: "Input should be greater than or equal to 3" },
    whole: ["Input should be a valid dictionary or object to extract fields from"],
  });
});

test("a refusal at no field is said whole", () => {
  expect(reasonsOf(new Refused(503, "PAC is restarting."))).toEqual({ byKey: {}, whole: ["PAC is restarting."] });
  expect(reasonsOf(new Error("Failed to fetch"))).toEqual({ byKey: {}, whole: ["Failed to fetch"] });
});
