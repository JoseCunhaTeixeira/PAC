/** What the assistant tries, as the AI agent's settings popup shows it: a field of text a choice
 * (CHOICE_FIELDS), its values written (textsOf) and read back (choicesOf) the way people type them,
 * PACo's refusal sorted by field (reasonsOf). PACo's model checks the values themselves. */
import { refusalsOf } from "../api";
import type { SchemaChoices as Choices } from "../schema";

export type ChoiceKey = keyof Choices;
export type ChoiceTexts = Record<ChoiceKey, string>;

/** A choice's field: its label and hint, how its text reads (a list of numbers or of fractions, or
 * one number), and the word a list writes for null (`empty`: the step's usual rule, or none). */
export interface ChoiceField {
  key: ChoiceKey;
  label: string;
  hint: string;
  kind: "numbers" | "fractions" | "number";
  empty?: string;
}

/** Every choice, in PACo's order (its choices.yaml's). */
export const CHOICE_FIELDS: readonly ChoiceField[] = [
  { key: "place_count", label: "Windows per set", hint: "Along the profile; each once on a short profile", kind: "number" },
  { key: "window_receiver_counts", label: "Window lengths", hint: "Receivers", kind: "numbers" },
  {
    key: "reach_fractions",
    label: "Farthest shot, active profile",
    hint: "Fractions of the survey's reach, or usual (the profile's)",
    kind: "fractions",
    empty: "usual",
  },
  { key: "nearest_window_lengths", label: "Nearest shot, active profile", hint: "Window lengths from the middle, or none", kind: "numbers", empty: "none" },
  { key: "correlated_nearest_window_lengths", label: "Nearest shot, passive-active profile", hint: "Window lengths from the middle", kind: "numbers" },
  { key: "correlated_farthest_window_lengths", label: "Farthest shot, passive-active profile", hint: "Window lengths from the middle", kind: "numbers" },
  { key: "standard_mute_min_velocity_m_per_s", label: "Standard mute, slowest", hint: "m/s", kind: "number" },
  { key: "standard_mute_max_velocity_m_per_s", label: "Standard mute, fastest", hint: "m/s", kind: "number" },
  { key: "mute_cone_widening", label: "Mute cone's widening", hint: "A factor over 1", kind: "number" },
  { key: "segment_crossing_counts", label: "Segments, passive profile", hint: "Times the slowest wave crosses the window", kind: "numbers" },
  { key: "selection_thresholds", label: "Segment selection, passive profile", hint: "f-k energy thresholds, or off", kind: "numbers", empty: "off" },
  { key: "image_min_frequency_hz", label: "Images, lowest frequency", hint: "Hz, within each profile's usable band", kind: "number" },
  { key: "image_max_frequency_hz", label: "Images, highest frequency", hint: "Hz, within each profile's usable band", kind: "number" },
  { key: "image_min_velocity_m_per_s", label: "Images, slowest phase velocity", hint: "m/s", kind: "number" },
  { key: "image_max_velocity_m_per_s", label: "Images, fastest phase velocity", hint: "m/s", kind: "number" },
];

/** Why a text with a comma between two digits is refused: a decimal comma, never two values. */
export const DECIMAL_COMMA = "Write 1.5, not 1,5; a space after each comma";

/** A list's value: a number, a fraction (numerator, denominator) or null. */
type Item = number | [number, number] | null;
type Read<T> = { value: T } | { reason: string };

/** Each choice's values as text: a list's joined by commas, its nulls in its word, its fractions n/d. */
export function textsOf(choices: Choices): ChoiceTexts {
  const texts: Partial<ChoiceTexts> = {};
  for (const field of CHOICE_FIELDS) {
    const value = choices[field.key];
    const items = (field.kind === "number" ? [value] : value) as Item[];
    texts[field.key] = items.map((item) => (item === null ? (field.empty ?? "") : Array.isArray(item) ? item.join("/") : String(item))).join(", ");
  }
  return texts as ChoiceTexts;
}

/** The choices `texts` give, values apart by commas or spaces (a field's word in any case, a lone
 * number in a fractions field n/1); else why each field's text cannot be read, by field. */
export function choicesOf(
  texts: ChoiceTexts,
): { choices: Choices; unreadable: null } | { choices: null; unreadable: Partial<Record<ChoiceKey, string>> } {
  const values: Partial<Record<ChoiceKey, Item | Item[]>> = {};
  const unreadable: Partial<Record<ChoiceKey, string>> = {};
  for (const field of CHOICE_FIELDS) {
    const read = readText(field, texts[field.key]);
    if ("reason" in read) unreadable[field.key] = read.reason;
    else values[field.key] = read.value;
  }
  return Object.keys(unreadable).length > 0 ? { choices: null, unreadable } : { choices: values as Choices, unreadable: null };
}

function readText(field: ChoiceField, text: string): Read<Item | Item[]> {
  if (/\d,\d/.test(text)) return { reason: DECIMAL_COMMA };
  const items: Item[] = [];
  for (const token of text.replace(/\s*\/\s*/g, "/").split(/[\s,]+/).filter(Boolean)) {
    const read = readToken(field, token);
    if ("reason" in read) return read;
    items.push(read.value);
  }
  if (field.kind !== "number") return { value: items };
  return items.length === 1 ? { value: items[0] } : { reason: "One number" };
}

function readToken(field: ChoiceField, token: string): Read<Item> {
  if (field.empty !== undefined && token.toLowerCase() === field.empty) return { value: null };
  if (field.kind !== "fractions") {
    const number = Number(token);
    return Number.isFinite(number) ? { value: number } : { reason: `Not a number: ${token}` };
  }
  const parts = token.split("/");
  const [numerator, denominator] = parts.map(Number);
  const whole = parts.length === 1 ? 1 : denominator;
  return parts.length <= 2 && !parts.includes("") && Number.isInteger(numerator) && Number.isInteger(whole)
    ? { value: [numerator, whole] }
    : { reason: `Not a fraction: ${token}` };
}

/** PACo's refusal of the choices: a field's first reason at it, every other reason whole. */
export interface ChoiceReasons {
  byKey: Partial<Record<ChoiceKey, string>>;
  whole: string[];
}

const KEYS = new Set<string>(CHOICE_FIELDS.map(({ key }) => key));

export function reasonsOf(error: unknown): ChoiceReasons {
  const reasons: ChoiceReasons = { byKey: {}, whole: [] };
  for (const { place, reason } of refusalsOf(error)) {
    const [key] = place;
    if (typeof key === "string" && KEYS.has(key)) reasons.byKey[key as ChoiceKey] ??= reason;
    else reasons.whole.push(reason);
  }
  return reasons;
}
