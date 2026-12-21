import { createContext, useContext, useEffect, useId, useState, type ChangeEvent, type KeyboardEvent } from "react";

// The numbers typed in a page's fields (kit's NumberInput and NumberField): typed freely, and
// checked. A field left empty (that may not be) or beyond its bounds is wrong: it says why, and
// the page's run bar waits until no field is.

/** The page's wrong fields (kit's `Page` keeps them): how many, and how a field says it is. */
export const WrongNumbers = createContext<{
  count: number;
  mark: (id: string, wrong: boolean) => void;
} | null>(null);

/** How many of the page's fields the run waits for. */
export function useWrongCount(): number {
  return useContext(WrongNumbers)?.count ?? 0;
}

/** Whether a number anywhere in `value` is NaN: a field left empty (JSON would send it as null). */
export function unfilled(value: unknown): boolean {
  if (typeof value === "number") return Number.isNaN(value);
  if (Array.isArray(value)) return value.some(unfilled);
  if (value && typeof value === "object") return Object.values(value).some(unfilled);
  return false;
}

/** A number's bounds: inclusive (`min`, `max`) or strict (`gt`, `lt`: most often a pair's
 * other value, which moves); unset or NaN, none. */
export interface Bounds {
  min?: number;
  max?: number;
  gt?: number;
  lt?: number;
}

const finite = (value: number | undefined): value is number => value !== undefined && Number.isFinite(value);

/** Each side's tighter bound: its value, and whether the value itself is out. */
function sidesOf({ min, max, gt, lt }: Bounds) {
  const low = finite(gt) && !(finite(min) && min > gt) ? { at: gt, strict: true } : finite(min) ? { at: min, strict: false } : null;
  const high = finite(lt) && !(finite(max) && max < lt) ? { at: lt, strict: true } : finite(max) ? { at: max, strict: false } : null;
  return { low, high };
}

// Two positions this near (m) are one place: a float's rounding, far under any receiver spacing.
export const POSITION_MARGIN_M = 1e-6;

/** Whether `oneM` and `otherM` (m) are one place, within POSITION_MARGIN_M. */
export const samePosition = (oneM: number, otherM: number): boolean => Math.abs(oneM - otherM) <= POSITION_MARGIN_M;

// Two times this near (s) are one: a float's rounding, far under a sample at any rate.
export const TIME_MARGIN_S = 1e-9;

/** Whether `oneS` and `otherS` (s) are one time, within TIME_MARGIN_S. */
export const sameTime = (oneS: number, otherS: number): boolean => Math.abs(oneS - otherS) <= TIME_MARGIN_S;

/** A place's number in metres as the pages and plots write it: "103.25", to the millimetre
 * (windows half a receiver spacing apart, float sums rounded), without trailing zeros, its
 * thousands as SI writes them. */
export const metresNumber = (valueM: number) => thousands(String(+valueM.toFixed(3)));
/** A place in metres as the pages write it: "103.25 m" (metresNumber). */
export const metresText = (valueM: number) => `${metresNumber(valueM)} m`;
/** A window's place as every page says it: "xmid 103.25 m" (the backend's xmid_text). */
export const xmidText = (xmidM: number) => `xmid ${metresText(xmidM)}`;

/** "1 window", "3 windows": `word` for one, `many` (`word` and an s) for any other count, the
 * count's thousands as SI writes them (the backend's plural). */
export const plural = (count: number, word: string, many = `${word}s`) =>
  `${thousands(String(count))} ${count === 1 ? word : many}`;

/** `value`'s nearest whole number, a half to the even one, as numpy rounds: as sigpipe classes a
 * soil's N for its colour (coordination_number_classes). The half is numpy's own, exact. */
export function roundHalfToEven(value: number): number {
  const below = Math.floor(value);
  const fraction = value - below;
  if (fraction < 0.5) return below;
  if (fraction > 0.5) return below + 1;
  return below % 2 === 0 ? below : below + 1;
}

/** A field's value as sent: a field left empty (NaN, or null) is none. */
export const bound = (value: number | null | undefined) =>
  value !== null && value !== undefined && Number.isFinite(value) ? value : null;

/** Whether `value` keeps to `bounds`. */
export function within(value: number, bounds: Bounds): boolean {
  const { low, high } = sidesOf(bounds);
  return (!low || (low.strict ? value > low.at : value >= low.at)) && (!high || (high.strict ? value < high.at : value <= high.at));
}

// A bound's significant digits in a hover, and how far its scaled value may be off a whole one
// and be it (a float's rounding).
const BOUND_DIGITS = 4;
const WHOLE_MARGIN = 1e-9;

/** `value`, a bound: whole, as it is (a count, 12 495); else to BOUND_DIGITS significant digits
 * rounded inwards (a lower bound up, an upper one down), so that every value its hover allows is
 * allowed (4/3 "1.334"). */
function boundWritten(value: number, lower: boolean): string {
  if (value === 0 || !Number.isFinite(value)) return written(value);
  const nearest = Math.round(value);
  if (Math.abs(value - nearest) <= WHOLE_MARGIN * Math.abs(value)) return written(nearest);
  const scale = 10 ** (BOUND_DIGITS - 1 - Math.floor(Math.log10(Math.abs(value))));
  const scaled = value * scale;
  const whole = Math.abs(scaled - Math.round(scaled)) <= WHOLE_MARGIN ? Math.round(scaled) : lower ? Math.ceil(scaled) : Math.floor(scaled);
  return written(whole / scale);
}

/** A field's bounds in symbols, a side a line, as its hover says them ("≥ 0 s", then "≤ 2.999
 * s"; "> 300 m/s") and its issue the side it breaks. */
export function boundsOf(bounds: Bounds, unit?: string): string | undefined {
  // A count's words ("receivers", "window lengths", "spacings out") read after 1 in the singular,
  // as plural says counts: the last of them in s loses it; a unit's symbol (s, m/s, Hz) as it is.
  const singular = (words: string) => {
    const each = words.split(" ");
    const at = each.findLastIndex((word) => word.length > 2 && word.endsWith("s"));
    return each.map((word, index) => (index === at ? word.slice(0, -1) : word)).join(" ");
  };
  const unitAfter = (value: number) =>
    !unit ? "" : value === 1 && /^[a-z ]+$/.test(unit) ? ` ${singular(unit)}` : ` ${unit}`;
  const { low, high } = sidesOf(bounds);
  const said = [
    low && `${low.strict ? ">" : "≥"} ${boundWritten(low.at, true)}${unitAfter(low.at)}`,
    high && `${high.strict ? "<" : "≤"} ${boundWritten(high.at, false)}${unitAfter(high.at)}`,
  ].filter(Boolean);
  return said.length ? said.join("\n") : undefined;
}

/** What is wrong with `value`, in a few words; null when nothing is: a bound broken, said as its
 * line of the hover ("≤ 2.999 s"). */
export function issueOf(
  value: number,
  bounds: Bounds,
  { optional, unit, whole = false }: { optional?: string; unit?: string; whole?: boolean },
): string | null {
  if (Number.isNaN(value)) return optional === undefined ? "Required" : null;
  if (whole && !Number.isInteger(value)) return "A whole number";
  const { low, high } = sidesOf(bounds);
  if (low && !within(value, low.strict ? { gt: low.at } : { min: low.at })) {
    return boundsOf(low.strict ? { gt: low.at } : { min: low.at }, unit) ?? null;
  }
  if (high && !within(value, high.strict ? { lt: high.at } : { max: high.at })) {
    return boundsOf(high.strict ? { lt: high.at } : { max: high.at }, unit) ?? null;
  }
  return null;
}

/** A hover's lines: what the field means, then its bounds. */
export function tipOf(...lines: (string | undefined)[]): string | undefined {
  return lines.filter(Boolean).join("\n") || undefined;
}

/** A number written out, its thousands as SI writes them: a narrow space from five digits on,
 * none in four (1000, 12 500); a decimal point. */
export function thousands(text: string): string {
  const [whole, decimals] = text.split(".");
  const digits = whole.replace("-", "");
  const grouped = digits.length > 4 ? digits.replace(/\B(?=(\d{3})+(?!\d))/g, "\u202f") : digits;
  return (whole.startsWith("-") ? "-" : "") + grouped + (decimals !== undefined ? `.${decimals}` : "");
}

/** A number as a hover or a field writes it: no trailing zeros, six decimals at most. */
export const written = (value: number) =>
  thousands(value.toLocaleString("en-US", { maximumFractionDigits: 6, useGrouping: false }));

/** A number as the pages write a value: about 3 significant digits, its thousands as SI
 * writes them, a dash for none. */
export function num(value: number | null | undefined, digits = 3): string {
  if (value == null || !Number.isFinite(value)) return "—";
  const a = Math.abs(value);
  if (a >= 1_000) return thousands(String(Math.round(value)));
  if (a === 0) return "0";
  const decimals = Math.max(0, Math.min(4, digits - 1 - Math.floor(Math.log10(a))));
  // Without trailing zeros: 0.5, not 0.500; a negative value too small for its digits, 0.
  const text = value.toFixed(decimals);
  const trimmed = text.includes(".") ? text.replace(/\.?0+$/, "") : text;
  return trimmed === "-0" ? "0" : trimmed;
}

/** A fraction in percents, to `digits` significant digits as `num` writes every number (0.234 is
 * "23.4 %", 0.0004 "0.04 %"): the one way a fraction is written. */
export function pct(value: number | null | undefined, digits = 3): string {
  return value == null || !Number.isFinite(value) ? "—" : `${num(100 * value, digits)} %`;
}

/** A range with its unit. */
export function range(r: [number, number] | null | undefined, unit: string, digits = 3): string {
  return r ? `${num(r[0], digits)}–${num(r[1], digits)} ${unit}` : "—";
}

const same = (a: number, b: number) => a === b || (Number.isNaN(a) && Number.isNaN(b));

/** A number field's state: its input's props, and its issue when it shows. The field may be
 * emptied and rewritten. A number within the bounds is taken as it is typed (`takenOnLeave`:
 * once the field is left or Enter pressed, Escape putting the value back); emptied, the value
 * is NaN; beyond a bound, the value stays and the number stays as typed, wrong. An issue shows
 * once the field is left, and as it is typed in a field entered wrong. */
export function useNumberDraft({
  value,
  onChange,
  min,
  max,
  gt,
  lt,
  optional,
  unit,
  whole = false,
  takenOnLeave = false,
}: {
  value: number;
  onChange: (value: number) => void;
  /** Its bounds (see Bounds): a pair's other value, a strict one, that moves. */
  min?: number;
  max?: number;
  gt?: number;
  lt?: number;
  /** May be left empty (NaN): the word shown then, such as "auto". */
  optional?: string;
  /** The value's unit, in its issues' words. */
  unit?: string;
  /** A count (samples, steps, an order): a fraction is wrong. */
  whole?: boolean;
  /** The number taken once the field is left or Enter pressed, not as it is typed: a change
   * each value an edit of its own (a drawing's, undone in one step). */
  takenOnLeave?: boolean;
}) {
  // The text typed and the value it goes with: set aside once the value changes elsewhere.
  const [draft, setDraft] = useState<{ text: string; value: number } | null>(null);
  const [focused, setFocused] = useState(false);
  // Whether the field was wrong when entered: its issue then shows as it is typed.
  const [flagged, setFlagged] = useState(false);
  const typed = draft !== null && same(draft.value, value) ? draft.text : null;
  const currentValue = typed === null ? value : typed === "" ? Number.NaN : Number(typed);
  const bounds = { min, max, gt, lt };
  const issue = issueOf(currentValue, bounds, { optional, unit, whole });
  const shown = issue !== null && (!focused || flagged) ? issue : null;

  const mark = useContext(WrongNumbers)?.mark;
  const id = useId();
  const wrong = issue !== null;
  useEffect(() => {
    if (!wrong || !mark) return;
    mark(id, true);
    return () => mark(id, false);
  }, [mark, id, wrong]);

  // A number typed beyond a bound that has moved since (the workers' when more windows are
  // selected), within it now: taken (one taken on leave, once the field is left).
  const due =
    typed !== null &&
    !(takenOnLeave && focused) &&
    Number.isFinite(currentValue) &&
    within(currentValue, bounds) &&
    !same(currentValue, value);
  useEffect(() => {
    if (due) onChange(currentValue);
  });
  // Taken on leave: the number typed, unless it is wrong (it then stays as typed).
  const take = () => {
    if (typed === null || issue !== null) return;
    if (!same(currentValue, value)) onChange(currentValue);
    setDraft(null);
  };

  return {
    issue: shown,
    input: {
      type: "number",
      min,
      max,
      placeholder: optional,
      value: typed ?? (Number.isFinite(value) ? value : ""),
      className: shown ? "invalid" : undefined,
      "aria-invalid": shown ? true : undefined,
      onChange: (event: ChangeEvent<HTMLInputElement>) => {
        const text = event.target.value;
        if (takenOnLeave) return setDraft({ text, value });
        const parsed = text === "" ? Number.NaN : Number(text);
        const taken = Number.isNaN(parsed) || within(parsed, bounds);
        if (taken) onChange(parsed);
        setDraft({ text, value: taken ? parsed : value });
      },
      onKeyDown: (event: KeyboardEvent<HTMLInputElement>) => {
        if (!takenOnLeave) return;
        if (event.key === "Enter") take();
        else if (event.key === "Escape") setDraft(null);
      },
      onFocus: () => {
        setFocused(true);
        setFlagged(issue !== null);
      },
      onBlur: () => {
        setFocused(false);
        setFlagged(false);
        if (takenOnLeave) return take();
        // A number beyond the bounds stays as typed; any other shows as the value.
        if (!(Number.isFinite(currentValue) && !within(currentValue, bounds))) setDraft(null);
      },
    },
  } as const;
}
