import type { SchemaProfile as Profile } from "../schema";

// What a profile's records set the settings' limits by. Files that differ (their lengths, their
// triggers): the least of each is the reference, so that every record keeps to the limits; the
// pages list every value the files say.

/** The receivers' usual spacing (m), as sigpipe takes it (a profile's, a placed profile's): the median
 * of the gaps between `positionsM` in order; null without two receivers. */
export function receiverSpacingM(positionsM: readonly number[]): number | null {
  const sortedM = [...positionsM].sort((a, b) => a - b);
  const gapsM = sortedM.slice(1).map((positionM, i) => positionM - sortedM[i]).sort((a, b) => a - b);
  if (gapsM.length === 0) return null;
  const middle = gapsM.length >> 1;
  return gapsM.length % 2 ? gapsM[middle] : (gapsM[middle - 1] + gapsM[middle]) / 2;
}

/** The shortest record, s: its last sample's time. */
export function shortestRecord(profile: Profile): number {
  const durationsS = profile.records.map((record) => record.duration_s).filter((durationS) => Number.isFinite(durationS));
  return durationsS.length ? Math.min(...durationsS) : 0;
}

/** One sample, s (the records share their sampling: sigpipe refuses a profile otherwise). */
export function sampleOf(profile: Profile): number {
  return 1 / (profile.records[0]?.sampling_frequency_hz || 1);
}

/** Where the records' data end once the muting moves them by the trigger, the first to end:
 * each record's length less the trigger typed or, left empty (null, or NaN once emptied), its
 * file's own (none said: not moved). As sigpipe checks a preset (its _steps_muting_rules). */
export function dataEnd(profile: Profile, triggerTimeS: number | null): number {
  const typedS = triggerTimeS !== null && Number.isFinite(triggerTimeS) ? triggerTimeS : null;
  const endsS = profile.records.map((record) => record.duration_s - (typedS ?? record.trigger_time_s ?? 0));
  const finiteEndsS = endsS.filter((endS) => Number.isFinite(endS));
  return finiteEndsS.length ? Math.min(...finiteEndsS) : 0;
}

/** What a trigger left empty takes, in its field's words: each record's own, its file's (none
 * said: not moved), as sigpipe's Shift takes it; one value where they agree, else "per file". */
export function ownTrigger(profile: Profile): string {
  const triggersS = distinct(profile.records.map((record) => record.trigger_time_s ?? 0));
  return triggersS.length > 1 ? "per file" : String(triggersS[0] ?? 0);
}

/** A record's time (its length, its trigger), s, as every page says it: to a tenth of a
 * millisecond. */
export function recordTime(timeS: number): number {
  return +timeS.toFixed(4);
}

/** Each value once, from the least, as the pages list the files' lengths and triggers. */
export function distinct(values: readonly number[]): number[] {
  return [...new Set(values.filter((value) => Number.isFinite(value)).map(recordTime))].sort((a, b) => a - b);
}
