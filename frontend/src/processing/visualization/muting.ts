import type { MuteOverlay } from "../../plots/ProfileGather";
import type { SchemaRecordMuting as RecordMuting } from "../../schema";

// A run's record's mute, as its card says it ran, over the record's gather.

/** The overlay of a record's mute (`muting`, its card's) over its gather, each trace `offsetsM`
 * from the shot (the gather's, along the ground as the mute measured them): what it removed veiled.
 * The record shown is preprocessed, its trigger already shifted: no shift. A bound left out is
 * none. */
export function muteOverlay(muting: RecordMuting, offsetsM: number[]): MuteOverlay {
  return {
    offsetsM,
    minTimeS: muting.min_time_s ?? 0,
    maxTimeS: muting.max_time_s ?? Infinity,
    minVelocityMPerS: muting.min_velocity_m_per_s ?? 0,
    maxVelocityMPerS: muting.max_velocity_m_per_s ?? 0,
    pulseDurationS: muting.pulse_duration_s,
    taperDurationS: muting.taper_duration_s,
  };
}
