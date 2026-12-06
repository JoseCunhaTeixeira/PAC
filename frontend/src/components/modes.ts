/** The waves a curve or an image is of, named in full. */
export type WaveType = "rayleigh" | "love";

/** Which velocities a curve or an image holds: the waves' phase velocities, or their group
 * velocities (FTAN's). */
export type VelocityType = "phase" | "group";

/** A velocity type's axis, as the plots write it. */
export const VELOCITY_AXES: Record<VelocityType, string> = {
  phase: "Phase velocity (m/s)",
  group: "Group velocity (m/s)",
};

/** A mode picked on a line, and the windows holding a curve of it. */
export interface ModeCount {
  mode: number;
  window_count: number;
}

/** The waves PAC's lines are of: Rayleigh waves, as the server's (masw.runners.computing). */
export const WAVE_TYPE: WaveType = "rayleigh";

/** A mode's name, of its wave and its number: rayleigh_0 the fundamental mode of Rayleigh waves,
 * rayleigh_1 the next… */
export function modeName(waveType: WaveType, mode: number): string {
  return `${waveType}_${mode}`;
}
