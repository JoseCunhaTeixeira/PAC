import type { SchemaVelocityType as VelocityType, SchemaWaveType as WaveType } from "../schema";
/** A velocity type's axis, as the plots write it. */
export const VELOCITY_AXES: Record<VelocityType, string> = {
  phase: "Phase velocity (m/s)",
  group: "Group velocity (m/s)",
};

/** The waves PAC's lines are of: Rayleigh waves, as the server's (pac.runners.computing). */
export const WAVE_TYPE: WaveType = "rayleigh";

/** A mode's name, of its wave and its number: rayleigh_0 the fundamental mode of Rayleigh waves,
 * rayleigh_1 the next… */
export function modeName(waveType: WaveType, mode: number): string {
  return `${waveType}_${mode}`;
}
