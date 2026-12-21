import type { SchemaVelocityType as VelocityType, SchemaWaveType as WaveType } from "../schema";
/** A velocity type's axis, as the plots write it. */
export const VELOCITY_AXES: Record<VelocityType, string> = {
  phase: "Phase velocity (m/s)",
  group: "Group velocity (m/s)",
};

/** The waves PAC's profiles are of: Rayleigh waves, as the server's (pac.runners.computing). */
export const WAVE_TYPE: WaveType = "rayleigh";

/** A mode's name, of its wave and its number: rayleigh_0 the fundamental mode of Rayleigh waves,
 * rayleigh_1 the next… */
export function modeName(waveType: WaveType, mode: number): string {
  return `${waveType}_${mode}`;
}

/** The curves' colours over a dispersion image, in the order of its window's curves: the first
 * white, seen on the image's dark. */
export const CURVE_COLORS = ["#ffffff", "#ff5050", "#50ff90", "#ffd24d", "#5ab8ff", "#ff8cf0"];
