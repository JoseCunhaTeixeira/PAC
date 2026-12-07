export const API = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

// [x, z] in meters; y is always 0 and is hardcoded on the backend, not tracked here.
export type Position = [number, number];

export interface Acquisition {
  folder_path: string;
  files: string[];
  durations: number[];
  sampling_frequencies: number[];
  source_positions: Position[];
  receiver_positions: Position[];
  // Each record's trigger, s after its first sample, from its file; null: not said (absent
  // from an older backend).
  triggers?: (number | null)[];
  kind: string; // "active" or "passive"
  modes: string[]; // the modes it can be processed in
}

// A profile's name: its folder's, in the input folder.
export function profileName(acquisition: Acquisition): string {
  return acquisition.folder_path.replace(/[\\/]+$/, "").split(/[\\/]/).pop() ?? "";
}

export interface Windowing {
  length: number;
  step: number;
  // m from a window's middle; null (NaN in its field): none, the nearest from 0, the farthest at
  // any distance.
  min_distance: number | null;
  max_distance: number | null;
}

export interface Muting {
  min_time: number | null;
  max_time: number | null;
  min_velocity: number | null;
  max_velocity: number | null;
  pulse_duration: number | null; // null: one sample
  taper_sample_count: number | null; // null: none
}

export interface Dispersion {
  min_frequency: number;
  max_frequency: number;
  min_velocity: number;
  max_velocity: number;
  velocity_count: number;
}
