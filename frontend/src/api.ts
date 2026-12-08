export const API = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

/** `url`'s JSON (`init`: the request, a pick's POST or DELETE); a failed answer an Error saying
 * what the server detailed, else its status. */
export async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(body?.detail ?? `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

// [x, z] in meters; y is always 0 and is hardcoded on the backend, not tracked here.
export type Position = [number, number];

export interface Acquisition {
  folder_path: string;
  files: string[];
  durations_s: number[];
  sampling_frequencies_hz: number[];
  source_positions_m: Position[];
  receiver_positions_m: Position[];
  // Each record's trigger, s after its first sample, from its file; null: not said (absent
  // from an older backend).
  trigger_times_s?: (number | null)[];
  kind: string; // "active" or "passive"
  modes: string[]; // the modes it can be processed in
}

// A profile's name: its folder's, in the input folder.
export function profileName(acquisition: Acquisition): string {
  return acquisition.folder_path.replace(/[\\/]+$/, "").split(/[\\/]/).pop() ?? "";
}

export interface Windowing {
  receiver_count: number;
  receiver_step: number;
  // m from a window's middle; null (NaN in its field): none, the nearest from 0, the farthest at
  // any distance.
  min_distance_m: number | null;
  max_distance_m: number | null;
}

export interface Muting {
  min_time_s: number | null;
  max_time_s: number | null;
  min_velocity_m_per_s: number | null;
  max_velocity_m_per_s: number | null;
  pulse_duration_s: number | null; // null: one sample
  taper_sample_count: number | null; // null: none
}

export interface Dispersion {
  min_frequency_hz: number;
  max_frequency_hz: number;
  min_velocity_m_per_s: number;
  max_velocity_m_per_s: number;
  velocity_count: number;
}
