export const API = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

/** A field a body was refused at: where (pydantic's location, from "body") and why. */
export interface FieldError {
  loc: (string | number)[];
  msg: string;
}

/** A failed answer: its HTTP `status` and what the server detailed (a reason, or the fields a
 * body was refused at), its message the reason or the fields' reasons. */
export class Refused extends Error {
  readonly status: number;
  readonly detail: string | FieldError[];

  constructor(status: number, detail: string | FieldError[]) {
    super(typeof detail === "string" ? detail : detail.map((error) => error.msg).join("; "));
    this.status = status;
    this.detail = detail;
  }
}

/** `url`'s JSON (`init`: the request, a pick's POST or DELETE), nothing for a 204; a failed
 * answer Refused, saying what the server detailed, else its status. */
export async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Refused(res.status, body?.detail ?? `HTTP ${res.status}`);
  }
  if (res.status === 204) return undefined as T;
  return res.json() as Promise<T>;
}

/** SPECFEM2D's programs as sigpipe finds them (sigpipe's Programs): where (the folder
 * SIGPIPE_SPECFEM2D names, the install command's, the PATH's or the image), their release and
 * commit (null where unknown), whether they are built for NVIDIA's GPUs, and the build's name. */
export interface Programs {
  source: "variable" | "installed" | "path" | "image";
  folder: string | null;
  version: string | null;
  commit: string | null;
  cuda: boolean;
  build_name: string;
}

/** What the machine PAC runs on offers its jobs (GET /machine, PAC's Machine): its cores, the
 * most workers a job takes; SPECFEM2D's programs (null: not found), which a line's making needs,
 * and sigpipe's word on them, or on how to install them. */
export interface Machine {
  cores: number;
  specfem2d: Programs | null;
  specfem2d_check: string;
}

// [x, z] in meters; y is always 0 and is hardcoded on the backend, not tracked here.
export type Position = [number, number];

/** A profile's records: a field profile's (in data/records) or a synthetic one's (a line made in
 * the Modeling app, kept in its drawing's folder). Its kind is another thing: active or passive. */
export type ProfileRecords = "field" | "synthetic";

/** A profile as the processing pages list it (GET /profiles), the field profiles first. */
export interface ListedProfile {
  name: string;
  records: ProfileRecords;
}

/** A profile in a picker, the same on every page: a field profile by its name, a synthetic one
 * marked so; one whose records are gone (null) by its name. */
export function profileLabel(name: string, records: ProfileRecords | null): string {
  return records === "synthetic" ? `${name} · synthetic` : name;
}

export interface Acquisition {
  name: string; // its profile's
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
