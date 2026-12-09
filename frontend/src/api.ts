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

/** What the machine PAC runs on offers its jobs (GET /machine, PAC's Machine): its cores
 * (`core_count`), the most workers a job takes; SPECFEM2D's programs (null: not found), which a line's making needs,
 * and sigpipe's word on them, or on how to install them. */
export interface Machine {
  core_count: number;
  specfem2d: Programs | null;
  specfem2d_check: string;
}

/** A profile's records: a field profile's (in data/records) or a synthetic one's (a line made in
 * the Modeling app, kept in its drawing's folder). Its kind is another thing: active or passive. */
export type ProfileRecords = "field" | "synthetic";

/** A profile as the processing pages list it (GET /profiles), the field profiles first. */
export interface ListedProfile {
  name: string;
  record_kind: ProfileRecords;
}

/** A profile in a picker, the same on every page: a field profile by its name, a synthetic one
 * marked so; one whose records are gone (null) by its name. */
export function profileLabel(name: string, records: ProfileRecords | null): string {
  return records === "synthetic" ? `${name} · synthetic` : name;
}

/** A point of the line, m (sigpipe's Coordinate): y across it, z up. */
export interface Coordinate {
  x_m: number;
  y_m: number;
  z_m: number;
}

/** A record of a profile (sigpipe's Record): its file's name, its traces, its sampling, its
 * duration from its first sample to its last, its shot (null: a passive record) and the shot's
 * time after its first sample, from its file (null: the file does not say). */
export interface ProfileRecord {
  name: string;
  trace_count: number;
  sampling_frequency_hz: number;
  duration_s: number;
  source: Coordinate | null;
  trigger_time_s: number | null;
}

/** A profile as sigpipe reads it (GET /profiles/{name}, sigpipe's Profile): its kind, its
 * records and its receivers, sorted along the line, `receivers[i]` trace `trace_indices[i]` of
 * every record. */
export interface Profile {
  name: string;
  kind: "active" | "passive";
  records: ProfileRecord[];
  receivers: Coordinate[];
  trace_indices: number[];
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
