import type {
  SchemaDispersionPhaseShift as DispersionPhaseShift,
  SchemaDrawingAndProfile as DrawingAndProfile,
  SchemaMute as Mute,
  SchemaRecordKind as RecordKind,
  SchemaSectionStart as SectionStart,
  SchemaValidationError as ValidationError,
} from "./schema";

// PAC's backend, as every page asks it: where it answers, a request's JSON, and an answer refused.

/** The backend's address. */
export const API = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

/** The Modeling app's drawings (DrawingsAndStarts), where a new one is posted (createDrawing). */
export const DRAWINGS = `${API}/modeling/drawings`;

/** A field a body was refused at: where (pydantic's location, from "body") and why. */
export type FieldError = Pick<ValidationError, "loc" | "msg">;

/** A failed answer: its HTTP `status`, what the server detailed (a reason, or the fields a body
 * was refused at) and whether only a run's Measure saves what was asked; its message the reason,
 * or each field's reason at its place past the body. */
export class Refused extends Error {
  readonly status: number;
  readonly detail: string | FieldError[];
  readonly needsMeasuring: boolean;

  constructor(status: number, detail: string | FieldError[], needsMeasuring = false) {
    super(
      typeof detail === "string"
        ? detail
        : detail.map(({ loc, msg }) => (loc.length > 1 ? `${loc.slice(1).join(".")}: ${msg}` : msg)).join("; "),
    );
    this.status = status;
    this.detail = detail;
    this.needsMeasuring = needsMeasuring;
  }
}

/** `url`'s JSON (`init`: the request, a POST's or a DELETE's), nothing for an answer with no
 * body (a 204; a message accepted, 202); a failed answer Refused, saying what the server
 * detailed, else its status. */
export async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Refused(res.status, body?.detail ?? `HTTP ${res.status}`, body?.needs_measuring === true);
  }
  const text = await res.text();
  return (text === "" ? undefined : JSON.parse(text)) as T;
}

/** What a failure says: a refusal's reason, any other error's message. */
export const messageOf = (error: unknown): string => (error instanceof Error ? error.message : String(error));

/** Where a refusal's reason holds: the request's path to it, past "body"; none for a refusal of no
 * field. */
export type Place = (string | number)[];

/** One of the reasons the server refused a request for, at its place. */
export interface Refusal {
  place: Place;
  reason: string;
}

/** What a failure says: a refusal's reasons, each at its place (pydantic's "Value error, " left
 * out); any other failure, its message at no place. */
export function refusalsOf(error: unknown): Refusal[] {
  if (!(error instanceof Refused)) return [{ place: [], reason: messageOf(error) }];
  if (typeof error.detail === "string") return [{ place: [], reason: error.detail }];
  return error.detail.map(({ loc, msg }) => ({ place: loc.slice(1), reason: msg.replace(/^Value error, /, "") }));
}

/** `body` as a request's JSON, POSTed (or sent by `method`). */
export const sent = (body: unknown, method = "POST"): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

/** A new drawing, from a file of the modeling folder (`start`) or a run's inverted section: begun
 * on the Drawing page, and from Processing's Visualization over a run's section. */
export const createDrawing = (name: string, start: string | null, section: SectionStart | null = null) =>
  fetchJson<DrawingAndProfile>(DRAWINGS, sent({ name, start, section }));

/** A profile in a picker, the same on every page: a field profile by its name, a synthetic one
 * marked so; one whose records are gone (null: a profile erased, a folder moved away; their kind
 * not kept by its runs) said so. */
export function profileLabel(name: string, records: RecordKind | null): string {
  if (records === null) return `${name} · records gone`;
  return records === "synthetic" ? `${name} · synthetic` : name;
}

/** The muting's settings, as a form keeps them (sigpipe's Mute, but its kind). */
export type Muting = Omit<Mute, "step">;

/** The dispersion's settings, as a form keeps them (sigpipe's DispersionPhaseShift, but its kind
 * and its waves, Rayleigh's). */
export type Dispersion = Omit<DispersionPhaseShift, "step" | "wave_type">;
