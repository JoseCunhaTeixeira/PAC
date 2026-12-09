// The Modeling app's routes (masw.api.routers.modeling): the Computing page's, each a promise of
// its answer, a refusal PAC's Refused, and what a refusal says, where in the drawing; a drawing's
// line made by a PAC job (RunPanel posts it: runUrl). Visualization's, where a made line's files
// are read (lineUrls), a shot's waves watched by a PAC job (watchUrl).

import { API, fetchJson, type Machine, Refused } from "../api";
import type {
  Check,
  Drawing,
  DrawingsAndStarts,
  Preview,
  ShotDomain,
  Soils,
  Wavelet,
  WaveletPlot,
} from "./model";

const DRAWINGS = `${API}/modeling/drawings`;
const at = (drawing: string) => `${DRAWINGS}/${encodeURIComponent(drawing)}`;
const posted = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

/** Where a drawing's line is made: its job's route (RunPanel's runUrl, after API). */
export const runUrl = (drawing: string) => `/modeling/drawings/${encodeURIComponent(drawing)}/run`;

const LINES = "/modeling/lines";
const lineAt = (line: string) => `${API}${LINES}/${encodeURIComponent(line)}`;

/** A made line's routes: its model, its runs' meshes (a mesh's files by name: `<name>.png`, its
 * picture, and `<name>.msh`, Gmsh's), its shots watched, a shot's waves and each of their frames
 * (`shot` a record's file name, as the gather route takes it). */
export const lineUrls = {
  model: (line: string) => `${lineAt(line)}/model`,
  meshes: (line: string) => `${lineAt(line)}/meshes`,
  mesh: (line: string, file: string) => `${lineAt(line)}/meshes/${encodeURIComponent(file)}`,
  watched: (line: string) => `${lineAt(line)}/wavefields`,
  waves: (line: string, shot: string) => `${lineAt(line)}/wavefields/${encodeURIComponent(shot)}`,
  frame: (line: string, shot: string, frame: number) =>
    `${lineAt(line)}/wavefields/${encodeURIComponent(shot)}/frames/${frame}`,
};

/** Where a made line's shot is watched: its job's route (RunPanel's runUrl, after API). */
export const watchUrl = (line: string, shot: string) =>
  `${LINES}/${encodeURIComponent(line)}/wavefields/${encodeURIComponent(shot)}`;

export const api = {
  drawings: () => fetchJson<DrawingsAndStarts>(DRAWINGS),
  create: (name: string, start: string | null) => fetchJson<Drawing>(DRAWINGS, posted({ name, start })),
  open: (drawing: string) => fetchJson<Drawing>(at(drawing)),
  preview: (drawing: string, edited: Drawing) => fetchJson<Preview>(`${at(drawing)}/preview`, posted(edited)),
  checks: (drawing: string, edited: Drawing) => fetchJson<Check[]>(`${at(drawing)}/checks`, posted(edited)),
  domain: (drawing: string, edited: Drawing) => fetchJson<ShotDomain>(`${at(drawing)}/domain`, posted(edited)),
  save: (drawing: string, edited: Drawing) => fetchJson<void>(`${at(drawing)}/save`, posted(edited)),
  machine: () => fetchJson<Machine>(`${API}/machine`),
  soils: () => fetchJson<Soils>(`${API}/modeling/soils`),
  wavelet: (drawing: string, wavelet: Wavelet) =>
    fetchJson<WaveletPlot>(`${at(drawing)}/wavelet`, posted({ wavelet })),
  /** The wavelet's `file` kept in the drawing's folder: the wavelet that names it there. */
  waveletFile: (drawing: string, file: File) =>
    fetchJson<Extract<Wavelet, { kind: "file" }>>(
      `${at(drawing)}/wavelet_file?name=${encodeURIComponent(file.name)}`,
      { method: "PUT", headers: { "Content-Type": "application/octet-stream" }, body: file },
    ),
};

/** Where a refusal's reason holds: the request's path to it, past "body"; within a region, past
 * its kind and its material's (the material's own, a bound between its fields, at "material");
 * none for a refusal of no field. */
export type Place = (string | number)[];

/** One of the reasons the server refused a drawing for, at its place. */
export interface Refusal {
  place: Place;
  reason: string;
}

/** What a failure says: a refusal's reasons, each at its place (a region's by its index); any
 * other failure, its message at no place. */
export function refusalsOf(error: unknown): Refusal[] {
  if (!(error instanceof Refused)) return [{ place: [], reason: error instanceof Error ? error.message : String(error) }];
  if (typeof error.detail === "string") return [{ place: [], reason: error.detail }];
  return error.detail.map(({ loc, msg }) => {
    const path = loc.slice(1); // past "body"
    const within = path[4] !== "material" ? path.slice(4) : path.length > 6 ? path.slice(6) : ["material"];
    const place = path[0] === "shapes" && path[1] === "regions" && typeof path[2] === "number" ? [...path.slice(0, 3), ...within] : path;
    return { place, reason: msg.replace(/^Value error, /, "") };
  });
}

/** A reason in words, after where it is: a region at its name (`regionNames`, by index); the
 * drawing's own, and a reason at no place, bare. */
export function worded({ place, reason }: Refusal, regionNames: string[] = []): string {
  const where =
    place[0] === "shapes" && place[1] === "regions" && typeof place[2] === "number"
      ? [regionNames[place[2]] ?? `region ${place[2] + 1}`, ...place.slice(3)]
      : place;
  return where.length === 0 || (where.length === 1 && where[0] === "shapes") ? reason : `${where.join(", ")}: ${reason}`;
}

/** What a failure says, in words (see refusalsOf, worded). */
export function said(error: unknown, regionNames: string[] = []): string[] {
  return refusalsOf(error).map((refusal) => worded(refusal, regionNames));
}

/** The reasons at `place` or within it, their places from it on. */
export function within(refusals: Refusal[], place: Place): Refusal[] {
  return refusals
    .filter((refusal) => place.every((part, i) => refusal.place[i] === part))
    .map((refusal) => ({ ...refusal, place: refusal.place.slice(place.length) }));
}

/** The reasons at `place` or within it, in words: at it "its reason", within it "where in it:
 * its reason". */
export function refusedAt(refusals: Refusal[], place: Place): string[] {
  return within(refusals, place).map((refusal) => worded(refusal));
}
