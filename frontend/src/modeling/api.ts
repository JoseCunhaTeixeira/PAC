// The Modeling app's routes (masw.api.routers.modeling): the Computing page's, each a promise of
// its answer, a refusal PAC's Refused, and what a refusal says, where in the drawing; a drawing's
// line made by a PAC job (RunPanel posts it: runUrl). Visualization's, where a made line's files
// are read (lineUrls), a shot's waves watched by a PAC job (watchUrl).

import { API, fetchJson, Refused } from "../api";
import type {
  Check,
  Drawing,
  DrawingsAndStarts,
  Machine,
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
  machine: () => fetchJson<Machine>(`${API}/modeling/machine`),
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

/** What a refusal says, each field's error after where it is in the drawing: a region's at its
 * name, past its kind and its material's (the material's own, a bound between its fields, at
 * "material"); the drawing's own as it is. */
export function said(error: unknown, regionNames: string[] = []): string[] {
  if (!(error instanceof Refused)) return [error instanceof Error ? error.message : String(error)];
  if (typeof error.detail === "string") return [error.detail];
  return error.detail.map(({ loc, msg }) => {
    const path = loc.slice(1); // past "body"
    // Within a region: past its kind, and its material's (the material's own at "material").
    const within = path[4] !== "material" ? path.slice(4) : path.length > 6 ? path.slice(6) : ["material"];
    const where =
      path[0] === "shapes" && path[1] === "regions" && typeof path[2] === "number"
        ? [regionNames[path[2]] ?? `region ${path[2] + 1}`, ...within]
        : path;
    const reason = msg.replace(/^Value error, /, "");
    return where.length === 1 && where[0] === "shapes" ? reason : `${where.join(", ")}: ${reason}`;
  });
}

/** The refusals said (as `said` words them) at `place` or within it, the place dropped: at a
 * field "its reason", within it "where in it: its reason". */
export function refusedAt(errors: string[], place: (string | number)[]): string[] {
  const at = place.join(", ");
  return errors
    .filter((error) => error.startsWith(`${at}, `) || error.startsWith(`${at}: `))
    .map((error) => error.slice(at.length + 2));
}
