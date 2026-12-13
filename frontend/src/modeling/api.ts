// The Modeling app's routes (pac.api.routers.modeling): the Computing page's, each a promise of
// its answer, a refusal PAC's Refused, and what a refusal says, where in the drawing; a drawing's
// line made by a PAC job (RunPanel starts it, a modeling job). Visualization's, where a made
// line's files are read (lineUrls); a shot's run made again for its waves by a PAC job (a wavefield
// job), for a line made before PAC kept them.

import { API, fetchJson, Refused, sent } from "../api";
import type {
  SchemaAnyWavelet as Wavelet,
  SchemaCheck as Check,
  SchemaDrawing as Drawing,
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaDrawingsAndStarts as DrawingsAndStarts,
  SchemaMachine as Machine,
  SchemaMeshLines as MeshLines,
  SchemaPreview as Preview,
  SchemaShotDomain as ShotDomain,
  SchemaSoilChoice as SoilChoice,
  SchemaWaveletPlot as WaveletPlot,
} from "../schema";

/** The drawings, and the files a drawing begins from (DrawingsAndStarts). */
export const DRAWINGS = `${API}/modeling/drawings`;
const at = (drawing: string) => `${DRAWINGS}/${encodeURIComponent(drawing)}`;

const lineAt = (line: string) => `${API}/modeling/lines/${encodeURIComponent(line)}`;

/** A made line's routes: its model, its runs' meshes (each drawn from its run's mesh), the shots
 * whose waves it keeps, a shot's waves and each of their frames (`shot` a record's file name, as
 * the gather route takes it). */
export const lineUrls = {
  model: (line: string) => `${lineAt(line)}/model`,
  meshes: (line: string) => `${lineAt(line)}/meshes`,
  meshDrawn: (line: string, run: string) => `${lineAt(line)}/meshes/${encodeURIComponent(run)}/drawn`,
  withWaves: (line: string) => `${lineAt(line)}/wavefields`,
  waves: (line: string, shot: string) => `${lineAt(line)}/wavefields/${encodeURIComponent(shot)}`,
  frame: (line: string, shot: string, frame: number) =>
    `${lineAt(line)}/wavefields/${encodeURIComponent(shot)}/frames/${frame}`,
};

export const api = {
  drawings: () => fetchJson<DrawingsAndStarts>(DRAWINGS),
  create: (name: string, start: string | null) => fetchJson<DrawingAndLine>(DRAWINGS, sent({ name, start })),
  open: (drawing: string) => fetchJson<DrawingAndLine>(at(drawing)),
  /** The drawing erased with what it made (its line's records, its shots' waves); its runs kept. */
  erase: (drawing: string) => fetchJson<void>(at(drawing), { method: "DELETE" }),
  /** The made line erased (its records, its shots' waves), its drawing kept; a line without one
   * with its whole folder. Its runs kept. */
  eraseLine: (line: string) => fetchJson<void>(lineAt(line), { method: "DELETE" }),
  preview: (drawing: string, edited: DrawingAndLine) => fetchJson<Preview>(`${at(drawing)}/preview`, sent(edited)),
  checks: (drawing: string, edited: DrawingAndLine) => fetchJson<Check[]>(`${at(drawing)}/checks`, sent(edited)),
  domain: (drawing: string, edited: DrawingAndLine) => fetchJson<ShotDomain>(`${at(drawing)}/domain`, sent(edited)),
  /** Whether the ground is the same all along the line, the one an axisymmetric run spins about
   * its shots (sigpipe's unchanged). */
  sameAllAlong: (drawing: string, ground: Drawing) =>
    fetchJson<boolean>(`${at(drawing)}/same_all_along`, sent(ground)),
  /** The chosen shot's mesh as SPECFEM2D runs it: its corners, and its edges as lines, each once,
   * its absorbing layers' apart. */
  mesh: (drawing: string, edited: DrawingAndLine) => fetchJson<MeshLines>(`${at(drawing)}/mesh`, sent(edited)),
  save: (drawing: string, edited: DrawingAndLine) => fetchJson<void>(`${at(drawing)}/save`, sent(edited)),
  machine: () => fetchJson<Machine>(`${API}/machine`),
  soils: () => fetchJson<SoilChoice[]>(`${API}/modeling/soils`),
  /** Each kind of wavelet as it begins when chosen: PAC's, its band given (none for a file's). */
  wavelets: () => fetchJson<Wavelet[]>(`${API}/modeling/wavelets`),
  wavelet: (drawing: string, wavelet: Wavelet) =>
    fetchJson<WaveletPlot>(`${at(drawing)}/wavelet`, sent({ wavelet })),
  /** The wavelet's `file` kept in the drawing's folder: the wavelet that names it there. */
  waveletFile: (drawing: string, file: File) =>
    fetchJson<Extract<Wavelet, { kind: "file" }>>(
      `${at(drawing)}/wavelet_file?name=${encodeURIComponent(file.name)}`,
      { method: "PUT", headers: { "Content-Type": "application/octet-stream" }, body: file },
    ),
};

/** Where a refusal's reason holds: the request's path to it, past "body"; within a layer, past
 * its material's kind, within a shape past its kind too (a material's own reason, a bound between
 * its fields, at "material"); none for a refusal of no field. */
export type Place = (string | number)[];

/** One of the reasons the server refused a drawing for, at its place. */
export interface Refusal {
  place: Place;
  reason: string;
}

/** The names a refusal's place reads: a drawing's layers' and shapes', each by its index. */
export interface Named {
  layers: readonly { name: string }[];
  shapes: readonly { name: string }[];
}

/** `path` within a layer or a shape from `at` on (its fields, past its kind): a material's
 * reasons past its kind, at the field or, its own, at "material". */
function withinPart(path: Place, at: number): Place {
  if (path[at] !== "material") return path.slice(at);
  return path.length > at + 2 ? path.slice(at + 2) : ["material"];
}

/** What a failure says: a refusal's reasons, each at its place (a layer's, a shape's, an
 * interface's by its index); any other failure, its message at no place. */
export function refusalsOf(error: unknown): Refusal[] {
  if (!(error instanceof Refused)) return [{ place: [], reason: error instanceof Error ? error.message : String(error) }];
  if (typeof error.detail === "string") return [{ place: [], reason: error.detail }];
  return error.detail.map(({ loc, msg }) => {
    const path = loc.slice(1); // past "body"
    const [whole, part, index] = path;
    const held = whole === "drawing" && typeof index === "number";
    const place =
      held && part === "layers"
        ? [...path.slice(0, 3), ...withinPart(path, 3)]
        : held && part === "shapes"
          ? [...path.slice(0, 3), ...withinPart(path, 4)]
          : path;
    return { place, reason: msg.replace(/^Value error, /, "") };
  });
}

/** A reason in words, after where it is: a layer or a shape at its name (`named`'s, by index), an
 * interface by its number; the drawing's own, and a reason at no place, bare. */
export function worded({ place, reason }: Refusal, named: Named = { layers: [], shapes: [] }): string {
  const [whole, part, index] = place;
  const nameOf = (parts: readonly { name: string }[], what: string, i: number) => parts[i]?.name ?? `${what} ${i + 1}`;
  const where =
    whole === "drawing" && typeof index === "number"
      ? part === "layers"
        ? [nameOf(named.layers, "layer", index), ...place.slice(3)]
        : part === "shapes"
          ? [nameOf(named.shapes, "shape", index), ...place.slice(3)]
          : part === "interfaces"
            ? [`interface ${index + 1}`, ...place.slice(3)]
            : place
      : place;
  return where.length === 0 || (where.length === 1 && where[0] === "drawing") ? reason : `${where.join(", ")}: ${reason}`;
}

// A part's values by the names its row gives them, for its refusals' words.
const SHORT_NAMES: Record<string, string> = {
  shear_velocity_m_per_s: "Vs",
  compressional_velocity_m_per_s: "Vp",
  density_kg_per_m3: "ρ",
  coordination_number: "N",
  non_slipping_fraction: "Non-slipping fraction",
};

/** A part's refusal (its place within the part) in its row's words: its reason after the name of
 * the value refused, bare where its material is (its own bounds between values), else after where
 * in the part it is. */
export function rowWorded(refusal: Refusal): string {
  const { place, reason } = refusal;
  const name = SHORT_NAMES[String(place[place.length - 1])];
  if (name) return `${name}: ${reason}`;
  return place.length === 1 && place[0] === "material" ? reason : worded(refusal);
}

/** What a failure says, in words (see refusalsOf, worded). */
export function said(error: unknown, named?: Named): string[] {
  return refusalsOf(error).map((refusal) => worded(refusal, named));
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
