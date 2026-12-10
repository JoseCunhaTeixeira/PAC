import { API } from "../../api";
import { useJson } from "../../kit/useJson";

/** A figure a run or a window saved, and where the backend serves it. */
export interface SavedFigure {
  name: string;
  url: string;
}

/** Where in a run its figures are: its root, one of its windows or one of its records. */
export interface FigurePlace {
  xmidM?: number;
  record?: string;
}

function query(place: FigurePlace): string {
  if (place.xmidM !== undefined) return `?xmid_m=${place.xmidM}`;
  if (place.record !== undefined) return `?record=${encodeURIComponent(place.record)}`;
  return "";
}

/** The figures a run saved at `place` (none asked for with null), by name: PAC's jobs and the
 * assistant draw them, Visualization only shows them. */
export function useRunFigures(folder: string, place: FigurePlace | null = {}): string[] {
  const url = place ? `${API}/visualization/${encodeURIComponent(folder)}/figures${query(place)}` : null;
  return useJson<string[]>(url).shown ?? [];
}

/** Those of the run's `names` starting with `prefix` (one card's, or any of several; "" for
 * all), with their URLs. */
export function runFigures(
  folder: string,
  names: string[],
  prefix: string | string[] = "",
  place: FigurePlace = {},
): SavedFigure[] {
  const prefixes = typeof prefix === "string" ? [prefix] : prefix;
  return names
    .filter((name) => prefixes.some((one) => name.startsWith(one)))
    .map((name) => ({ name, url: `${API}/visualization/${encodeURIComponent(folder)}/figures/${name}${query(place)}` }));
}
