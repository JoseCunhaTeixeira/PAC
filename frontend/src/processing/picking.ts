import { modeName, WAVE_TYPE } from "../plots/modes";
import type { RailCell } from "./PositionRail";
import { xmidText } from "../kit/numbers";
import type {
  SchemaDispersionImage as DispersionImage,
  SchemaPositionPicks as PositionPicks,
  SchemaWindowPicks as WindowPicks,
} from "../schema";

// The picking page's window: its image and its picks loaded together, with the window they are
// of, so that the card says and acts on that window alone, whichever is asked meanwhile; and each
// window's cell on its rail.

/** A window of a run: its run's folder and its middle (m). */
export interface WindowAt {
  folder: string;
  xmidM: number;
}

/** A window's image and its picks, with the window they are of. */
export interface LoadedWindow extends WindowAt {
  image: DispersionImage;
  picks: WindowPicks;
}

/** A lasso drawn on a window's image: its points (Hz, m/s), with the window. */
export interface Lasso extends WindowAt {
  vertices: [number, number][]; // (frequency in Hz, velocity in m/s): sigpipe's lasso_vertices
}

// How near two windows' middles (m) are to be one window's, as PAC's backend matches them
// (sigpipe's XMID_MARGIN_M, sigpipe.applications.profile.folder): half a centimetre, what a folder's
// name rounds a middle to (xmid_8.12 holds 8.125 m), and a float's noise over it; under any
// receiver spacing.
export const XMID_MARGIN_M = 0.005 + 1e-9;

/** Whether `oneM` and `otherM` are one window's middle (m), within XMID_MARGIN_M. */
export const sameXmid = (oneM: number, otherM: number): boolean => Math.abs(oneM - otherM) <= XMID_MARGIN_M;

/** Where window `xmidM` is among `xmidsM` (m): its index, -1 where none is it. */
export const xmidIndex = (xmidsM: readonly number[], xmidM: number): number =>
  xmidsM.findIndex((oneM) => sameXmid(oneM, xmidM));

/** Whether `one` and `other` are one window. */
export function sameWindow(one: WindowAt | null, other: WindowAt | null): boolean {
  return one !== null && other !== null && one.folder === other.folder && sameXmid(one.xmidM, other.xmidM);
}

/** `loaded` with the picks a pick's, an auto-pick's or a deletion's answer gave for window `at`;
 * as it was when the answer is another window's (asked before the window shown changed). */
export function answered(loaded: LoadedWindow | null, at: WindowAt, picks: WindowPicks): LoadedWindow | null {
  return loaded !== null && sameWindow(loaded, at) ? { ...loaded, picks } : loaded;
}

/** The mode the lasso picks, as typed: its number's digits alone. */
export function digits(raw: string): string {
  return raw.replace(/\D/g, "").slice(0, 2);
}

/** The lowest mode the window has no curve of: the lasso's next, after a deletion too. */
export function nextMode(curves: { mode: number }[]): string {
  const taken = new Set(curves.map((curve) => curve.mode));
  let mode = 0;
  while (taken.has(mode)) mode += 1;
  return String(mode);
}

/** A window's cell on the rail, as its picks are now (`position`): its curve picked by hand or
 * automatically, else none; its hover the same in words, with the modes picked. */
export function pickingCell(position: PositionPicks): RailCell {
  const picked = position.modes.length > 0;
  const hand = picked && position.picked_by === "hand";
  return {
    xmidM: position.xmid_m,
    tone: !picked ? "none" : hand ? "hand" : "auto",
    title: [
      xmidText(position.xmid_m),
      !picked ? "Curve: not picked" : hand ? "Curve: picked by hand" : "Curve: picked automatically",
      ...(picked ? [`Picked: ${position.modes.map((mode) => modeName(WAVE_TYPE, mode)).join(", ")}`] : []),
    ].join("\n"),
    modes: position.modes,
  };
}
