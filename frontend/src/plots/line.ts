import { lineSpan } from "./lineDraw";
import type { Range, View, ZoomLink } from "./useZoom";
import type { SchemaProfile as Profile, SchemaRunCard as RunCard } from "../schema";
import { samePosition } from "../kit/numbers";

// What the plots along the line share: their extent (every receiver, shot and window of the
// line, a margin around), and the line plot and a record's traces one zoom along it, so that
// they stay aligned; a spectrum under them zooms on its own.

/** The line's extent along x: every receiver, shot and window, a margin around (lineDraw's, as
 * every page's). */
export function lineExtent(card: RunCard): Range {
  return lineSpan([
    ...card.receiver_positions_m,
    ...Object.values(card.source_positions_m),
    ...card.windows.flatMap((window) => [window.first_x_m, window.last_x_m]),
  ]);
}

/** A profile's extent along x: every receiver and every record's shot, a margin around: its
 * records' plots all along the same line. */
export function profileExtent(profile: Profile): Range {
  return lineSpan([
    ...profile.receivers.map((receiver) => receiver.x_m),
    ...profile.records.flatMap((record) => (record.source ? [record.source.x_m] : [])),
  ]);
}

/** A zoom link sharing only x (`x`, null for the whole line) with the other plots along the
 * line; y, a plot's own (`y`, null for all of it). */
export function alongLine(
  x: Range | null,
  setX: (x: Range | null) => void,
  y: Range | null,
  setY: (y: Range | null) => void,
  extent: View,
): ZoomLink {
  return {
    zoom: x || y ? { x: x ?? extent.x, y: y ?? extent.y } : null,
    setZoom: (view) => {
      setX(view && !same(view.x, extent.x) ? view.x : null);
      setY(view && !same(view.y, extent.y) ? view.y : null);
    },
  };
}

function same(a: Range, b: Range): boolean {
  return samePosition(a[0], b[0]) && samePosition(a[1], b[1]);
}
