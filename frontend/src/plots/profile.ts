import { profileSpan } from "./profileDraw";
import type { Range, View, ZoomLink } from "./useZoom";
import type { SchemaProfile as Profile, SchemaRunCard as RunCard } from "../schema";
import { num, samePosition } from "../kit/numbers";

// What the plots along the profile share: the profile itself (its receivers, shots and windows), its
// extent (all of them, a margin around), and the profile plot and a record's traces one zoom along
// it, so that they stay aligned; a spectrum under them zooms on its own.

/** A profile as its plots draw it: each receiver, each shot by its record's name, each window, and
 * the distances a window's shots stand within (null: none). A run's card holds one. */
export type ProfileGeometry = Pick<RunCard, "receiver_positions_m" | "source_positions_m" | "windows" | "reach_m">;

/** A profile's geometry, no run of it yet: its receivers and each record's shot, no window. */
export function profileGeometry(profile: Profile): ProfileGeometry {
  return {
    receiver_positions_m: profile.receivers.map((receiver) => receiver.x_m),
    source_positions_m: Object.fromEntries(
      profile.records.flatMap((record) => (record.source ? [[record.name, record.source.x_m]] : [])),
    ),
    windows: [],
    reach_m: null,
  };
}

/** A record's title as a run's record card has it: its name, and where its shot stands
 * (`sourcePositionM`, m along the profile; none where its record has no shot). */
export function recordTitle(file: string, sourcePositionM: number | null | undefined): string {
  return sourcePositionM == null ? file : `${file} · shot at ${num(sourcePositionM, 4)} m`;
}

/** The profile's extent along x: every receiver, shot and window, a margin around (profileDraw's, as
 * every page's). */
export function profileExtent(profile: ProfileGeometry): Range {
  return profileSpan([
    ...profile.receiver_positions_m,
    ...Object.values(profile.source_positions_m),
    ...profile.windows.flatMap((window) => [window.first_x_m, window.last_x_m]),
  ]);
}

/** A zoom link sharing only x (`x`, null for the whole profile) with the other plots along the
 * profile; y, a plot's own (`y`, null for all of it). */
export function alongProfile(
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
