import { useMemo } from "react";
import { API } from "../api";
import { xmidText } from "../kit/numbers";
import { useJson } from "../kit/useJson";
import type { RailCell, RailTone } from "./PositionRail";
import type {
  SchemaCell as Cell,
  SchemaModeCount as ModeCount,
  SchemaOverview as Overview,
  SchemaPositionPicks as PositionPicks,
  SchemaProfileRuns as ProfileRuns,
  SchemaRunCard as RunCard,
  SchemaStageKey as StageKey,
} from "../schema";

// What the picking and inversion pages read: the runs to choose from, a run's windows, modes and
// picks, and each window's state at an inversion, as Visualization shows it (inverted or not), for
// their position rails.

// None yet: the same list from one render to the next.
const NONE: never[] = [];

/** The runs to choose from (RunSelect's), read again at each `version` (a job holding the chosen
 * run ended: its state and windows as they are now). */
export function useRuns(version: unknown = 0) {
  return useJson<ProfileRuns[]>(`${API}/runs`, version);
}

/** A run's windows (their middles), its modes with how many windows picked each, and each
 * window's modes picked, read again at each `version` (a pick saved, a job holding the run ended:
 * a run computed grows); each the run's own (another run's late answer is none), none while it
 * loads (`loading`: its first reads not all in). */
export function useRun(folder: string, version: unknown = 0) {
  const run = folder ? encodeURIComponent(folder) : null;
  const windows = useJson<number[]>(run && `${API}/dispersion/${run}/windows`, version);
  const modes = useJson<ModeCount[]>(run && `${API}/dispersion/${run}/modes`, version);
  const picked = useJson<PositionPicks[]>(run && `${API}/dispersion/${run}/picked`, version);
  return {
    windows,
    modes,
    picked,
    xmidsM: windows.data ?? NONE,
    modeCounts: modes.data ?? NONE,
    positionPicks: picked.data ?? NONE,
    loading: windows.loading || modes.loading || picked.loading,
    error: windows.error ?? modes.error ?? picked.error,
  };
}

/** A position's key: its middle, to the millimetre. */
export const xmidKey = (xmidM: number) => xmidM.toFixed(3);

/** The stage's cells by position; `loading` until they come (empty for a run without them). */
export function useStageStates(folder: string, stage: StageKey, version: unknown = 0) {
  const overview = useJson<Overview>(
    folder ? `${API}/visualization/${encodeURIComponent(folder)}/${stage}/overview` : null,
    version,
  );
  const states = useMemo(
    () =>
      new Map(
        (overview.data?.cells ?? []).flatMap((cell) => (cell.x_m === null ? [] : [[xmidKey(cell.x_m), cell] as const])),
      ),
    [overview.data],
  );
  return { states, loading: overview.loading };
}

// An inversion's states on its rail, in the legend's order.
export const INVERTED_TONES: [RailTone, string][] = [
  ["inverted", "inverted"],
  ["refused", "refused"],
  ["none", "not inverted"],
  ["left", "left out"],
  ["off", "not picked"],
];

/** A rail's legend: those of `tones` (each with its words) present on it (`present`). */
export function railItems(tones: [RailTone, string][], present: Set<RailTone>): [RailTone, string][] {
  return tones.filter(([tone]) => present.has(tone));
}

/** The line's receivers (its run card's), so that a rail's cells are their spacing wide whatever
 * the windows' step, and the windows the user left out at the assistant's picks; none without a
 * card, `loading` until it comes. */
export function useReceivers(folder: string) {
  const card = useJson<RunCard>(folder ? `${API}/runs/${encodeURIComponent(folder)}` : null);
  return {
    receiverPositionsM: card.data?.receiver_positions_m ?? NONE,
    leftOutM: card.data?.left_out_m ?? NONE,
    loading: card.loading,
  };
}

/** A window's cell on an inversion page's rail (`state`: its inversion's, as Visualization shows
 * it): off where it cannot be inverted, saying why (`why`); else inverted, whatever its measures,
 * or refused by a check, in Visualization's words; or not inverted yet, in the page's lines
 * (`notInverted`; its inversion failed: in Visualization's), left out where the user left it out
 * at the assistant's picks (`leftOut`), holding the modes of its curves to invert (`modes`: their
 * count written where more than one, as the picking page's cell its picked ones). */
export function invertedCell(
  xmidM: number,
  state: Cell | undefined,
  why: string | null,
  notInverted: string[],
  modes: number[] = [],
  leftOut = false,
): RailCell {
  const position = xmidText(xmidM);
  if (why !== null) return { xmidM, tone: "off", title: [position, why].join("\n") };
  if (state && state.status !== "none" && state.status !== "failed")
    return { xmidM, tone: state.status === "refused" ? "refused" : "inverted", title: state.hover.join("\n"), modes };
  const said = state?.status === "failed" ? state.hover : [position, ...notInverted];
  const left = leftOut ? ["Left out at the assistant's picks"] : [];
  return { xmidM, tone: leftOut ? "left" : "none", title: [...said, ...left].join("\n"), modes };
}
