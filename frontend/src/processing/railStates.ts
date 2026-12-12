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
  SchemaRunCard as RunCard,
  SchemaStageKey as StageKey,
} from "../schema";

// What the picking and inversion pages read of a run (its windows, modes and picks), and each
// window's state at a stage, as Visualization shows it (within or beyond its limits; none: no
// curve, or not inverted), for their position rails.

// None yet: the same list from one render to the next.
const NONE: never[] = [];

/** A run's windows (their middles), its modes with how many windows picked each, and each
 * window's modes picked: its windows read once, its modes and picks again at each `version` (a
 * pick saved); each the run's own (another run's late answer is none), none while it loads. */
export function useRun(folder: string, version: unknown = 0) {
  const run = folder ? encodeURIComponent(folder) : null;
  const windows = useJson<number[]>(run && `${API}/dispersion/${run}/windows`);
  const modes = useJson<ModeCount[]>(run && `${API}/dispersion/${run}/modes`, version);
  const picked = useJson<PositionPicks[]>(run && `${API}/dispersion/${run}/picked`, version);
  return {
    windows,
    modes,
    picked,
    xmidsM: windows.data ?? NONE,
    modeCounts: modes.data ?? NONE,
    positionPicks: picked.data ?? NONE,
    error: windows.error ?? modes.error ?? picked.error,
  };
}

/** A position's key: its middle, to the millimetre. */
export const xmidKey = (xmidM: number) => xmidM.toFixed(3);

/** The stage's cells by position, and its legends' words (the line's, its parts'); `loading`
 * until they come (empty for a run without them). */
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
  return {
    states,
    loading: overview.loading,
    legend: overview.data?.legend ?? {},
    parts: overview.data?.parts ?? [],
  };
}

// An inversion's states on its rail, in Visualization's words when its legend lacks them.
export const INVERTED_TONES: [RailTone, string][] = [
  ["pass", "within limits"],
  ["note", "beyond limits"],
];
export const OTHER_TONES: [RailTone, string][] = [
  ["none", "not inverted"],
  ["off", "not picked"],
];

/** A rail's legend: the states present on it (`tones`), each in the words of Visualization's
 * legend (`said`, the overview's) where it has them, else in `fixed`'s. */
export function railItems(
  fixed: [RailTone, string][],
  tones: Set<RailTone>,
  said: Partial<Record<string, string>> = {},
): [RailTone, string][] {
  return fixed.filter(([tone]) => tones.has(tone)).map(([tone, word]) => [tone, said[tone] ?? word]);
}

const NO_RECEIVERS: number[] = [];

/** The line's receivers (its run card's), so that a rail's cells are their spacing wide whatever
 * the windows' step; none without a card, `loading` until it comes. */
export function useReceivers(folder: string) {
  const card = useJson<RunCard>(folder ? `${API}/runs/${encodeURIComponent(folder)}` : null);
  return { receiverPositionsM: card.data?.receiver_positions_m ?? NO_RECEIVERS, loading: card.loading };
}

/** A cell's state against its limits, or null when it has none (not picked, not inverted). */
export function judged(cell: Cell | undefined): "pass" | "note" | null {
  return cell && (cell.status === "pass" || cell.status === "note") ? cell.status : null;
}

/** A window's cell on an inversion page's rail (`state`: its inversion's, as Visualization shows
 * it): off where it cannot be inverted, saying why (`why`); else its inversion against its limits,
 * in Visualization's words, or not inverted yet, in the page's lines (`notInverted`), holding the
 * modes of its curves to invert (`modes`: their count written where more than one, as the picking
 * page's cell its picked ones). */
export function invertedCell(
  xmidM: number,
  state: Cell | undefined,
  why: string | null,
  notInverted: string[],
  modes: number[] = [],
): RailCell {
  const position = xmidText(xmidM);
  const measured = judged(state);
  if (why !== null) return { xmidM, tone: "off", title: [position, why].join("\n") };
  if (state && measured) return { xmidM, tone: measured, title: state.hover.join("\n"), modes };
  return { xmidM, tone: "none", title: [position, ...notInverted].join("\n"), modes };
}
