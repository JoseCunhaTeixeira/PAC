import type { ReactNode } from "react";
import { Card, Loading } from "../kit/kit";
import { sameXmid, xmidIndex } from "./picking";
import { PositionRail, RailLegend, type RailCell } from "./PositionRail";
import { INVERTED_TONES, OTHER_TONES, railItems, useReceivers, useStageStates, xmidKey } from "./railStates";
import type { SchemaCell as Cell } from "../schema";

// The inversion pages' first card: the windows to invert along the line, a rail of their states
// (inverted, within or beyond the limits; not inverted; not to be inverted), chosen by painting
// across it, or all or none at once; above it, what else chooses the curves (the modes).

export function WindowsToInvert({
  folder,
  stage,
  version,
  hint,
  xmidsM,
  eligibleXmidsM,
  chosenXmidsM,
  onChoose,
  cellOf,
  children,
}: {
  folder: string;
  /** The inversion: its windows' states, as Visualization shows them. */
  stage: "inversion" | "petro";
  /** Bumped once a run has ended: the states read again. */
  version: number;
  /** What the curves inverted are. */
  hint: string;
  /** The run's windows, those that can be inverted, and those chosen among them. */
  xmidsM: readonly number[];
  eligibleXmidsM: number[];
  chosenXmidsM: readonly number[];
  /** How the windows chosen change, from those chosen before. */
  onChoose: (update: (chosenXmidsM: number[]) => number[]) => void;
  /** A window's cell, from its inversion's state (see invertedCell). */
  cellOf: (xmidM: number, state: Cell | undefined) => RailCell;
  children?: ReactNode;
}) {
  const { states, loading: statesLoading, legend } = useStageStates(folder, stage, version);
  // The line's receivers: a window's cell is their spacing wide, whatever the step.
  const { receiverPositionsM, loading: receiversLoading } = useReceivers(folder);
  const cells = xmidsM.map((xmidM) => cellOf(xmidM, states.get(xmidKey(xmidM))));
  const tones = new Set(cells.map((cell) => cell.tone));
  return (
    <Card
      step={1}
      title="Curves to invert"
      hint={hint}
      aside={
        <RailLegend
          groups={[
            { title: "Inverted", items: railItems(INVERTED_TONES, tones, legend) },
            { items: railItems(OTHER_TONES, tones, legend) },
          ].filter((group) => group.items.length > 0)}
          modes={cells.some((cell) => (cell.modes?.length ?? 0) > 1)}
        />
      }
    >
      {children}
      <div className="rail-head">
        <span className="muted">
          <b>{chosenXmidsM.length}</b> of {eligibleXmidsM.length} windows
        </span>
        <span className="rail-actions">
          <button type="button" className="ghost" onClick={() => onChoose(() => eligibleXmidsM)}>
            All
          </button>
          <button type="button" className="ghost" onClick={() => onChoose(() => [])}>
            None
          </button>
        </span>
      </div>
      {/* Once the states and the receivers are in, so that no cell changes colour or size as
          they come. */}
      {statesLoading || receiversLoading ? (
        <Loading what="Reading the windows' states…" height={57} />
      ) : (
        <PositionRail
          cells={cells}
          receiverPositionsM={receiverPositionsM}
          isActive={(xmidM) => xmidIndex(chosenXmidsM, xmidM) >= 0}
          onPaint={(xmidM, on) =>
            onChoose((chosen) => [...chosen.filter((one) => !sameXmid(one, xmidM)), ...(on ? [xmidM] : [])])
          }
        />
      )}
    </Card>
  );
}
