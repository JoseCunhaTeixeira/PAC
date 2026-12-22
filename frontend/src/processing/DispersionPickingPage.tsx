import { useCallback, useState } from "react";
import { PROCESSING_PLACE, useAddress } from "../components/address";
import { CrosshairIcon, RulerIcon, StrataIcon } from "../kit/icons";
import { Badge, Callout, Card, Empty, Failed, Loading, Page, Segmented } from "../kit/kit";
import { useArrowKeys } from "../kit/useArrowKeys";
import { useTouchScreen } from "../kit/media";
import { RunSelect, RunsLoading } from "../components/RunSelect";
import { PickedSection } from "./visualization/PickedSection";
import { pickingCell, type WindowAt, sameXmid } from "./picking";
import { PositionRail, RailLegend, type RailCell, type RailTone } from "./PositionRail";
import { useStoredState } from "../kit/stored";
import { railItems, useReceivers, useRun } from "./railStates";
import { useRuns } from "../components/runs";
import { WindowPicking } from "./WindowPicking";
import { holdSaid, holdTone, shownAtEnd, useReadWhileHeld, useRunHold } from "../components/runHold";
import { useFocusCount } from "../kit/focus";

// A window's curve on the rail, in words, in the legend's order.
const CURVE_TONES: [RailTone, string][] = [
  ["auto", "picked automatically"],
  ["hand", "picked by hand"],
  ["none", "not picked"],
];

export default function DispersionPickingPage() {
  const touch = useTouchScreen();
  // The run and the window: the address's, shared with the inversion pages.
  const [params, update] = useAddress(PROCESSING_PLACE);
  const folder = params.get("run") ?? "";
  const asked = params.get("xmid");
  const xmidM = asked === null || !Number.isFinite(Number(asked)) ? null : Number(asked);
  // The window asked: the card shows it once its image and picks are in.
  const at: WindowAt | null = folder !== "" && xmidM !== null ? { folder, xmidM } : null;
  // The window is the run's own: another run clears it.
  const chooseRun = useCallback((next: string) => update({ run: next, xmid: null }), [update]);
  const chooseWindow = (next: number) => update({ xmid: String(next) });

  // What holds the run: nothing picked or deleted meanwhile, its window seen.
  const hold = useRunHold(folder);
  const held = hold !== null;
  // A job working on it: read again as it works (an erased run, not).
  const working = held && hold !== "erased";
  // Back in front: what another tab picked or deleted meanwhile, read again.
  const focused = useFocusCount();
  // The run's windows, modes and picks by position, read again after every pick and deletion, and
  // while a job holds the run: its windows as they finish.
  const [pickCount, setPickCount] = useState(0);
  const [heldReads, setHeldReads] = useState(0);
  const readAgain = useCallback(() => setHeldReads((count) => count + 1), []);
  useReadWhileHeld(working, readAgain);
  const version = `${pickCount}:${working}:${heldReads}:${focused}`;
  const run = useRun(folder, version);
  const { xmidsM, modeCounts, positionPicks } = run;
  const runChoices = useRuns(`${held}:${heldReads}`);

  const [pseudoMode, setPseudoMode] = useStoredState<
    "frequency" | "wavelength"
  >("pac.picking.axis", "frequency");
  // The profile's receivers: a window's cell is their spacing wide, whatever the step.
  const { receiverPositionsM, loading: receiversLoading } = useReceivers(folder);

  // ← and → choose the first window while none is shown; the window's part steps from one.
  useArrowKeys(() => {
    if (xmidM === null && xmidsM.length > 0) chooseWindow(xmidsM[0]);
  });

  const picked = positionPicks.filter((position) => position.modes.length > 0);
  // Each window's cell, as its picks are now, and what the rail's colours say.
  const cells: RailCell[] = positionPicks.map(pickingCell);
  const legend = [{ title: "Curve", items: railItems(CURVE_TONES, new Set(cells.map((cell) => cell.tone))) }];
  return (
    <Page
      icon={<CrosshairIcon size={24} />}
      title="Dispersion picking"
      subtitle="Pick the curves on each dispersion image"
      art="picking"
      actions={<RunSelect runs={runChoices} folder={folder} onChange={chooseRun} />}
    >
      <RunsLoading runs={runChoices} />
      {run.loading && <Loading what="Reading the run…" height={160} />}
      {hold !== null && <Callout tone={holdTone(hold)}>{holdSaid(hold, { choosing: true })}</Callout>}
      {run.error && hold !== "erased" && <Failed title="Windows and picks could not be read">{run.error}</Failed>}
      {run.windows.data && xmidsM.length === 0 && (
        <Callout tone="warn">This run has no window.</Callout>
      )}

      {folder && positionPicks.length > 0 && (
        <div className="stack">
          <Card
            icon={<RulerIcon size={17} />}
            title="Windows"
            hint={touch ? "Tap one, or ← →." : "Click one, or ← →."}
            aside={
              <RailLegend groups={legend} modes={picked.some((position) => position.modes.length > 1)}>
                <Badge
                  tone={
                    picked.length === positionPicks.length ? "ok" : "neutral"
                  }
                >
                  {picked.length}/{positionPicks.length} picked
                </Badge>
              </RailLegend>
            }
          >
            {/* Once the receivers are in, so that no cell changes size as they come. */}
            {receiversLoading ? (
              <Loading what="Reading the windows…" height={57} />
            ) : (
              <PositionRail
                cells={cells}
                receiverPositionsM={receiverPositionsM}
                isActive={(x) => xmidM !== null && sameXmid(x, xmidM)}
                onClick={chooseWindow}
              />
            )}
          </Card>

          {at === null && <Empty icon={<CrosshairIcon size={22} />} title="Choose a window" />}
          {at !== null && (
            <WindowPicking
              folder={folder}
              xmidM={at.xmidM}
              xmidsM={xmidsM}
              onWindow={chooseWindow}
              onPicked={() => setPickCount((previousCount) => previousCount + 1)}
              frozen={held}
              version={working}
              picksVersion={focused}
            />
          )}

          {modeCounts.length > 0 && (
            <Card
              icon={<StrataIcon size={17} />}
              title="Pseudo-sections"
              hint={touch ? "Tap a column to open its window." : "Click a column to open its window."}
              plots
              aside={
                <Segmented
                  size="sm"
                  label="Vertical axis"
                  value={pseudoMode}
                  onChange={setPseudoMode}
                  options={[
                    { value: "frequency", label: "Frequency" },
                    { value: "wavelength", label: "Wavelength" },
                  ]}
                />
              }
            >
              <div className="stack">
                {modeCounts.map((counted) => (
                  <PickedSection
                    key={counted.mode}
                    folder={folder}
                    mode={counted.mode}
                    count={counted.window_count}
                    windows={xmidsM.length}
                    axis={pseudoMode}
                    version={version}
                    marker={xmidM ?? undefined}
                    onPick={(position) =>
                      chooseWindow(
                        xmidsM.reduce(
                          (best, x) =>
                            Math.abs(x - position) < Math.abs(best - position)
                              ? x
                              : best,
                          xmidsM[0],
                        ),
                      )
                    }
                    notSaved={hold !== null ? shownAtEnd(hold) : "Not saved yet. Your next pick saves it."}
                  />
                ))}
              </div>
            </Card>
          )}
        </div>
      )}
    </Page>
  );
}
