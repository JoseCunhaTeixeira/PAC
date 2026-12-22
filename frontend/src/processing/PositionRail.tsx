import { useEffect, useRef, type ReactNode } from "react";
import { cellMetres, cellWidth, COUNT_MIN_W } from "../plots/profileDraw";
import { useContainerWidth } from "../plots/useContainerWidth";
import { capitalized } from "../kit/tips";
import { xmidText } from "../kit/numbers";
import { useTouchScreen } from "../kit/media";

// The windows along the profile as a rail of cells across the card, each at its window's middle (a
// window missing, a gap), a receiver's spacing wide whatever the windows' step (a larger step,
// larger gaps): its state a colour, the selected ones outlined, in it how many modes were picked
// in it when more than one; under them, the first, middle and last windows' positions. The picking
// page selects one (a click); the inversion pages paint several: press on a position and drag
// across the others, all set as the first one becomes.

/** inverted; refused: inverted, its model refused by a check; hand: picked by hand; auto: picked
 * automatically; none: not picked, or not inverted; left: left out at the assistant's picks, not
 * inverted since; off: cannot be chosen. */
export type RailTone = "inverted" | "refused" | "hand" | "auto" | "none" | "left" | "off";

export interface RailCell {
  xmidM: number;
  tone: RailTone;
  title: string;
  /** The modes picked in it: how many, written in its curve's band when more than one. */
  modes?: number[];
}

/** A swatch of the windows' legend: a window's state on a rail, or on Visualization's profile (within
 * or beyond the limits of its measures, refused, failed), or one using the record shown (the
 * records' stage: in the series' blue). */
export type LegendTone = RailTone | "pass" | "beyond" | "failed" | "series";

/** The windows' legend, the rails' and Visualization's profile's: what their colours mean, in groups
 * of swatches, a titled group outlined (a window's "Image" or "Curve": its states), the others
 * standing alone; then the count of modes a cell writes, and the profile's other marks
 * (`children`). */
export function RailLegend({
  groups,
  modes = false,
  children,
}: {
  groups: { title?: string; items: [LegendTone, string][] }[];
  /** The count of modes a cell writes, when some cell picked more than one. */
  modes?: boolean;
  children?: ReactNode;
}) {
  return (
    <div className="rail-legend">
      {groups.map((group, i) => (
        <span key={i} className={`rail-legend-group${group.title ? " titled" : ""}`}>
          {group.title && <b>{group.title}</b>}
          {group.items.map(([tone, label]) => (
            <span key={tone}>
              <i className={tone} />
              {capitalized(label)}
            </span>
          ))}
        </span>
      ))}
      {modes && (
        <span className="rail-legend-group">
          <span data-tip="Modes picked in a window, when > 1">
            <i className="count">2</i>
            {"> 1 mode picked"}
          </span>
        </span>
      )}
      {children}
    </div>
  );
}

/** The windows' span: the first's middle to the last's, half a cell around. */
function windowsSpan(xmidsM: readonly number[], cellLengthM: number): [number, number] {
  const halfM = Number.isFinite(cellLengthM) && cellLengthM > 0 ? cellLengthM / 2 : 1;
  return [Math.min(...xmidsM) - halfM, Math.max(...xmidsM) + halfM];
}

/** The first window's position under its start, the last's under its end, the middle's under
 * its middle, as every page says a window's (xmidText); `left`, a cell's left, `width` its
 * width. */
function RailAxis({
  cells,
  left,
  width,
}: {
  cells: RailCell[];
  left: (xmidM: number) => number;
  width: number;
}) {
  const first = cells[0].xmidM;
  const last = cells[cells.length - 1].xmidM;
  const middleXmidM = cells[Math.floor(cells.length / 2)].xmidM;
  return (
    <div className="rail-axis">
      <span style={{ left: left(first) }}>{xmidText(first)}</span>
      {cells.length > 2 && (
        <span className="middle" style={{ left: left(middleXmidM) + width / 2 }}>
          {xmidText(middleXmidM)}
        </span>
      )}
      <span className="last" style={{ left: left(last) + width }}>
        {xmidText(last)}
      </span>
    </div>
  );
}

export function PositionRail({
  cells,
  receiverPositionsM,
  isActive,
  onClick,
  onPaint,
}: {
  cells: RailCell[];
  /** The profile's receivers: a cell is their spacing wide (the windows' tightest without them). */
  receiverPositionsM: readonly number[];
  isActive: (xmidM: number) => boolean;
  onClick?: (xmidM: number) => void;
  /** Several positions at once: each cell the drag crosses set on or off. */
  onPaint?: (xmidM: number, on: boolean) => void;
}) {
  // Its width, measured: the rail is there from the start, its cells as they come.
  const [railRef, width] = useContainerWidth<HTMLDivElement>();
  // What the drag sets the cells it crosses to, while the button is held.
  const painting = useRef<boolean | null>(null);
  // On a touch screen a tap anywhere on the rail takes the nearest window: the cells keep the
  // profile's scale, narrower than a finger.
  const touch = useTouchScreen();
  useEffect(() => {
    const stop = () => {
      painting.current = null;
    };
    window.addEventListener("mouseup", stop);
    return () => window.removeEventListener("mouseup", stop);
  }, []);

  const xmidsM = cells.map((cell) => cell.xmidM);
  const [startM, endM] = windowsSpan(xmidsM, cellMetres(xmidsM, receiverPositionsM));
  const cellWidthPx = cellWidth(xmidsM, receiverPositionsM, endM - startM, width);
  const left = (xmidM: number) => ((xmidM - startM) / (endM - startM)) * width - cellWidthPx / 2;
  return (
    <div className="rail" ref={railRef}>
      {cells.length > 0 && width > 0 && (
        <>
          <div className="rail-lane">
            <div
              className={`rail-cells${onPaint ? " paint" : ""}`}
              role="listbox"
              aria-label="Windows along the profile"
              aria-multiselectable={onPaint ? true : undefined}
              onClick={
                touch
                  ? (event) => {
                      if (event.target !== event.currentTarget) return;
                      const x = event.clientX - event.currentTarget.getBoundingClientRect().left;
                      const nearest = cells
                        .filter((cell) => cell.tone !== "off")
                        .reduce<RailCell | null>(
                          (best, cell) =>
                            best && Math.abs(left(best.xmidM) + cellWidthPx / 2 - x) <= Math.abs(left(cell.xmidM) + cellWidthPx / 2 - x) ? best : cell,
                          null,
                        );
                      if (!nearest) return;
                      if (onPaint) onPaint(nearest.xmidM, !isActive(nearest.xmidM));
                      else onClick?.(nearest.xmidM);
                    }
                  : undefined
              }
            >
              {cells.map((cell) => {
                // How many modes were picked in it, when more than one (a cell wide enough).
                const modeCount = cell.modes?.length ?? 0;
                const count = modeCount > 1 && cellWidthPx >= COUNT_MIN_W ? modeCount : null;
                return (
                  <button
                    key={cell.xmidM}
                    type="button"
                    role="option"
                    aria-selected={isActive(cell.xmidM)}
                    disabled={cell.tone === "off"}
                    data-tip={cell.title}
                    data-tip-place="above"
                    className={`rail-cell ${cell.tone}${isActive(cell.xmidM) ? " active" : ""}`}
                    style={{ left: left(cell.xmidM), width: cellWidthPx }}
                    onClick={onPaint ? undefined : () => onClick?.(cell.xmidM)}
                    onMouseDown={
                      onPaint
                        ? (e) => {
                            e.preventDefault(); // no text selection while painting
                            const on = !isActive(cell.xmidM);
                            painting.current = on;
                            onPaint(cell.xmidM, on);
                          }
                        : undefined
                    }
                    onMouseEnter={
                      onPaint
                        ? () => {
                            if (painting.current !== null && cell.tone !== "off") onPaint(cell.xmidM, painting.current);
                          }
                        : undefined
                    }
                  >
                    {count}
                  </button>
                );
              })}
            </div>
          </div>
          <RailAxis cells={cells} left={left} width={cellWidthPx} />
        </>
      )}
    </div>
  );
}
