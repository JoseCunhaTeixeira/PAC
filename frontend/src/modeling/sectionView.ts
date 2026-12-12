// A section's view, as the Computing page edits it and Modeling's Visualization shows a made line
// (SectionPlot draws it): the plot's margins, the world (m along the line and down) fitted to the
// plot or at true scale, zoomed with the wheel about the cursor or to a box, panned by a drag, and
// where a point of the world is on the plot.

import { type PointerEvent as ReactPointerEvent, type SVGProps, useCallback, useEffect, useRef, useState } from "react";
import { usePlotBox } from "../kit/plotBox";
import { useContainerWidth } from "../plots/useContainerWidth";
import { niceStep, niceTicks, tickDecimals, WHEEL_RATE } from "../plots/useZoom";
import { num } from "../kit/numbers";
import type { Point } from "./model";

// The plot's margins, as PAC's sections: the elevations on the left, the positions under, the
// receivers and shots on top, the colour bar on the right.
export const MARGIN_LEFT_PX = 62, MARGIN_TOP_PX = 40, MARGIN_RIGHT_PX = 104, MARGIN_BOTTOM_PX = 46;
// The colour bar's width and its distance from the plot.
export const BAR_WIDTH_PX = 14, BAR_GAP_PX = 14;
// A receiver's ▽ is drawn this far above its tip, where it stands.
export const RECEIVER_ROW_PX = 9;
// The section's size until its frame is measured.
const BASE_WIDTH_PX = 900, BASE_HEIGHT_PX = 520;
// The ticks' spacing at least, across and down.
export const TICK_ACROSS_PX = 80, TICK_DOWN_PX = 44;
// A view whose scales are within this fraction of the whole's shows the whole: a float's rounding.
const WHOLE_MARGIN_FRACTION = 1e-9;
// A view whose scale down is within this fraction of its scale across is said at true scale: its
// exaggeration written to a tenth (1.0×) shows none.
export const TRUE_SCALE_MARGIN_FRACTION = 0.05;
// The first view reaches this fraction of the model's span past a receiver or a shot beyond it.
const TAKEN_PAD_FRACTION = 0.02;
// A drag moving the pointer this far at most (px) is a click; a zoom's box as narrow or as low,
// no zoom.
export const DRAG_PX = 3;

/** What a drag does in a section only looked at, said under it: the hand's, the zoom's. */
export const LOOK_HINTS = {
  pan: "Drag to move the view; the wheel zooms.",
  zoom: "Drag a box to zoom into it; the wheel zooms too.",
} as const;

/** What the plot shows: the world (m along the line and down) at its top left, and its scale
 * (px a metre) across and down. */
export interface View {
  x0M: number;
  z0M: number;
  xPxPerM: number;
  zPxPerM: number;
}

/** What the first view takes in along the line (m): the model's span (`spanM`), widened to hold
 * every receiver and shot (`xsM`, m) with a fiftieth of the span to spare. */
export function takenSpanM(spanM: readonly [number, number], xsM: readonly number[]): [number, number] {
  const padM = TAKEN_PAD_FRACTION * (spanM[1] - spanM[0]);
  return [Math.min(spanM[0], ...xsM.map((xM) => xM - padM)), Math.max(spanM[1], ...xsM.map((xM) => xM + padM))];
}

/** The view filling the plot with the section (`spanM` along the line, `depthM` down), or at
 * true scale (as much across as down) as large as it fits. */
function fit(spanM: readonly [number, number], depthM: number, width: number, height: number, trueScale: boolean): View {
  const [startM, endM] = spanM;
  const xPxPerM = Math.max(width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX, 60) / (endM - startM);
  const zPxPerM = Math.max(height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX, 60) / depthM;
  const pxPerM = Math.min(xPxPerM, zPxPerM);
  return trueScale
    ? { x0M: startM, z0M: 0, xPxPerM: pxPerM, zPxPerM: pxPerM }
    : { x0M: startM, z0M: 0, xPxPerM, zPxPerM };
}

/** `view` held to the section (`spanM` along the line, `depthM` deep) as Processing's plots hold
 * theirs (useZoom's clampView): zoomed out no further than the `whole` (the fitted view), its
 * scales kept in their ratio, and panned no further than the section's edges along an axis it
 * does not show whole (`plotPx`: the plot's width and height). */
export function clampedView(
  view: View,
  whole: View,
  spanM: readonly [number, number],
  depthM: number,
  plotPx: readonly [number, number],
): View {
  const factor = Math.max(1, whole.xPxPerM / view.xPxPerM, whole.zPxPerM / view.zPxPerM);
  const [xPxPerM, zPxPerM] = [view.xPxPerM * factor, view.zPxPerM * factor];
  // Along an axis: where the section's whole length is in sight, the whole's start; else the
  // view's, kept between the section's edges.
  const within = (startM: number, endM: number, shownM: number, wholeStartM: number, atM: number) =>
    shownM >= endM - startM ? wholeStartM : Math.min(Math.max(atM, startM), endM - shownM);
  return {
    x0M: within(spanM[0], spanM[1], plotPx[0] / xPxPerM, whole.x0M, view.x0M),
    z0M: within(0, depthM, plotPx[1] / zPxPerM, whole.z0M, view.z0M),
    xPxPerM,
    zPxPerM,
  };
}

/** Whether `view` shows the `whole` section: at its scales, to within WHOLE_MARGIN_FRACTION. */
function showsWhole(view: View, whole: View): boolean {
  return (
    Math.abs(view.xPxPerM - whole.xPxPerM) <= WHOLE_MARGIN_FRACTION * whole.xPxPerM &&
    Math.abs(view.zPxPerM - whole.zPxPerM) <= WHOLE_MARGIN_FRACTION * whole.zPxPerM
  );
}

/** `view` once the plot's frame changes size (a problem said under the section, a window
 * resized): the whole section fitted to the new frame (`whole`, `plotPx`) where `view` showed it
 * whole in the old one (`before`); else `view` as it was, its scale and its top left kept, held to
 * the section (clampedView). */
export function reframedView(
  view: View,
  before: View,
  whole: View,
  spanM: readonly [number, number],
  depthM: number,
  plotPx: readonly [number, number],
): View {
  return showsWhole(view, before) ? whole : clampedView(view, whole, spanM, depthM, plotPx);
}

/** The view a zoom's box asks for (`fromPx` to `toPx`, either corner first: px of the plot's svg,
 * in `view`): the box filling the plot (`plotPx`: its width and height), or at true scale
 * (`trueScale`) its middle at the plot's, as much across as down; null for a box too small to see
 * (DRAG_PX across or down at most). */
export function boxedView(
  view: View,
  fromPx: readonly [number, number],
  toPx: readonly [number, number],
  plotPx: readonly [number, number],
  trueScale: boolean,
): View | null {
  const [leftPx, rightPx] = [Math.min(fromPx[0], toPx[0]), Math.max(fromPx[0], toPx[0])];
  const [topPx, bottomPx] = [Math.min(fromPx[1], toPx[1]), Math.max(fromPx[1], toPx[1])];
  if (rightPx - leftPx <= DRAG_PX || bottomPx - topPx <= DRAG_PX) return null;
  const [leftM, rightM] = [leftPx, rightPx].map((px) => view.x0M + (px - MARGIN_LEFT_PX) / view.xPxPerM);
  const [topM, bottomM] = [topPx, bottomPx].map((px) => view.z0M + (px - MARGIN_TOP_PX) / view.zPxPerM);
  let [xPxPerM, zPxPerM] = [plotPx[0] / (rightM - leftM), plotPx[1] / (bottomM - topM)];
  if (trueScale) xPxPerM = zPxPerM = Math.min(xPxPerM, zPxPerM);
  return {
    xPxPerM,
    zPxPerM,
    x0M: (leftM + rightM) / 2 - plotPx[0] / 2 / xPxPerM,
    z0M: (topM + bottomM) / 2 - plotPx[1] / 2 / zPxPerM,
  };
}

/** How much `view` stretches the section down, its scale down over its scale across. */
export const exaggeration = (view: View) => view.zPxPerM / view.xPxPerM;

/** Whether `view` stretches the section down or across, beyond TRUE_SCALE_MARGIN_FRACTION. */
export const exaggerated = (view: View) => Math.abs(exaggeration(view) - 1) > TRUE_SCALE_MARGIN_FRACTION;

/** An axis's ticks from `from` to `to`, `count` of them about (PAC's niceTicks), `step` apart
 * (null where there is no range), each written with the decimals that keep them apart (`label`). */
export function axis(from: number, to: number, count: number) {
  const step = niceStep(from, to, Math.max(count, 1));
  const values = niceTicks(from, to, Math.max(count, 1)).map((value) => (value === 0 ? 0 : value));
  const decimals = tickDecimals(step ?? 1);
  return { values, step, label: (value: number) => (value === 0 ? 0 : value).toFixed(decimals) };
}

/** The section's grid in `view`, on a plot `plotWidthPx` by `plotHeightPx`: its lines at the axes'
 * ticks, along the line (`positions`) and down from the section's top (`depths`), about
 * TICK_ACROSS_PX and TICK_DOWN_PX apart; `stepsM` their steps (m) across and down, where
 * snapping puts what is placed (null on a plot with no room for them). */
export function sectionGrid(view: View, plotWidthPx: number, plotHeightPx: number) {
  const positions = axis(view.x0M, view.x0M + plotWidthPx / view.xPxPerM, plotWidthPx / TICK_ACROSS_PX);
  const depths = axis(Math.max(view.z0M, 0), view.z0M + plotHeightPx / view.zPxPerM, plotHeightPx / TICK_DOWN_PX);
  const stepsM: Point | null = positions.step !== null && depths.step !== null ? [positions.step, depths.step] : null;
  return { positions, depths, stepsM };
}

/** A section's plot: its frame (measured), its view of the section `spanM` along the line and
 * `depthM` deep (along the line, `takenM` where given: takenSpanM's), fitted at first, when the
 * section or the scale changes and when `fitted` (a count of the asks) changes, and kept zoomed
 * when the frame's size changes (reframedView); the wheel zooming about the cursor, or with Ctrl calling `onScaleWheel` (its factor: above 1
 * turned up) where given; `zoomTo` zooming to a box (boxedView's). `sx` and `sz` place a point of
 * the world on the plot, `worldM` a point of the plot in the world. */
export function useSectionView(
  spanM: readonly [number, number],
  depthM: number,
  {
    fitted = 0,
    onScaleWheel,
    takenM = spanM,
  }: { fitted?: number; onScaleWheel?: (factor: number) => void; takenM?: readonly [number, number] } = {},
) {
  const svg = useRef<SVGSVGElement>(null);
  const [frame, measuredWidth, measuredHeight] = useContainerWidth<HTMLDivElement>();
  const width = measuredWidth || BASE_WIDTH_PX;
  const height = measuredHeight || BASE_HEIGHT_PX;
  const [trueScale, setTrueScale] = useState(false);
  const [view, setShownView] = useState<View>(() => fit(takenM, depthM, width, height, false));
  const whole = fit(takenM, depthM, width, height, trueScale);
  const plotPx = [width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX, height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX] as const;
  // What the view was made for: the section, the scale and the asks (`fitting`), and the frame's
  // size; the whole fitted on a new `fitting`, a new size reframing the view (reframedView).
  const fitting = [spanM[0], spanM[1], depthM, trueScale, fitted].join(" ");
  const [madeFor, setMadeFor] = useState({ fitting, widthPx: width, heightPx: height });
  if (madeFor.fitting !== fitting || `${madeFor.widthPx} ${madeFor.heightPx}` !== `${width} ${height}`) {
    setMadeFor({ fitting, widthPx: width, heightPx: height });
    const before = fit(takenM, depthM, madeFor.widthPx, madeFor.heightPx, trueScale);
    setShownView((now) => (madeFor.fitting !== fitting ? whole : reframedView(now, before, whole, takenM, depthM, plotPx)));
  }
  // Every view a wheel or a drag asks for, held to the section (clampedView); `reset` the whole.
  const held = (next: View) => clampedView(next, whole, takenM, depthM, plotPx);
  // The latest frame's limits, for the wheel's listener and a drag (setView stays one function).
  const holding = useRef(held);
  useEffect(() => {
    holding.current = held;
  });
  const setView = useCallback(
    (next: View | ((now: View) => View)) =>
      setShownView((now) => holding.current(typeof next === "function" ? next(now) : next)),
    [],
  );
  const reset = () => setShownView(whole);
  const zoomTo = (fromPx: Point, toPx: Point) => {
    const boxed = boxedView(view, fromPx, toPx, plotPx, trueScale);
    if (boxed) setView(boxed);
  };
  const isWhole = showsWhole(view, whole);

  // The wheel zooms around the cursor (a listener of its own: React's wheel ones are passive).
  const scaled = useRef(onScaleWheel);
  useEffect(() => {
    scaled.current = onScaleWheel;
  }, [onScaleWheel]);
  useEffect(() => {
    const element = svg.current!;
    const zoom = (event: WheelEvent) => {
      event.preventDefault();
      const factor = Math.exp(-event.deltaY * WHEEL_RATE);
      if (event.ctrlKey && scaled.current) {
        scaled.current(factor);
        return;
      }
      const box = element.getBoundingClientRect();
      const [px, py] = [event.clientX - box.left, event.clientY - box.top];
      setView((now) => {
        const [xM, zM] = [now.x0M + (px - MARGIN_LEFT_PX) / now.xPxPerM, now.z0M + (py - MARGIN_TOP_PX) / now.zPxPerM];
        const [xPxPerM, zPxPerM] = [now.xPxPerM * factor, now.zPxPerM * factor];
        return { xPxPerM, zPxPerM, x0M: xM - (px - MARGIN_LEFT_PX) / xPxPerM, z0M: zM - (py - MARGIN_TOP_PX) / zPxPerM };
      });
    };
    element.addEventListener("wheel", zoom, { passive: false });
    return () => element.removeEventListener("wheel", zoom);
  }, [setView]);

  const sx = (xM: number) => MARGIN_LEFT_PX + (xM - view.x0M) * view.xPxPerM;
  const sz = (depthM: number) => MARGIN_TOP_PX + (depthM - view.z0M) * view.zPxPerM;
  const worldM = (px: number, py: number): Point => [
    view.x0M + (px - MARGIN_LEFT_PX) / view.xPxPerM,
    view.z0M + (py - MARGIN_TOP_PX) / view.zPxPerM,
  ];
  const grid = sectionGrid(view, Math.max(plotPx[0], 0), Math.max(plotPx[1], 0));
  return { svg, frame, width, height, view, setView, reset, zoomTo, isWhole, trueScale, setTrueScale, sx, sz, worldM, grid };
}

export type SectionView = ReturnType<typeof useSectionView>;

/** A zoom's box being dragged: from where it began to the pointer (px of the plot's svg). */
export interface ZoomBox {
  fromPx: Point;
  toPx: Point;
}

/** The section only looked at (Visualization's): a drag does what its box's tool says (kit's
 * BoxTools), the hand moving the view, the zoom drawing a box (`zoomBox`, SectionPlot's to draw)
 * the plot then shows; a middle or a Shift drag always moves it. While zoomed, the box's "Reset
 * zoom" brings back the whole section. The point under the pointer (`cursorM`, the world's; null
 * off the plot) and what a drag does (`hint`), for the read-out. */
export function useLooked(plot: SectionView) {
  const box = usePlotBox();
  const tool = box?.tool === "zoom" ? "zoom" : "pan";
  const [drag, setDrag] = useState<({ kind: "pan"; view: View } | { kind: "box"; toPx: Point }) & { fromPx: Point } | null>(
    null,
  );
  const [cursorM, setCursorM] = useState<Point | null>(null);
  // The latest way back to the whole, handed to the box once while zoomed.
  const reset = useRef(plot.reset);
  useEffect(() => {
    reset.current = plot.reset;
  });
  const add = box?.add;
  const zoomed = !plot.isWhole;
  useEffect(() => {
    if (!add || !zoomed) return;
    return add(() => reset.current());
  }, [add, zoomed]);
  const at = (event: ReactPointerEvent<SVGSVGElement>): Point => {
    const frame = plot.svg.current!.getBoundingClientRect();
    return [event.clientX - frame.left, event.clientY - frame.top];
  };
  const handlers: SVGProps<SVGSVGElement> = {
    onPointerDown: (event: ReactPointerEvent<SVGSVGElement>) => {
      if (event.button !== 0 && event.button !== 1) return;
      plot.svg.current!.setPointerCapture(event.pointerId);
      if (event.button === 1 || event.shiftKey || tool === "pan")
        setDrag({ kind: "pan", fromPx: [event.clientX, event.clientY], view: plot.view });
      else setDrag({ kind: "box", fromPx: at(event), toPx: at(event) });
    },
    onPointerMove: (event: ReactPointerEvent<SVGSVGElement>) => {
      const pointPx = at(event);
      setCursorM(plot.worldM(...pointPx));
      if (drag?.kind === "box") setDrag({ ...drag, toPx: pointPx });
      if (drag?.kind !== "pan") return;
      const [dxPx, dyPx] = [event.clientX - drag.fromPx[0], event.clientY - drag.fromPx[1]];
      plot.setView({
        ...drag.view,
        x0M: drag.view.x0M - dxPx / drag.view.xPxPerM,
        z0M: drag.view.z0M - dyPx / drag.view.zPxPerM,
      });
    },
    onPointerUp: () => {
      if (drag?.kind === "box") plot.zoomTo(drag.fromPx, drag.toPx);
      setDrag(null);
    },
    onPointerCancel: () => setDrag(null),
    onPointerLeave: () => setCursorM(null),
  };
  const cursor = drag?.kind === "pan" ? "grabbing" : tool === "zoom" ? "zoom-in" : "grab";
  return { handlers, cursorM, cursor, zoomBox: drag?.kind === "box" ? drag : null, hint: LOOK_HINTS[tool] };
}

/** `pointsM` (x, depth; m) as an SVG shape's points in `view`. */
export function plotted(pointsM: number[][], view: View): string {
  return pointsM
    .map(
      ([xM, depthM]) =>
        `${(MARGIN_LEFT_PX + (xM - view.x0M) * view.xPxPerM).toFixed(1)},${(MARGIN_TOP_PX + (depthM - view.z0M) * view.zPxPerM).toFixed(1)}`,
    )
    .join(" ");
}

/** Where the pointer is on the section, as the read-out says it: its position along the line and
 * its elevation. */
export function placeText(pointM: Point): string {
  return `Position ${num(pointM[0], 4)} m; elevation ${num(-pointM[1], 4)} m`;
}
