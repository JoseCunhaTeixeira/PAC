// A section's view, as the Computing page edits it and Modeling's Visualization shows a made line
// (SectionPlot draws it): the plot's margins, the world (m along the line and down) fitted to the
// plot or at true scale, zoomed with the wheel about the cursor and panned by a drag, and where
// a point of the world is on the plot.

import { type PointerEvent as ReactPointerEvent, type SVGProps, useCallback, useEffect, useRef, useState } from "react";
import { useContainerWidth } from "../plots/useContainerWidth";
import { niceTicks, tickDecimals, WHEEL_RATE } from "../plots/useZoom";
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

/** How much `view` stretches the section down, its scale down over its scale across. */
export const exaggeration = (view: View) => view.zPxPerM / view.xPxPerM;

/** Whether `view` stretches the section down or across, beyond TRUE_SCALE_MARGIN_FRACTION. */
export const exaggerated = (view: View) => Math.abs(exaggeration(view) - 1) > TRUE_SCALE_MARGIN_FRACTION;

/** An axis's ticks from `from` to `to`, `count` of them about (PAC's niceTicks), each written
 * with the decimals that keep them apart (`labels`). */
export function axis(from: number, to: number, count: number) {
  const values = niceTicks(from, to, Math.max(count, 1)).map((value) => (value === 0 ? 0 : value));
  const decimals = tickDecimals(values.length > 1 ? values[1] - values[0] : 1);
  return { values, label: (value: number) => (value === 0 ? 0 : value).toFixed(decimals) };
}

/** A section's plot: its frame (measured), its view of the section `spanM` along the line and
 * `depthM` deep (along the line, `takenM` where given: takenSpanM's), fitted at first, when the
 * frame, the section or the scale changes and when `fitted` (a count of the asks) changes; the
 * wheel zooming about the cursor, or with Ctrl calling `onScaleWheel` (its factor: above 1
 * turned up) where given. `sx` and `sz` place a point of the world on the plot, `worldM` a point
 * of the plot in the world. */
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
  const fitting = [spanM[0], spanM[1], depthM, width, height, trueScale, fitted].join(" ");
  const [fittedAs, setFittedAs] = useState(fitting);
  if (fittedAs !== fitting) {
    setFittedAs(fitting);
    setShownView(fit(takenM, depthM, width, height, trueScale));
  }
  // Every view a wheel or a drag asks for, held to the section (clampedView); `reset` the whole.
  const whole = fit(takenM, depthM, width, height, trueScale);
  const plotPx = [width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX, height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX] as const;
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
  const isWhole =
    Math.abs(view.xPxPerM - whole.xPxPerM) <= WHOLE_MARGIN_FRACTION * whole.xPxPerM &&
    Math.abs(view.zPxPerM - whole.zPxPerM) <= WHOLE_MARGIN_FRACTION * whole.zPxPerM;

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
  return { svg, frame, width, height, view, setView, reset, isWhole, trueScale, setTrueScale, sx, sz, worldM };
}

export type SectionView = ReturnType<typeof useSectionView>;

/** The section only looked at: a drag pans it, and the point under the pointer (`cursorM`, the
 * world's; null off the plot), for the read-out. */
export function usePanned(plot: SectionView) {
  const [panned, setPanned] = useState<{ fromPx: Point; view: View } | null>(null);
  const [cursorM, setCursorM] = useState<Point | null>(null);
  const handlers: SVGProps<SVGSVGElement> = {
    onPointerDown: (event: ReactPointerEvent<SVGSVGElement>) => {
      if (event.button !== 0 && event.button !== 1) return;
      plot.svg.current!.setPointerCapture(event.pointerId);
      setPanned({ fromPx: [event.clientX, event.clientY], view: plot.view });
    },
    onPointerMove: (event: ReactPointerEvent<SVGSVGElement>) => {
      const box = plot.svg.current!.getBoundingClientRect();
      setCursorM(plot.worldM(event.clientX - box.left, event.clientY - box.top));
      if (!panned) return;
      const [dxPx, dyPx] = [event.clientX - panned.fromPx[0], event.clientY - panned.fromPx[1]];
      plot.setView({
        ...panned.view,
        x0M: panned.view.x0M - dxPx / panned.view.xPxPerM,
        z0M: panned.view.z0M - dyPx / panned.view.zPxPerM,
      });
    },
    onPointerUp: () => setPanned(null),
    onPointerCancel: () => setPanned(null),
    onPointerLeave: () => setCursorM(null),
  };
  return { handlers, cursorM, cursor: panned ? "grabbing" : "grab" };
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

/** Where the pointer is on the section, as the read-out says it. */
export function placeText(pointM: Point): string {
  return `Position ${num(pointM[0], 4)} m; elevation ${num(-pointM[1], 4)} m`;
}
