// A section's view, as the Drawing page edits it and Modeling's Visualization shows a modeled profile
// (SectionPlot draws it): the plot's margins, the world (m along the profile and down) fitted to the
// plot or at true scale, zoomed with the wheel about the cursor, by two fingers' pinch or to a box,
// panned by a drag, and where a point of the world is on the plot.

import { type PointerEvent as ReactPointerEvent, type SVGProps, useCallback, useEffect, useRef, useState } from "react";
import { dragKind, MOVING_CURSOR, TOOL_CURSORS, usePlotBox, type Tool } from "../kit/plotBox";
import type { ClientPoint } from "../kit/fingers";
import { useTouchScreen } from "../kit/media";
import { pinchOf } from "../plots/pinch";
import { useTouchGestures } from "../plots/useTouchGestures";
import { useContainerWidth } from "../plots/useContainerWidth";
import { axisTicks, WHEEL_RATE } from "../plots/useZoom";
import { metresNumber } from "../kit/numbers";
import { reading, type Readout } from "../kit/tips";
import { AXES } from "../plots/plotDraw";
import type { Point, ShownM } from "./model";

// The plot's margins, as PAC's sections: the elevations on the left, the positions under, the
// receivers and shots on top, the colour bar over them at the right.
export const MARGIN_LEFT_PX = 62, MARGIN_TOP_PX = 44, MARGIN_RIGHT_PX = 16, MARGIN_BOTTOM_PX = 46;
// A receiver's ▽ is drawn this far above its tip, where it stands.
export const RECEIVER_ROW_PX = 9;
// The receivers' and shots' marks reach this far above where they stand (a chosen receiver's ▽):
// the colour bar stands over them.
export const MARKS_ABOVE_PX = 15;
// The section's size until its frame is measured.
const BASE_WIDTH_PX = 900, BASE_HEIGHT_PX = 520;
// A view whose scales are within this fraction of the whole's shows the whole: a float's rounding.
const WHOLE_MARGIN_FRACTION = 1e-9;
// The first view reaches this fraction of the model's span past a receiver or a shot beyond it;
// the widest, this fraction of the chosen shot's domain's width past its sides and of its depth
// under its bottom (paddedFrameM), as the Meshes tab's first view a run's mesh.
const TAKEN_PAD_FRACTION = 0.02;
// A drag moving the pointer this far at most (px) is a click; a zoom's box as narrow or as low,
// no zoom.
export const DRAG_PX = 3;
// SectionPlot's hatch for ground whose content is not known (yet), and the fill that paints it.
export const EMPTY_GROUND_ID = "modeling-empty";
export const EMPTY_GROUND = `url(#${EMPTY_GROUND_ID})`;
// SectionPlot's hatch for a run's C-PML layers, the other way round (modeling.css paints its
// band and its legend's piece with it).
export const C_PML_ID = "modeling-c-pml";

/** What the plot shows: the world (m along the profile and down) at its top left, and its scale
 * (px a metre) across and down. */
export interface View {
  x0M: number;
  z0M: number;
  xPxPerM: number;
  zPxPerM: number;
}

/** What the first view takes in along the profile (m): the model's span (`spanM`), widened to hold
 * every receiver and shot (`xsM`, m) with a fiftieth of the span to spare. */
export function takenSpanM(spanM: readonly [number, number], xsM: readonly number[]): [number, number] {
  const padM = TAKEN_PAD_FRACTION * (spanM[1] - spanM[0]);
  return [Math.min(spanM[0], ...xsM.map((xM) => xM - padM)), Math.max(spanM[1], ...xsM.map((xM) => xM + padM))];
}

/** The most a view may take in, zoomed out or panned: the section taken in (`takenM` along the
 * profile, `depthM` down; m) and the chosen shot's whole domain (null: none known; its sides m along
 * the profile and its bottom's elevation, m), its absorbing layers around the model, with a fiftieth
 * of its width to spare past its sides and of its depth under its bottom, in the first view's
 * shape (as wide for its depth as `takenM` for `depthM`): as deep as it then holds across, or
 * deeper for the domain's bottom, widened about its middle. */
export function widestM(
  takenM: readonly [number, number],
  depthM: number,
  domain: { left_m: number; right_m: number; bottom_m: number } | null,
): { spanM: [number, number]; depthM: number } {
  if (!domain) return { spanM: [takenM[0], takenM[1]], depthM };
  const padded = paddedFrameM([domain.left_m, domain.right_m], -domain.bottom_m);
  const [startM, endM] = [Math.min(takenM[0], padded.spanM[0]), Math.max(takenM[1], padded.spanM[1])];
  const acrossPerDown = (takenM[1] - takenM[0]) / depthM;
  const deepM = Math.max((endM - startM) / acrossPerDown, padded.depthM);
  const [middleM, halfM] = [(startM + endM) / 2, (deepM * acrossPerDown) / 2];
  return { spanM: [middleM - halfM, middleM + halfM], depthM: deepM };
}

/** A frame (`spanM` along the profile, `depthM` down from the section's top; m) with a fiftieth of
 * its width to spare past its sides and of its depth under its bottom: its edges clear of the
 * plot's. */
export function paddedFrameM(spanM: readonly [number, number], depthM: number): { spanM: [number, number]; depthM: number } {
  const padM = TAKEN_PAD_FRACTION * (spanM[1] - spanM[0]);
  return { spanM: [spanM[0] - padM, spanM[1] + padM], depthM: depthM * (1 + TAKEN_PAD_FRACTION) };
}

/** The view filling the plot with the section (`spanM` along the profile, `depthM` down), or at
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

/** `view` held to the section (`spanM` along the profile, `depthM` deep) as Processing's plots hold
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
 * the widest it may take in (clampedView: `widest` fitted to the new frame, over `spanM` along the
 * profile and `depthM` down). */
export function reframedView(
  view: View,
  before: View,
  whole: View,
  widest: View,
  spanM: readonly [number, number],
  depthM: number,
  plotPx: readonly [number, number],
): View {
  return showsWhole(view, before) ? whole : clampedView(view, widest, spanM, depthM, plotPx);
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

/** The view after a pinch over the section (or the wheel, the pointer its fingers): the world under
 * the fingers' middle at `fromPx` (px of the svg) brought under `toPx`, its scales grown by `factor`.
 * Not clamped. */
export function pinchedSectionView(view: View, fromPx: Point, toPx: Point, factor: number): View {
  const [xM, zM] = [view.x0M + (fromPx[0] - MARGIN_LEFT_PX) / view.xPxPerM, view.z0M + (fromPx[1] - MARGIN_TOP_PX) / view.zPxPerM];
  const [xPxPerM, zPxPerM] = [view.xPxPerM * factor, view.zPxPerM * factor];
  return { xPxPerM, zPxPerM, x0M: xM - (toPx[0] - MARGIN_LEFT_PX) / xPxPerM, z0M: zM - (toPx[1] - MARGIN_TOP_PX) / zPxPerM };
}

/** How much `view` stretches the section down, its scale down over its scale across. */
export const exaggeration = (view: View) => view.zPxPerM / view.xPxPerM;

/** The section's grid in `view`, on a plot `plotWidthPx` by `plotHeightPx`: its axes' ticks (every
 * plot's, axisTicks'), along the profile (`positions`) and down from the section's top (`depths`);
 * `stepsM` their steps (m) across and down, where snapping puts what is placed on the Drawing
 * page's section, its lines drawn there (null on a plot with no room for them). */
export function sectionGrid(view: View, plotWidthPx: number, plotHeightPx: number) {
  const positions = axisTicks(view.x0M, view.x0M + plotWidthPx / view.xPxPerM, plotWidthPx, "across");
  const depths = axisTicks(Math.max(view.z0M, 0), view.z0M + plotHeightPx / view.zPxPerM, plotHeightPx, "up");
  const stepsM: Point | null = positions.step !== null && depths.step !== null ? [positions.step, depths.step] : null;
  return { positions, depths, stepsM };
}

/** A section's fingers, as its page takes them (the Drawing page's tools); a section without takes a
 * finger as its box's tool says (the Zoom draws a box, the pointer leaves it to the page's scroll). */
export interface SectionTouch {
  /** Whether a finger's press at `atPx` (px of the svg) drags what is there: held from the page's
   * scroll. */
  grabs(atPx: Point): boolean;
  /** Whether the tool draws wherever a finger lands (a shape, the zoom's box): the page never
   * scrolls under it. */
  everywhere: boolean;
  /** A finger held still at `atPx`: a right click's removal there. */
  onHold(atPx: Point): void;
}

/** A section's plot: its frame (measured), its view of the section `spanM` along the profile and
 * `depthM` deep (along the profile, `takenM` where given: takenSpanM's), fitted at first, when the
 * section or the scale changes and when `fitted` (a count of the asks) changes, and kept zoomed
 * when the frame's size changes (reframedView); zoomed out and panned as far as the widest it may
 * take in (`widest` where given: widestM's, a shot's whole domain around the model), else the
 * section; the wheel zooming about the cursor, or with Ctrl calling `onScaleWheel` (its factor:
 * above 1 turned up) where given; `zoomTo` zooming to a box (boxedView's). On a touch screen, two
 * fingers pinch the view about their middle, one as `touch` says (SectionTouch), its `touchAction`
 * the svg's. `sx` and `sz` place a point of the world on the plot, `worldM` a point of the plot in the
 * world. */
export function useSectionView(
  spanM: readonly [number, number],
  depthM: number,
  {
    fitted = 0,
    onScaleWheel,
    takenM = spanM,
    widest = { spanM: takenM, depthM },
    touch,
  }: {
    fitted?: number;
    onScaleWheel?: (factor: number) => void;
    takenM?: readonly [number, number];
    widest?: { spanM: readonly [number, number]; depthM: number };
    touch?: SectionTouch;
  } = {},
) {
  const svg = useRef<SVGSVGElement>(null);
  const [frame, measuredWidth, measuredHeight] = useContainerWidth<HTMLDivElement>();
  const width = measuredWidth || BASE_WIDTH_PX;
  const height = measuredHeight || BASE_HEIGHT_PX;
  const [trueScale, setTrueScale] = useState(false);
  const [view, setShownView] = useState<View>(() => fit(takenM, depthM, width, height, false));
  const whole = fit(takenM, depthM, width, height, trueScale);
  const widestView = fit(widest.spanM, widest.depthM, width, height, trueScale);
  const plotPx = [width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX, height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX] as const;
  // What the view was made for: the section, the scale and the asks (`fitting`), and the frame's
  // size; the whole fitted on a new `fitting`, a new size reframing the view (reframedView).
  const fitting = [spanM[0], spanM[1], depthM, trueScale, fitted].join(" ");
  const [madeFor, setMadeFor] = useState({ fitting, widthPx: width, heightPx: height });
  if (madeFor.fitting !== fitting || `${madeFor.widthPx} ${madeFor.heightPx}` !== `${width} ${height}`) {
    setMadeFor({ fitting, widthPx: width, heightPx: height });
    const before = fit(takenM, depthM, madeFor.widthPx, madeFor.heightPx, trueScale);
    setShownView((now) =>
      madeFor.fitting !== fitting ? whole : reframedView(now, before, whole, widestView, widest.spanM, widest.depthM, plotPx),
    );
  }
  // Every view a wheel or a drag asks for, held to the widest (clampedView); `reset` the whole.
  const held = (next: View) => clampedView(next, widestView, widest.spanM, widest.depthM, plotPx);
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
      const pointPx: Point = [event.clientX - box.left, event.clientY - box.top];
      setView((now) => pinchedSectionView(now, pointPx, pointPx, factor));
    };
    element.addEventListener("wheel", zoom, { passive: false });
    return () => element.removeEventListener("wheel", zoom);
  }, [setView]);

  // Fingers (a touch screen's): two pinch the view from where it stood as they landed (held as the
  // wheel's), one draws where `touch` grabs or draws everywhere (else the box's Zoom), else scrolls
  // the page; a hold `touch`'s.
  const touchScreen = useTouchScreen();
  const box = usePlotBox();
  const everywhere = touch ? touch.everywhere : box?.tool === "zoom";
  const pinchFrom = useRef<View | null>(null);
  const svgPx = (at: ClientPoint): Point => {
    const frame = svg.current!.getBoundingClientRect();
    return [at[0] - frame.left, at[1] - frame.top];
  };
  useTouchGestures(touchScreen ? svg : null, {
    tool: (at) => everywhere || (touch?.grabs(svgPx(at)) ?? false),
    // A grab drags at once (Section's pointer handlers): the page's scroll left out from its first move.
    atOnce: true,
    onHappening: (happening) => {
      if (happening.type === "pinchStart") pinchFrom.current = view;
      else if (happening.type === "pinch" && pinchFrom.current) {
        const { factor, fromMid, toMid } = pinchOf(happening.from, happening.to);
        setView(pinchedSectionView(pinchFrom.current, svgPx(fromMid), svgPx(toMid), factor));
      } else if (happening.type === "hold") touch?.onHold(svgPx(happening.at));
    },
  });
  const touchAction = !touchScreen ? undefined : everywhere ? "none" : "pan-y";

  const sx = (xM: number) => MARGIN_LEFT_PX + (xM - view.x0M) * view.xPxPerM;
  const sz = (depthM: number) => MARGIN_TOP_PX + (depthM - view.z0M) * view.zPxPerM;
  const worldM = (px: number, py: number): Point => [
    view.x0M + (px - MARGIN_LEFT_PX) / view.xPxPerM,
    view.z0M + (py - MARGIN_TOP_PX) / view.zPxPerM,
  ];
  const grid = sectionGrid(view, Math.max(plotPx[0], 0), Math.max(plotPx[1], 0));
  // The box on show, in metres: what a legend names is what it holds.
  const shownM: ShownM = {
    xM: [view.x0M, view.x0M + Math.max(plotPx[0], 0) / view.xPxPerM],
    depthM: [view.z0M, view.z0M + Math.max(plotPx[1], 0) / view.zPxPerM],
  };
  return { svg, frame, width, height, view, setView, reset, zoomTo, isWhole, trueScale, setTrueScale, sx, sz, worldM, grid, shownM, touchAction };
}

export type SectionView = ReturnType<typeof useSectionView>;

/** A zoom's box being dragged: from where it began to the pointer (px of the plot's svg). */
export interface ZoomBox {
  fromPx: Point;
  toPx: Point;
}

/** The section only looked at (Visualization's): a left drag does what its box's tool says (kit's
 * BoxTools), the pointer moving the view, the zoom drawing a box (`zoomBox`, SectionPlot's to draw)
 * the plot then shows; a middle or a Shift drag moves it too (kit/plotBox's dragKind). A touch
 * screen's finger (a touch laptop's acts as the mouse) reads where it lands, its reading kept as it
 * lifts (until a tap elsewhere: the browser's mouse leaving), and draws the box with the Zoom alone
 * (else the page scrolls); a second one (a pinch) drops the box. The point under the pointer
 * (`cursorM`, the world's; null off the plot), for the read-out, and the tool's cursor. */
export function useLooked(plot: SectionView) {
  const box = usePlotBox();
  const tool: Tool = box && box.tool !== "lasso" ? box.tool : "select";
  // A finger on a touch screen (a touch laptop's as main's mouse).
  const touchScreen = useTouchScreen();
  const byFinger = (event: ReactPointerEvent) => touchScreen && event.pointerType === "touch";
  const [drag, setDrag] = useState<({ kind: "pan"; view: View } | { kind: "box"; toPx: Point }) & { fromPx: Point } | null>(
    null,
  );
  const [cursorM, setCursorM] = useState<Point | null>(null);
  const at = (event: ReactPointerEvent<SVGSVGElement>): Point => {
    const frame = plot.svg.current!.getBoundingClientRect();
    return [event.clientX - frame.left, event.clientY - frame.top];
  };
  const handlers: SVGProps<SVGSVGElement> = {
    onPointerDown: (event: ReactPointerEvent<SVGSVGElement>) => {
      if (byFinger(event)) {
        if (!event.isPrimary) {
          setDrag(null);
          return;
        }
        setCursorM(plot.worldM(...at(event)));
        if (tool !== "zoom") return;
        plot.svg.current!.setPointerCapture(event.pointerId);
        setDrag({ kind: "box", fromPx: at(event), toPx: at(event) });
        return;
      }
      const kind = dragKind(event.button, event.shiftKey, "plot", tool);
      if (kind === null) return;
      plot.svg.current!.setPointerCapture(event.pointerId);
      if (kind === "pan") setDrag({ kind: "pan", fromPx: [event.clientX, event.clientY], view: plot.view });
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
    onPointerLeave: (event: ReactPointerEvent<SVGSVGElement>) => {
      if (!byFinger(event)) setCursorM(null);
    },
    onMouseLeave: () => setCursorM(null),
  };
  const cursor = drag?.kind === "pan" ? MOVING_CURSOR : TOOL_CURSORS[tool];
  return { handlers, cursorM, cursor, zoomBox: drag?.kind === "box" ? drag : null };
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

/** Where the pointer is on the section, as its plot reads it: its position along the profile and its
 * elevation, by the axes' names. */
export function placeReadout(pointM: Point): Readout {
  return [reading(AXES.position, metresNumber(pointM[0])), reading(AXES.elevation, metresNumber(-pointM[1]))];
}
