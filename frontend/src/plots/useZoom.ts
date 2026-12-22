import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import type { ClientPoint, Happening } from "../kit/fingers";
import { useTouchScreen } from "../kit/media";
import { dragKind, MOVING_CURSOR, TOOL_CURSORS, useBoxReset, useBoxScale, usePlotBox, type Tool } from "../kit/plotBox";
import { thousands } from "../kit/numbers";
import { pinchOf } from "./pinch";
import { useTouchGestures } from "./useTouchGestures";

// Zoom, shared by every plot. The wheel zooms in and out around the cursor
// (along one axis over its tick labels). A left drag on the plot does what its
// box's tools say (kit's BoxTools, on its head): with the pointer, the default,
// it moves the view (the plot's own click still selects); with the zoom, it draws
// a rectangle, and releasing it zooms both axes to it, or one axis for a drag that
// is nearly horizontal or vertical. Along an axis's tick labels, a left drag zooms
// that axis, whatever the tool. A drag of the middle button, or with Shift, moves
// the view whatever the tool (kit/plotBox's dragKind); the right button is the
// page's. Ctrl and the wheel change the plot's own scale,
// where it has one (a gather's traces, reset beside its normalization), the view
// kept. The box's "Reset zoom" goes back to its plots' full views (no
// double-click, on any plot). An x–z section (m along the profile and down) has
// its box's true scale switch: pressed, its whole is shown as many px a metre
// down as across, as large as it fits, and every zoom keeps it so (a box shown
// whole, an axis's strip zooming the other axis as much). The zoom is held in
// data units, so it survives a resize, and new data keeps it where it still
// fits. On a touch screen one finger scrolls the page past a plot, but where the
// zoom tool (or the plot's own, as the picking's lasso) draws; two fingers pinch
// and move the view (one axis over its strip); a finger held reads the plot.

/** [low, high], low < high, in data units. */
export type Range = readonly [number, number];

export interface View {
  x: Range;
  y: Range;
}

/** A plot area, in the drawing's own logical pixels (before any CSS scaling). */
export interface PlotRect {
  left: number;
  top: number;
  width: number;
  height: number;
  /** Height of the x-axis strip under the plot (its tick labels), where a
   * drag zooms x only. None when left out. */
  xAxis?: number;
  /** Width of the y-axis strip left of the plot, where a drag zooms y only. */
  yAxis?: number;
}

/** The rectangle or band being dragged, in CSS pixels from the drawing's
 * top-left corner. */
export interface SelectionBox {
  left: number;
  top: number;
  width: number;
  height: number;
}

/** One zoom for several plots of the same grid (a Vs section and its std):
 * zooming or resetting one does all. Made by useZoomLink. */
export interface ZoomLink {
  zoom: View | null;
  setZoom: (zoom: View | null) => void;
}

/** A drag under this many CSS pixels is a click, not a zoom. */
export const CLICK_PX = 5;

// In a plot, a drag whose short side is under this many CSS pixels is taken
// as nearly horizontal or vertical: it zooms along its long side only.
const THIN_PX = 10;

// Past a millionth of the full range there is nothing more to see.
const MIN_ZOOM_FRACTION = 1e-6;
// A tick at a range's end within this many steps is on it: a float's rounding, not a step.
export const TICK_MARGIN_IN_STEPS = 1e-9;
// A view's end within this fraction of its range is the grid's own end: a float's rounding.
const END_MARGIN_FRACTION = 1e-9;

// The wheel's zoom: a view scaled by exp(this x the wheel's pixels), about 20 %
// a notch.
export const WHEEL_RATE = 0.002;
// A scale Ctrl and the wheel gave (onScaleWheel's factors multiplied) within this fraction of 1
// is the plot's own: a float's rounding after the wheel's ups and downs.
export const SCALE_MARGIN_FRACTION = 1e-9;

/** Whether `gain`, a scale Ctrl and the wheel gave, is off the plot's own (1), beyond
 * SCALE_MARGIN_FRACTION. */
export const rescaled = (gain: number): boolean => Math.abs(gain - 1) > SCALE_MARGIN_FRACTION;
// A plot's own scale (a gather's traces, the waves' motion), by Ctrl and the wheel or − and +: kept
// within these.
const [MIN_GAIN, MAX_GAIN] = [0.05, 50];
/** `gain` scaled by `factor` (above 1 up), within the scale's bounds. */
export const scaledGain = (gain: number, factor: number): number => Math.min(MAX_GAIN, Math.max(MIN_GAIN, gain * factor));

/** Where a drag started: in a plot, or on one of its axis strips. */
type Region = "plot" | "x" | "y";
/** What a zoom zooms: both axes (a box, the wheel over the plot), or one (an axis's strip, a
 * thin drag). */
export type Axes = "xy" | "x" | "y";

interface Point {
  x: number;
  y: number;
}

/** A plot's own tool drawn by a finger (the picking's lasso), at the drawing's logical px: begun,
 * drawn, ended by the lift, or dropped as a second finger lands. */
export interface FingerTool {
  start: (pos: Point) => void;
  move: (pos: Point) => void;
  end: () => void;
  cancel: () => void;
}

interface Drag {
  el: Element;
  kind: "pan" | "zoom";
  plot: PlotRect;
  region: Region;
  start: Point;
  // What the drag is drawn over: the view when it started.
  view: View;
  extent: View;
  hold: (next: View, axes: Axes) => View | null;
  yDown: boolean;
  width: number;
  height: number;
  setZoom: (zoom: View | null) => void;
  onZoom?: () => void;
}

// Object.is, so a NaN range (no data) compares equal to itself.
function sameRange(a: Range, b: Range) {
  return Object.is(a[0], b[0]) && Object.is(a[1], b[1]);
}

function sameView(a: View, b: View) {
  return sameRange(a.x, b.x) && sameRange(a.y, b.y);
}

function clampRange(range: Range, full: Range): Range | null {
  const low = Math.max(range[0], full[0]);
  const high = Math.min(range[1], full[1]);
  return high > low ? [low, high] : null;
}

/** `zoom` within `full`: kept when inside, clamped when partly outside, null
 * (the full view) when they no longer overlap or it covers all of `full`. */
function clampView(zoom: View, full: View): View | null {
  const x = clampRange(zoom.x, full.x);
  const y = clampRange(zoom.y, full.y);
  if (!x || !y || (sameRange(x, full.x) && sameRange(y, full.y))) return null;
  return { x, y };
}

const clamp = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);

function regionAt(plots: PlotRect[], x: number, y: number): { plot: PlotRect; region: Region } | null {
  for (const plot of plots) {
    const { left, top, width, height } = plot;
    const withinX = x >= left && x <= left + width;
    const withinY = y >= top && y <= top + height;
    if (withinX && withinY) return { plot, region: "plot" };
    if (withinX && y > top + height && y <= top + height + (plot.xAxis ?? 0)) return { plot, region: "x" };
    if (withinY && x < left && x >= left - (plot.yAxis ?? 0)) return { plot, region: "y" };
  }
  return null;
}

/** What a drag `dragWidthPx` by `dragHeightPx` CSS pixels zooms, or null while it is a click. */
function dragAxes(region: Region, dragWidthPx: number, dragHeightPx: number): Axes | null {
  if (region !== "plot") return (region === "x" ? dragWidthPx : dragHeightPx) < CLICK_PX ? null : region;
  if (dragWidthPx < CLICK_PX && dragHeightPx < CLICK_PX) return null;
  if (dragWidthPx < THIN_PX || dragHeightPx < THIN_PX) return dragWidthPx >= dragHeightPx ? "x" : "y";
  return "xy";
}

/** Where `drag` is with the pointer or the finger at a point of the window (CSS px): the drawing's
 * logical px, a box's held within its plot (a pan follows anywhere); and the CSS px a logical px spans. */
function dragPoint(drag: Drag, clientX: number, clientY: number) {
  const { el, plot, width: widthPx, height: heightPx } = drag;
  const box = el.getBoundingClientRect();
  const x = ((clientX - box.left) / box.width) * widthPx;
  const y = ((clientY - box.top) / box.height) * heightPx;
  const cssPerPx = box.width / widthPx;
  return drag.kind === "pan"
    ? { x, y, cssPerPx }
    : { x: clamp(x, plot.left, plot.left + plot.width), y: clamp(y, plot.top, plot.top + plot.height), cssPerPx };
}
type DragPoint = ReturnType<typeof dragPoint>;

const axesAt = (drag: Drag, end: DragPoint) =>
  dragAxes(drag.region, Math.abs(end.x - drag.start.x) * end.cssPerPx, Math.abs(end.y - drag.start.y) * end.cssPerPx);

/** `drag` moved to `end`: a pan moves the view; a box's rectangle (null while still a click). */
function dragMoved(drag: Drag, end: DragPoint): SelectionBox | null {
  const axes = axesAt(drag, end);
  if (drag.kind === "pan") {
    if (axes) drag.setZoom(panTo(drag, end));
    return null;
  }
  return axes && selectionBox(drag.plot, drag.start, end, axes, end.cssPerPx);
}

/** `drag` released at `end`: a pan's move said, a box zoomed to. */
function dragReleased(drag: Drag, end: DragPoint) {
  const axes = axesAt(drag, end);
  if (drag.kind === "pan") {
    if (axes) drag.onZoom?.();
    return;
  }
  const next = axes && zoomTo(drag, end, axes);
  if (next) {
    drag.setZoom(next);
    drag.onZoom?.();
  }
}

/** The rectangle, or for one axis a band across the whole plot, in CSS pixels. */
function selectionBox(plot: PlotRect, start: Point, end: Point, axes: Axes, cssPerPx: number): SelectionBox {
  const [leftPx, rightPx] =
    axes === "y" ? [plot.left, plot.left + plot.width] : [Math.min(start.x, end.x), Math.max(start.x, end.x)];
  const [topPx, bottomPx] =
    axes === "x" ? [plot.top, plot.top + plot.height] : [Math.min(start.y, end.y), Math.max(start.y, end.y)];
  return { left: leftPx * cssPerPx, top: topPx * cssPerPx, width: (rightPx - leftPx) * cssPerPx, height: (bottomPx - topPx) * cssPerPx };
}

/** The view a released drag zooms to; null when there is nothing to zoom. */
function zoomTo(drag: Drag, end: Point, axes: Axes): View | null {
  const { plot, start, view, extent, yDown } = drag;
  const [viewMinX, viewMaxX] = view.x;
  const [viewMinY, viewMaxY] = view.y;
  const xAt = (px: number) => viewMinX + ((px - plot.left) / plot.width) * (viewMaxX - viewMinX);
  const yAt = (py: number) => {
    const t = (py - plot.top) / plot.height;
    return yDown ? viewMinY + t * (viewMaxY - viewMinY) : viewMaxY - t * (viewMaxY - viewMinY);
  };
  const sorted = (a: number, b: number): Range => (a < b ? [a, b] : [b, a]);
  const next: View = {
    x: axes === "y" ? view.x : sorted(xAt(start.x), xAt(end.x)),
    y: axes === "x" ? view.y : sorted(yAt(start.y), yAt(end.y)),
  };
  const tooSmall = (viewRange: Range, full: Range) => viewRange[1] - viewRange[0] < (full[1] - full[0]) * MIN_ZOOM_FRACTION;
  if (tooSmall(next.x, extent.x) || tooSmall(next.y, extent.y)) return null;
  return drag.hold(next, axes);
}

/** `range` moved by `shift` (data units), kept within `full` at the same width. */
function shifted(range: Range, shift: number, full: Range): Range {
  const width = range[1] - range[0];
  if (width >= full[1] - full[0]) return full;
  const start = clamp(range[0] + shift, full[0], full[1] - width);
  return [start, start + width];
}

/** The view a pan drag from `start` to `end` (logical pixels) moves to: the data follow the
 * mouse, along one axis from its strip. */
function panTo(drag: Drag, end: Point): View | null {
  const { plot, start, view, extent, yDown, region } = drag;
  const shiftX = ((end.x - start.x) / plot.width) * (view.x[1] - view.x[0]);
  const shiftY = ((end.y - start.y) / plot.height) * (view.y[1] - view.y[0]);
  const next: View = {
    x: region === "y" ? view.x : shifted(view.x, -shiftX, extent.x),
    y: region === "x" ? view.y : shifted(view.y, yDown ? -shiftY : shiftY, extent.y),
  };
  return drag.hold(next, "xy");
}

/** `range` scaled by `factor` about `at` (data units). */
function scaled(range: Range, at: number, factor: number): Range {
  return [at - (at - range[0]) * factor, at + (range[1] - at) * factor];
}

const span = (range: Range) => range[1] - range[0];

/** The view after a pinch over `plot`: the point under the fingers' middle at `fromPx` (the drawing's
 * logical px) brought under `toPx`, the view shrunk by `factor` — along x alone over the x axis's strip,
 * y alone over the y axis's. Not clamped. */
export function pinchedView(
  view: View,
  plot: PlotRect,
  region: Region,
  yDown: boolean,
  fromPx: { x: number; y: number },
  toPx: { x: number; y: number },
  factor: number,
): View {
  const across = (range: Range, from: number, to: number): Range => {
    const value = range[0] + from * span(range);
    const next = span(range) / factor;
    return [value - to * next, value - to * next + next];
  };
  const fraction = (px: number, start: number, length: number) => (px - start) / length;
  const x = across(view.x, fraction(fromPx.x, plot.left, plot.width), fraction(toPx.x, plot.left, plot.width));
  // y up: its fraction from the plot's foot.
  const yFrom = fraction(fromPx.y, plot.top, plot.height);
  const yTo = fraction(toPx.y, plot.top, plot.height);
  const y = yDown ? across(view.y, yFrom, yTo) : across(view.y, 1 - yFrom, 1 - yTo);
  return { x: region === "y" ? view.x : x, y: region === "x" ? view.y : y };
}

/** How much `view` of an x–z section stretches it down in `plot`: its px a metre down over its
 * px a metre across, 1 at true scale. */
export function verticalExaggeration(view: View, plot: PlotRect): number {
  return plot.height / span(view.y) / (plot.width / span(view.x));
}

/** An x–z section's whole (`extent`, m along and down) at true scale in `plot`: as many px a metre
 * down as across, as large as it fits, from its top left (the low end of y where `yDown`), the
 * room left beside or under it. */
export function trueScaleExtent(extent: View, plot: PlotRect, yDown: boolean): View {
  const metresPerPx = Math.max(span(extent.x) / plot.width, span(extent.y) / plot.height);
  const downM = metresPerPx * plot.height;
  return {
    x: [extent.x[0], extent.x[0] + metresPerPx * plot.width],
    y: yDown ? [extent.y[0], extent.y[0] + downM] : [extent.y[1] - downM, extent.y[1]],
  };
}

/** A zoom of an x–z section at true scale (`view` asked for, zooming `axes`) in `plot`: as many
 * px a metre down as across about its middle, a box shown whole, an axis's strip zooming the
 * other axis as much; moved within the `whole` (trueScaleExtent's) at its scale; null where it
 * takes the whole in. */
export function trueScaleView(view: View, axes: Axes, whole: View, plot: PlotRect): View | null {
  const metresPerPx =
    axes === "x"
      ? span(view.x) / plot.width
      : axes === "y"
        ? span(view.y) / plot.height
        : Math.max(span(view.x) / plot.width, span(view.y) / plot.height);
  const about = (range: Range, lengthM: number): Range => {
    const middle = (range[0] + range[1]) / 2;
    return [middle - lengthM / 2, middle + lengthM / 2];
  };
  return clampView(
    { x: shifted(about(view.x, metresPerPx * plot.width), 0, whole.x), y: shifted(about(view.y, metresPerPx * plot.height), 0, whole.y) },
    whole,
  );
}

/** Whether `view`'s ranges hold the point (`x`, `y`), to a float's rounding (END_MARGIN_FRACTION
 * of each). */
export function holds(view: View, x: number, y: number): boolean {
  const within = (value: number, range: Range) => {
    const marginLength = span(range) * END_MARGIN_FRACTION;
    return value >= range[0] - marginLength && value <= range[1] + marginLength;
  };
  return within(x, view.x) && within(y, view.y);
}

/** A zoom several plots share (pass it to each as `link`), back to the full
 * view when `resetKey` changes (another folder). */
export function useZoomLink(resetKey?: unknown): ZoomLink {
  const [zoom, setZoom] = useState<View | null>(null);
  const [seenKey, setSeenKey] = useState(resetKey);
  if (!Object.is(seenKey, resetKey)) {
    setSeenKey(resetKey);
    setZoom(null);
  }
  return { zoom, setZoom };
}

export function useZoom({
  extent,
  plots,
  width,
  height,
  yDown = false,
  resetKey,
  link,
  onZoom,
  tool: given,
  canvas,
  onScaleWheel,
  xzSection = false,
  onTouchPoint,
  fingerTool,
}: {
  /** The full view: the data's x and y ranges, as the plot maps them. */
  extent: View;
  /** Where a drag can start, in logical pixels, with the plot's axis strips.
   * Stacked panels sharing their axes pass one rect each; a drag stays in the
   * panel it started in. */
  plots: PlotRect[];
  /** The drawing's logical size, to turn mouse positions into logical pixels. */
  width: number;
  height: number;
  /** True when y grows downward (time, wavelength as a depth). */
  yDown?: boolean;
  /** A change resets the zoom (another quantity on an axis). */
  resetKey?: unknown;
  /** A zoom shared with other plots, instead of this plot's own. */
  link?: ZoomLink;
  /** Called after a drag or the wheel zooms or moves the view. */
  onZoom?: () => void;
  /** What a left drag does, when the plot chooses (the picking's image, beside its lasso);
   * else its box's tool, or outside any box, the pointer. */
  tool?: Tool;
  /** The drawing the wheel zooms over. */
  canvas?: RefObject<HTMLElement | null>;
  /** Ctrl and the wheel: the plot's own scale (a gather's traces) by this factor, the view
   * kept; without it, Ctrl and the wheel zoom as the wheel does. */
  onScaleWheel?: (factor: number) => void;
  /** Both axes in metres along the profile and down (an x–z section): the true scale's switch among
   * its box's tools. */
  xzSection?: boolean;
  /** A finger's hold and its slide (a touch screen's), at the drawing's logical px: what the plot reads
   * there, kept once it lifts; null once a finger lands elsewhere. */
  onTouchPoint?: (pos: Point | null) => void;
  /** The plot's own tool's drag by a finger over the plot (the picking's lasso), at logical px; the
   * axes' strips still zoom. */
  fingerTool?: FingerTool | null;
}) {
  const [ownZoom, setOwnZoom] = useState<View | null>(null);
  const zoom = link ? link.zoom : ownZoom;
  const setZoom = link ? link.setZoom : setOwnZoom;
  const [drag, setDrag] = useState<Drag | null>(null);
  const [selection, setSelection] = useState<SelectionBox | null>(null);
  const box = usePlotBox();
  const tool: Tool = given ?? (box && box.tool !== "lasso" ? box.tool : "select");

  // An x–z section at true scale (its box's switch): its whole as many px a metre down as across,
  // every view held so; another plot's whole its extent, every view clamped within it.
  const [trueScale, setTrueScale] = useState(false);
  const atTrueScale = xzSection && trueScale;
  const [plot] = plots;
  const whole = atTrueScale ? trueScaleExtent(extent, plot, yDown) : extent;
  const hold = (next: View, axes: Axes) => (atTrueScale ? trueScaleView(next, axes, whole, plot) : clampView(next, whole));

  // New data (the next position, a new model...) keeps the zoom where it
  // still lies within the data, clamps it where it doesn't, and resets it
  // once they no longer overlap. Adjusted during render, React's pattern for
  // state that follows a prop. A linked zoom belongs to several plots: each
  // shows it clamped to its own data, below.
  const [seen, setSeen] = useState({ extent, resetKey });
  if (!sameView(seen.extent, extent) || !Object.is(seen.resetKey, resetKey)) {
    setSeen({ extent, resetKey });
    if (!link) {
      setOwnZoom(ownZoom && Object.is(seen.resetKey, resetKey) ? hold(ownZoom, "xy") : null);
    }
  }

  const view = (zoom && hold(zoom, "xy")) ?? whole;
  const zoomed = view !== whole;

  // What the wheel reads, always the latest: it is handed over once.
  const latest = useRef({ view, whole, hold, plots, width, height, yDown, setZoom, onZoom, onScaleWheel });
  useEffect(() => {
    latest.current = { view, whole, hold, plots, width, height, yDown, setZoom, onZoom, onScaleWheel };
  });

  // While zoomed, the box's "Reset zoom" brings this plot back too.
  useBoxReset(zoomed, () => setZoom(null));
  // An x–z section's switch among its box's tools, its exaggeration as shown; a switch shows the
  // whole.
  const switchTrueScale = useCallback(
    (on: boolean) => {
      setTrueScale(on);
      setZoom(null);
    },
    [setZoom],
  );
  useBoxScale(
    xzSection ? { exaggeration: Number(verticalExaggeration(view, plot).toPrecision(2)), trueScale, setTrueScale: switchTrueScale } : null,
  );

  // While dragging, follow the mouse on the whole window: the rectangle
  // stops at the plot's edges, and a release anywhere ends the drag.
  useEffect(() => {
    if (!drag) return;
    const stop = () => {
      setDrag(null);
      setSelection(null);
    };
    const onMove = (ev: MouseEvent) => {
      // Released where no mouseup reached the page (another window).
      if (ev.buttons === 0) {
        stop();
        return;
      }
      setSelection(dragMoved(drag, dragPoint(drag, ev.clientX, ev.clientY)));
    };
    const onUp = (ev: MouseEvent) => {
      const end = dragPoint(drag, ev.clientX, ev.clientY);
      stop();
      dragReleased(drag, end);
    };
    const onKey = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") stop();
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      window.removeEventListener("keydown", onKey);
    };
  }, [drag]);

  function onMouseDown(e: React.MouseEvent<Element>) {
    const el = e.currentTarget;
    const box = el.getBoundingClientRect();
    const start = {
      x: ((e.clientX - box.left) / box.width) * width,
      y: ((e.clientY - box.top) / box.height) * height,
    };
    const hit = regionAt(plots, start.x, start.y);
    if (!hit) return;
    const kind = dragKind(e.button, e.shiftKey, hit.region, tool);
    if (kind === null) return;
    // No text selection while dragging across the page.
    e.preventDefault();
    setDrag({ el, kind, ...hit, start, view, extent: whole, hold, yDown, width, height, setZoom, onZoom });
  }

  /** The wheel at a plot: zooms in or out about the cursor, along one axis over its strip;
   * whether it did (the page then does not scroll). `el` is the drawing. */
  const onWheel = useCallback((ev: WheelEvent, el: Element): boolean => {
    const { view: current, whole: full, plots: rects, width: widthPx, height: heightPx, yDown: down } = latest.current;
    const box = el.getBoundingClientRect();
    const px = ((ev.clientX - box.left) / box.width) * widthPx;
    const py = ((ev.clientY - box.top) / box.height) * heightPx;
    const hit = regionAt(rects, px, py);
    if (!hit || ev.deltaY === 0) return false;
    const { plot, region } = hit;
    const pixels = ev.deltaY * (ev.deltaMode === 1 ? 16 : ev.deltaMode === 2 ? heightPx : 1);
    const factor = Math.exp(pixels * WHEEL_RATE);
    const scale = latest.current.onScaleWheel;
    if (ev.ctrlKey && scale) {
      scale(factor);
      return true;
    }
    const [viewMinX, viewMaxX] = current.x;
    const [viewMinY, viewMaxY] = current.y;
    const xAt = viewMinX + ((clamp(px, plot.left, plot.left + plot.width) - plot.left) / plot.width) * (viewMaxX - viewMinX);
    const t = (clamp(py, plot.top, plot.top + plot.height) - plot.top) / plot.height;
    const yAt = down ? viewMinY + t * (viewMaxY - viewMinY) : viewMaxY - t * (viewMaxY - viewMinY);
    const next: View = {
      x: region === "y" ? current.x : scaled(current.x, xAt, factor),
      y: region === "x" ? current.y : scaled(current.y, yAt, factor),
    };
    const tooSmall = (viewRange: Range, whole: Range) => viewRange[1] - viewRange[0] < (whole[1] - whole[0]) * MIN_ZOOM_FRACTION;
    if (tooSmall(next.x, full.x) || tooSmall(next.y, full.y)) return true;
    latest.current.setZoom(latest.current.hold(next, region === "plot" ? "xy" : region));
    latest.current.onZoom?.();
    return true;
  }, []);

  // Listened to by hand: React's wheel listeners are passive, they cannot keep the page from
  // scrolling while the wheel zooms.
  useEffect(() => {
    const el = canvas?.current;
    if (!el) return;
    const listener = (ev: WheelEvent) => {
      if (onWheel(ev, el)) ev.preventDefault();
    };
    el.addEventListener("wheel", listener, { passive: false });
    return () => el.removeEventListener("wheel", listener);
  }, [canvas, onWheel]);

  // Fingers (a touch screen's): two pinch and move the view from where it stood as they landed,
  // about the plot or the axis's strip their middle was over; one draws the zoom tool's box (an axis
  // strip's band whatever the tool) or the plot's own tool's line, dropped if a second lands, else
  // scrolls the page; a hold reads.
  const touchScreen = useTouchScreen();
  const fingerDrag = useRef<{ drag: Drag; end: DragPoint } | null>(null);
  const fingerDrawing = useRef(false);
  const pinch = useRef<{ view: View; hit?: { plot: PlotRect; region: Region } | null; moved: boolean } | null>(null);
  const logicalAt = (el: Element, [clientX, clientY]: ClientPoint): Point => {
    const box = el.getBoundingClientRect();
    return { x: ((clientX - box.left) / box.width) * width, y: ((clientY - box.top) / box.height) * height };
  };
  const drawsAt = (at: ClientPoint) => {
    const el = canvas?.current;
    if (!el || (tool !== "zoom" && !fingerTool)) return false;
    const pos = logicalAt(el, at);
    return regionAt(plots, pos.x, pos.y) !== null;
  };
  function fingers(happening: Happening) {
    const el = canvas?.current;
    if (!el) return;
    switch (happening.type) {
      case "hold":
      case "holdMove":
        onTouchPoint?.(logicalAt(el, happening.at));
        return;
      case "dragStart": {
        const start = logicalAt(el, happening.at);
        const hit = regionAt(plots, start.x, start.y);
        if (!hit) return;
        if (fingerTool && hit.region === "plot") {
          fingerDrawing.current = true;
          fingerTool.start(start);
          return;
        }
        const drag: Drag = { el, kind: "zoom", ...hit, start, view, extent: whole, hold, yDown, width, height, setZoom, onZoom };
        fingerDrag.current = { drag, end: dragPoint(drag, ...happening.at) };
        return;
      }
      case "dragMove": {
        if (fingerDrawing.current) {
          fingerTool?.move(logicalAt(el, happening.at));
          return;
        }
        const dragged = fingerDrag.current;
        if (!dragged) return;
        dragged.end = dragPoint(dragged.drag, ...happening.at);
        setSelection(dragMoved(dragged.drag, dragged.end));
        return;
      }
      case "dragEnd": {
        if (fingerDrawing.current) {
          fingerDrawing.current = false;
          fingerTool?.end();
          return;
        }
        const dragged = fingerDrag.current;
        fingerDrag.current = null;
        setSelection(null);
        if (dragged) dragReleased(dragged.drag, dragged.end);
        return;
      }
      case "dragCancel":
        if (fingerDrawing.current) {
          fingerDrawing.current = false;
          fingerTool?.cancel();
          return;
        }
        fingerDrag.current = null;
        setSelection(null);
        return;
      case "pinchStart":
        pinch.current = { view, moved: false };
        return;
      case "pinch": {
        const pinched = pinch.current;
        if (!pinched) return;
        const { factor, fromMid, toMid } = pinchOf(happening.from, happening.to);
        const [fromPx, toPx] = [logicalAt(el, fromMid), logicalAt(el, toMid)];
        if (pinched.hit === undefined) pinched.hit = regionAt(plots, fromPx.x, fromPx.y);
        if (!pinched.hit) return;
        const { plot: under, region } = pinched.hit;
        const next = pinchedView(pinched.view, under, region, yDown, fromPx, toPx, factor);
        const tooSmall = (viewRange: Range, full: Range) => span(viewRange) < span(full) * MIN_ZOOM_FRACTION;
        if (tooSmall(next.x, whole.x) || tooSmall(next.y, whole.y)) return;
        // Within the whole, as wide as pinched.
        setZoom(hold({ x: shifted(next.x, 0, whole.x), y: shifted(next.y, 0, whole.y) }, region === "plot" ? "xy" : region));
        pinched.moved = true;
        return;
      }
      case "pinchEnd":
        if (pinch.current?.moved) onZoom?.();
        pinch.current = null;
        return;
      case "holdEnd":
        return;
    }
  }
  useTouchGestures(touchScreen ? (canvas ?? null) : null, { tool: drawsAt, onHappening: fingers, onElsewhere: () => onTouchPoint?.(null) });

  /** The axis strip at a hover position (logical pixels), whose drag zooms it; null off them. */
  function axisAt(pos: Point | null): "x" | "y" | null {
    const region = pos ? regionAt(plots, pos.x, pos.y)?.region : undefined;
    return region === "x" || region === "y" ? region : null;
  }

  /** The cursor at a hover position (logical pixels): its tool's on a plot (kit/plotBox's, as
   * every plot's), a resize arrow on an axis strip, and the drag's all along a drag. */
  function cursorAt(pos: Point | null): string | undefined {
    const region = drag?.region ?? (pos ? regionAt(plots, pos.x, pos.y)?.region : undefined);
    if (!region) return undefined;
    if (drag?.kind === "pan") return MOVING_CURSOR;
    if (region === "x") return "ew-resize";
    if (region === "y") return "ns-resize";
    return TOOL_CURSORS[tool];
  }

  return {
    /** What the plot shows: the zoom, or the full extent. */
    view,
    /** The rectangle or band being dragged, for ZoomSelection. */
    selection,
    onMouseDown,
    axisAt,
    cursorAt,
    /** The drawing's touch-action on a touch screen: none while a finger draws there (the zoom tool, the
     * plot's own), else a finger scrolls the page up and down; undefined elsewhere (the plot's own). */
    touchAction: !touchScreen ? undefined : tool === "zoom" || fingerTool ? ("none" as const) : ("pan-y" as const),
  };
}

/** The cells [first, end) of a regular grid that a view [`viewStart`, `viewEnd`] shows: `cellCount`
 * cells whose edges run linearly from `axisStart` (edge 0) to `axisEnd` (edge `cellCount`), in either
 * direction. Clamped to the grid. */
export function visibleCells(cellCount: number, axisStart: number, axisEnd: number, viewStart: number, viewEnd: number): [number, number] {
  const startCell = ((viewStart - axisStart) / (axisEnd - axisStart)) * cellCount;
  const endCell = ((viewEnd - axisStart) / (axisEnd - axisStart)) * cellCount;
  return [Math.max(0, Math.floor(Math.min(startCell, endCell))), Math.min(cellCount, Math.ceil(Math.max(startCell, endCell)))];
}

/** The columns [first, end) that a view [`viewStart`, `viewEnd`] shows, of a grid whose
 * ascending cell edges (one more than its columns) are `edges`. */
export function visibleColumns(edges: number[], viewStart: number, viewEnd: number): [number, number] {
  let first = 0;
  while (first < edges.length - 1 && edges[first + 1] < viewStart) first++;
  let end = edges.length - 1;
  while (end > first && edges[end - 1] > viewEnd) end--;
  return [first, end];
}

/** Min and max of `grid[i][j]` over columns [`firstColumn`, `endColumn`) and entries [`firstEntry`, `endEntry`),
 * nulls skipped; null when there is no value. A colour scale fitted to what
 * a zoom shows, or with the full ranges, to all the data. */
export function valueRange(
  grid: (number | null)[][],
  firstColumn: number,
  endColumn: number,
  firstEntry: number,
  endEntry: number,
): [number, number] | null {
  let lowest = Infinity;
  let highest = -Infinity;
  for (let i = firstColumn; i < endColumn; i++) {
    const column = grid[i];
    if (!column) continue;
    for (let j = firstEntry; j < endEntry; j++) {
      const value = column[j];
      if (value == null) continue;
      if (value < lowest) lowest = value;
      if (value > highest) highest = value;
    }
  }
  return lowest <= highest ? [lowest, highest] : null;
}

/** The step of round ticks over [`low`, `high`], about `count` of them: 1, 2 or 5 times a power
 * of ten; null where the range or the count gives none. */
export function niceStep(low: number, high: number, count: number): number | null {
  const raw = (high - low) / count;
  if (!(raw > 0) || !Number.isFinite(raw)) return null;
  const power = 10 ** Math.floor(Math.log10(raw));
  const mantissa = raw / power;
  return (mantissa < 1.5 ? 1 : mantissa < 3.5 ? 2 : mantissa < 7.5 ? 5 : 10) * power;
}

/** Round ticks over [`low`, `high`], about `count` of them, `niceStep` apart, an end within
 * TICK_MARGIN_IN_STEPS of a step on it. */
export function niceTicks(low: number, high: number, count: number): number[] {
  const step = niceStep(low, high, count);
  if (step === null) return [low];
  const ticks: number[] = [];
  for (let t = Math.ceil(low / step - TICK_MARGIN_IN_STEPS) * step; t <= high + step * TICK_MARGIN_IN_STEPS; t += step)
    ticks.push(+t.toFixed(9));
  return ticks;
}

/** About one tick every this many px along an axis, every plot's: across (its values written
 * side by side) and up (one above another). */
export const TICK_SPACING_PX = { across: 80, up: 44 } as const;

/** An axis's ticks, every plot's one rule: round values over [`low`, `high`] (niceTicks'), about
 * one every TICK_SPACING_PX of its `lengthPx` in its `direction`, `step` apart (null where the
 * view has no range), each written by `label` with the decimals that keep them apart and its
 * thousands as the pages write them. Along an axis of `wholeNumbers`, a step of 1 at least. */
export function axisTicks(low: number, high: number, lengthPx: number, direction: keyof typeof TICK_SPACING_PX, wholeNumbers = false) {
  const spaced = Math.max(lengthPx / TICK_SPACING_PX[direction], 1);
  // Whole numbers: no more ticks than numbers in the view.
  const count = wholeNumbers ? Math.min(spaced, high - low) : spaced;
  const step = niceStep(low, high, count);
  // A tick at zero written 0, never -0.
  const values = niceTicks(low, high, count).map((value) => (value === 0 ? 0 : value));
  const decimals = tickDecimals(step ?? 1);
  return { values, step, label: (value: number) => thousands((value === 0 ? 0 : value).toFixed(decimals)) };
}

/** Decimals that keep ticks `step` apart distinct in their labels, and at least `min`. */
export function tickDecimals(step: number, min = 0): number {
  if (!(step > 0) || !Number.isFinite(step)) return min;
  return Math.min(8, Math.max(min, Math.ceil(-Math.log10(step) - TICK_MARGIN_IN_STEPS)));
}
