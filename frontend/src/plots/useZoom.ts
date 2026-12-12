import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { MOVING_CURSOR, TOOL_CURSORS, useBoxReset, useBoxScale, usePlotBox, type Tool } from "../kit/plotBox";

// Zoom, shared by every plot. The wheel zooms in and out around the cursor
// (along one axis over its tick labels). A drag on the plot does what its
// box's tools say (kit's BoxTools, on its head): with the pointer, the default,
// nothing (the plot's own click selects); with the hand, it moves the view; with
// the zoom, it draws a rectangle, and releasing it zooms both axes to it, or one
// axis for a drag that is nearly horizontal or vertical. Along an axis's tick
// labels, a drag zooms that axis, whatever the tool. Shift+drag, or a drag of the
// middle button, always moves. Ctrl and the wheel change the plot's own scale,
// where it has one (a gather's traces, reset beside its normalization), the view
// kept. The box's "Reset zoom" goes back to its plots' full views (no
// double-click, on any plot). An x–z section (m along the line and down) has
// its box's true scale switch: pressed, its whole is shown as many px a metre
// down as across, as large as it fits, and every zoom keeps it so (a box shown
// whole, an axis's strip zooming the other axis as much). The zoom is held in
// data units, so it survives a resize, and new data keeps it where it still
// fits.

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

/** Where a drag started: in a plot, or on one of its axis strips. */
type Region = "plot" | "x" | "y";
/** What a zoom zooms: both axes (a box, the wheel over the plot), or one (an axis's strip, a
 * thin drag). */
export type Axes = "xy" | "x" | "y";

interface Point {
  x: number;
  y: number;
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
  /** What a drag does, when the plot chooses (the picking's image, beside its lasso); else
   * its box's tool, or outside any box, the hand. */
  tool?: Tool;
  /** The drawing the wheel zooms over. */
  canvas?: RefObject<HTMLElement | null>;
  /** Ctrl and the wheel: the plot's own scale (a gather's traces) by this factor, the view
   * kept; without it, Ctrl and the wheel zoom as the wheel does. */
  onScaleWheel?: (factor: number) => void;
  /** Both axes in metres along the line and down (an x–z section): the true scale's switch among
   * its box's tools. */
  xzSection?: boolean;
}) {
  const [ownZoom, setOwnZoom] = useState<View | null>(null);
  const zoom = link ? link.zoom : ownZoom;
  const setZoom = link ? link.setZoom : setOwnZoom;
  const [drag, setDrag] = useState<Drag | null>(null);
  const [selection, setSelection] = useState<SelectionBox | null>(null);
  const box = usePlotBox();
  const tool: Tool = given ?? (box ? (box.tool === "lasso" ? "select" : box.tool) : "pan");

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
    const { el, plot, region, start, width: widthPx, height: heightPx } = drag;

    const at = (ev: MouseEvent) => {
      const box = el.getBoundingClientRect();
      const x = ((ev.clientX - box.left) / box.width) * widthPx;
      const y = ((ev.clientY - box.top) / box.height) * heightPx;
      // A zoom box stops at the plot's edges; a pan follows the mouse anywhere.
      return drag.kind === "pan"
        ? { x, y, cssPerPx: box.width / widthPx }
        : {
            x: clamp(x, plot.left, plot.left + plot.width),
            y: clamp(y, plot.top, plot.top + plot.height),
            cssPerPx: box.width / widthPx,
          };
    };
    const axesTo = (end: { x: number; y: number; cssPerPx: number }) =>
      dragAxes(
        region,
        Math.abs(end.x - start.x) * end.cssPerPx,
        Math.abs(end.y - start.y) * end.cssPerPx,
      );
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
      const end = at(ev);
      if (drag.kind === "pan") {
        if (axesTo(end)) drag.setZoom(panTo(drag, end));
        return;
      }
      const axes = axesTo(end);
      setSelection(axes && selectionBox(plot, start, end, axes, end.cssPerPx));
    };
    const onUp = (ev: MouseEvent) => {
      const end = at(ev);
      stop();
      const axes = axesTo(end);
      if (drag.kind === "pan") {
        if (axes) drag.onZoom?.();
        return;
      }
      const next = axes && zoomTo(drag, end, axes);
      if (next) {
        drag.setZoom(next);
        drag.onZoom?.();
      }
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
    if (e.button !== 0 && e.button !== 1) return;
    const el = e.currentTarget;
    const box = el.getBoundingClientRect();
    const start = {
      x: ((e.clientX - box.left) / box.width) * width,
      y: ((e.clientY - box.top) / box.height) * height,
    };
    const hit = regionAt(plots, start.x, start.y);
    if (!hit) return;
    // Along an axis's tick labels, a zoom of that axis whatever the tool; Shift or the middle
    // button always moves; the pointer drags nothing.
    const kind = e.shiftKey || e.button === 1 ? "pan" : hit.region !== "plot" ? "zoom" : tool;
    if (kind === "select") return;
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

/** `count` + 1 evenly spaced ticks from `low` to `high`, both ends included. */
export function evenTicks(low: number, high: number, count: number): number[] {
  return Array.from({ length: count + 1 }, (_, i) => low + (i / count) * (high - low));
}

/** Decimals that keep ticks `step` apart distinct in their labels, and at least `min`. */
export function tickDecimals(step: number, min = 0): number {
  if (!(step > 0) || !Number.isFinite(step)) return min;
  return Math.min(8, Math.max(min, Math.ceil(-Math.log10(step) - TICK_MARGIN_IN_STEPS)));
}

/** Indices of up to `max` + 1 values of an ascending grid inside [`low`, `high`],
 * evenly spread, both ends of that stretch included. Empty when none is inside. */
export function gridTickIndices(grid: number[], low: number, high: number, max: number): number[] {
  // The full view's ends are the grid's own ends, give or take rounding.
  const eps = (high - low) * END_MARGIN_FRACTION;
  let first = -1;
  let last = -1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] >= low - eps && grid[i] <= high + eps) {
      if (first < 0) first = i;
      last = i;
    }
  }
  if (first < 0) return [];
  const count = Math.min(max, last - first);
  if (count === 0) return [first];
  return Array.from({ length: count + 1 }, (_, i) => first + Math.round((i / count) * (last - first)));
}

/** A section's position-axis ticks: at the grid positions on show, as in the
 * full view (up to 9, one decimal), or at even steps once a zoom shows fewer
 * than two of them. */
export function positionTicks(positionsM: number[], minPositionM: number, maxPositionM: number): { positionM: number; label: string }[] {
  const tickIndices = gridTickIndices(positionsM, minPositionM, maxPositionM, 8);
  if (tickIndices.length >= 2 || tickIndices.length === positionsM.length) {
    return tickIndices.map((k) => ({ positionM: positionsM[k], label: positionsM[k].toFixed(1) }));
  }
  const decimals = tickDecimals((maxPositionM - minPositionM) / 6, 1);
  return evenTicks(minPositionM, maxPositionM, 6).map((positionM) => ({ positionM, label: positionM.toFixed(decimals) }));
}
