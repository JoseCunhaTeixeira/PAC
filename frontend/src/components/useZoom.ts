import { useCallback, useEffect, useRef, useState, type RefObject } from "react";
import { usePlotBox } from "./plotBox";

// Zoom, shared by every plot. The wheel zooms in and out around the cursor
// (along one axis over its tick labels). A drag on the plot does what its
// box's tools say (kit's BoxTools, on its head): with the hand, the default,
// it moves the view; with the zoom, it draws a rectangle, as Plotly does, and
// releasing it zooms both axes to it, or one axis for a drag that is nearly
// horizontal or vertical. Along an axis's tick labels, a drag zooms that axis,
// whatever the tool. Shift+drag always moves. Ctrl and the wheel change the plot's own scale,
// where it has one (a gather's traces, reset beside its normalization), the view kept. The
// box's "Reset zoom" goes back
// to its plots' full views (no double-click, on any plot). The zoom is held in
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

// The wheel's zoom: a view scaled by exp(this x the wheel's pixels), about 20 %
// a notch.
const WHEEL_RATE = 0.002;

/** Where a drag started: in a plot, or on one of its axis strips. */
type Region = "plot" | "x" | "y";
/** What a drag zooms. */
type Axes = "xy" | "x" | "y";
/** What a drag does: draw a zoom box, or move the view (the hand tool). */
export type Tool = "zoom" | "pan";

interface Point {
  x: number;
  y: number;
}

interface Drag {
  el: Element;
  kind: Tool;
  plot: PlotRect;
  region: Region;
  start: Point;
  // What the drag is drawn over: the view when it started.
  view: View;
  extent: View;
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
  const lo = Math.max(range[0], full[0]);
  const hi = Math.min(range[1], full[1]);
  return hi > lo ? [lo, hi] : null;
}

/** `zoom` within `full`: kept when inside, clamped when partly outside, null
 * (the full view) when they no longer overlap or it covers all of `full`. */
function clampView(zoom: View, full: View): View | null {
  const x = clampRange(zoom.x, full.x);
  const y = clampRange(zoom.y, full.y);
  if (!x || !y || (sameRange(x, full.x) && sameRange(y, full.y))) return null;
  return { x, y };
}

const clamp = (value: number, lo: number, hi: number) => Math.min(Math.max(value, lo), hi);

function regionAt(plots: PlotRect[], x: number, y: number): { plot: PlotRect; region: Region } | null {
  for (const plot of plots) {
    const { left, top, width, height } = plot;
    const inX = x >= left && x <= left + width;
    const inY = y >= top && y <= top + height;
    if (inX && inY) return { plot, region: "plot" };
    if (inX && y > top + height && y <= top + height + (plot.xAxis ?? 0)) return { plot, region: "x" };
    if (inY && x < left && x >= left - (plot.yAxis ?? 0)) return { plot, region: "y" };
  }
  return null;
}

/** What a drag `sx` by `sy` CSS pixels zooms, or null while it is a click. */
function dragAxes(region: Region, sx: number, sy: number): Axes | null {
  if (region !== "plot") return (region === "x" ? sx : sy) < CLICK_PX ? null : region;
  if (sx < CLICK_PX && sy < CLICK_PX) return null;
  if (sx < THIN_PX || sy < THIN_PX) return sx >= sy ? "x" : "y";
  return "xy";
}

/** The rectangle, or for one axis a band across the whole plot, in CSS pixels. */
function selectionBox(plot: PlotRect, start: Point, end: Point, axes: Axes, cssPerPx: number): SelectionBox {
  const [x0, x1] =
    axes === "y" ? [plot.left, plot.left + plot.width] : [Math.min(start.x, end.x), Math.max(start.x, end.x)];
  const [y0, y1] =
    axes === "x" ? [plot.top, plot.top + plot.height] : [Math.min(start.y, end.y), Math.max(start.y, end.y)];
  return { left: x0 * cssPerPx, top: y0 * cssPerPx, width: (x1 - x0) * cssPerPx, height: (y1 - y0) * cssPerPx };
}

/** The view a released drag zooms to; null when there is nothing to zoom. */
function zoomTo(drag: Drag, end: Point, axes: Axes): View | null {
  const { plot, start, view, extent, yDown } = drag;
  const [vx0, vx1] = view.x;
  const [vy0, vy1] = view.y;
  const xAt = (px: number) => vx0 + ((px - plot.left) / plot.width) * (vx1 - vx0);
  const yAt = (py: number) => {
    const t = (py - plot.top) / plot.height;
    return yDown ? vy0 + t * (vy1 - vy0) : vy1 - t * (vy1 - vy0);
  };
  const sorted = (a: number, b: number): Range => (a < b ? [a, b] : [b, a]);
  const next: View = {
    x: axes === "y" ? view.x : sorted(xAt(start.x), xAt(end.x)),
    y: axes === "x" ? view.y : sorted(yAt(start.y), yAt(end.y)),
  };
  const tooSmall = (r: Range, full: Range) => r[1] - r[0] < (full[1] - full[0]) * MIN_ZOOM_FRACTION;
  if (tooSmall(next.x, extent.x) || tooSmall(next.y, extent.y)) return null;
  return clampView(next, extent);
}

/** `range` moved by `by` (data units), kept within `full` at the same width. */
function shifted(range: Range, by: number, full: Range): Range {
  const width = range[1] - range[0];
  if (width >= full[1] - full[0]) return full;
  const lo = clamp(range[0] + by, full[0], full[1] - width);
  return [lo, lo + width];
}

/** The view a pan drag from `start` to `end` (logical pixels) moves to: the data follow the
 * mouse, along one axis from its strip. */
function panTo(drag: Drag, end: Point): View | null {
  const { plot, start, view, extent, yDown, region } = drag;
  const dx = ((end.x - start.x) / plot.width) * (view.x[1] - view.x[0]);
  const dy = ((end.y - start.y) / plot.height) * (view.y[1] - view.y[0]);
  const next: View = {
    x: region === "y" ? view.x : shifted(view.x, -dx, extent.x),
    y: region === "x" ? view.y : shifted(view.y, yDown ? -dy : dy, extent.y),
  };
  return clampView(next, extent);
}

/** `range` scaled by `factor` about `at` (data units). */
function scaled(range: Range, at: number, factor: number): Range {
  return [at - (at - range[0]) * factor, at + (range[1] - at) * factor];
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
}) {
  const [ownZoom, setOwnZoom] = useState<View | null>(null);
  const zoom = link ? link.zoom : ownZoom;
  const setZoom = link ? link.setZoom : setOwnZoom;
  const [drag, setDrag] = useState<Drag | null>(null);
  const [selection, setSelection] = useState<SelectionBox | null>(null);
  const box = usePlotBox();
  const tool: Tool = given ?? (box?.tool === "zoom" ? "zoom" : "pan");

  // New data (the next position, a new model...) keeps the zoom where it
  // still lies within the data, clamps it where it doesn't, and resets it
  // once they no longer overlap. Adjusted during render, React's pattern for
  // state that follows a prop. A linked zoom belongs to several plots: each
  // shows it clamped to its own data, below.
  const [seen, setSeen] = useState({ extent, resetKey });
  if (!sameView(seen.extent, extent) || !Object.is(seen.resetKey, resetKey)) {
    setSeen({ extent, resetKey });
    if (!link) {
      setOwnZoom(ownZoom && Object.is(seen.resetKey, resetKey) ? clampView(ownZoom, extent) : null);
    }
  }

  const view = (zoom && clampView(zoom, extent)) ?? extent;
  const zoomed = view !== extent;

  // What the wheel and the box's reset read, always the latest: they are handed over once.
  const latest = useRef({ view, extent, plots, width, height, yDown, setZoom, onZoom, onScaleWheel });
  useEffect(() => {
    latest.current = { view, extent, plots, width, height, yDown, setZoom, onZoom, onScaleWheel };
  });

  // While zoomed, the box's "Reset zoom" brings this plot back too.
  const add = box?.add;
  useEffect(() => {
    if (!add || !zoomed) return;
    return add(() => latest.current.setZoom(null));
  }, [add, zoomed]);

  // While dragging, follow the mouse on the whole window: the rectangle
  // stops at the plot's edges, and a release anywhere ends the drag.
  useEffect(() => {
    if (!drag) return;
    const { el, plot, region, start, width: w, height: h } = drag;

    const at = (ev: MouseEvent) => {
      const box = el.getBoundingClientRect();
      const x = ((ev.clientX - box.left) / box.width) * w;
      const y = ((ev.clientY - box.top) / box.height) * h;
      // A zoom box stops at the plot's edges; a pan follows the mouse anywhere.
      return drag.kind === "pan"
        ? { x, y, cssPerPx: box.width / w }
        : {
            x: clamp(x, plot.left, plot.left + plot.width),
            y: clamp(y, plot.top, plot.top + plot.height),
            cssPerPx: box.width / w,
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
    if (e.button !== 0) return;
    const el = e.currentTarget;
    const box = el.getBoundingClientRect();
    const start = {
      x: ((e.clientX - box.left) / box.width) * width,
      y: ((e.clientY - box.top) / box.height) * height,
    };
    const hit = regionAt(plots, start.x, start.y);
    if (!hit) return;
    // No text selection while dragging across the page.
    e.preventDefault();
    // Along an axis's tick labels, a zoom of that axis whatever the tool; Shift always moves.
    const kind: Tool = e.shiftKey ? "pan" : hit.region !== "plot" ? "zoom" : tool;
    setDrag({ el, kind, ...hit, start, view, extent, yDown, width, height, setZoom, onZoom });
  }

  /** The wheel at a plot: zooms in or out about the cursor, along one axis over its strip;
   * whether it did (the page then does not scroll). `el` is the drawing. */
  const onWheel = useCallback((ev: WheelEvent, el: Element): boolean => {
    const { view: current, extent: full, plots: rects, width: w, height: h, yDown: down } = latest.current;
    const box = el.getBoundingClientRect();
    const px = ((ev.clientX - box.left) / box.width) * w;
    const py = ((ev.clientY - box.top) / box.height) * h;
    const hit = regionAt(rects, px, py);
    if (!hit || ev.deltaY === 0) return false;
    const { plot, region } = hit;
    const pixels = ev.deltaY * (ev.deltaMode === 1 ? 16 : ev.deltaMode === 2 ? h : 1);
    const factor = Math.exp(pixels * WHEEL_RATE);
    const scale = latest.current.onScaleWheel;
    if (ev.ctrlKey && scale) {
      scale(factor);
      return true;
    }
    const [x0, x1] = current.x;
    const [y0, y1] = current.y;
    const xAt = x0 + ((clamp(px, plot.left, plot.left + plot.width) - plot.left) / plot.width) * (x1 - x0);
    const t = (clamp(py, plot.top, plot.top + plot.height) - plot.top) / plot.height;
    const yAt = down ? y0 + t * (y1 - y0) : y1 - t * (y1 - y0);
    const next: View = {
      x: region === "y" ? current.x : scaled(current.x, xAt, factor),
      y: region === "x" ? current.y : scaled(current.y, yAt, factor),
    };
    const tooSmall = (r: Range, whole: Range) => r[1] - r[0] < (whole[1] - whole[0]) * MIN_ZOOM_FRACTION;
    if (tooSmall(next.x, full.x) || tooSmall(next.y, full.y)) return true;
    latest.current.setZoom(clampView(next, full));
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

  /** The cursor at a hover position (logical pixels): a hand or a crosshair on
   * a plot, as its tool, a resize arrow on an axis strip, and the drag's all
   * along a drag. */
  function cursorAt(pos: Point | null): string | undefined {
    const region = drag?.region ?? (pos ? regionAt(plots, pos.x, pos.y)?.region : undefined);
    if (!region) return undefined;
    if (drag?.kind === "pan") return "grabbing";
    if (region === "x") return "ew-resize";
    if (region === "y") return "ns-resize";
    return tool === "pan" ? "grab" : "crosshair";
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

/** The cells [first, end) of a regular grid that a view [lo, hi] shows: `n`
 * cells whose edges run linearly from `a` (edge 0) to `b` (edge n), in either
 * direction. Clamped to the grid. */
export function visibleCells(n: number, a: number, b: number, lo: number, hi: number): [number, number] {
  const ka = ((lo - a) / (b - a)) * n;
  const kb = ((hi - a) / (b - a)) * n;
  return [Math.max(0, Math.floor(Math.min(ka, kb))), Math.min(n, Math.ceil(Math.max(ka, kb)))];
}

/** The columns [first, end) that a view [lo, hi] shows, of a grid whose
 * ascending cell edges (one more than its columns) are `edges`. */
export function visibleColumns(edges: number[], lo: number, hi: number): [number, number] {
  let first = 0;
  while (first < edges.length - 1 && edges[first + 1] < lo) first++;
  let end = edges.length - 1;
  while (end > first && edges[end - 1] > hi) end--;
  return [first, end];
}

/** Min and max of `grid[i][j]` over columns [i0, i1) and entries [j0, j1),
 * nulls skipped; null when there is no value. A colour scale fitted to what
 * a zoom shows, or with the full ranges, to all the data. */
export function valueRange(
  grid: (number | null)[][],
  i0: number,
  i1: number,
  j0: number,
  j1: number,
): [number, number] | null {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = i0; i < i1; i++) {
    const column = grid[i];
    if (!column) continue;
    for (let j = j0; j < j1; j++) {
      const value = column[j];
      if (value == null) continue;
      if (value < lo) lo = value;
      if (value > hi) hi = value;
    }
  }
  return lo <= hi ? [lo, hi] : null;
}

/** `n` + 1 evenly spaced ticks from `lo` to `hi`, both ends included. */
/** Round ticks over [lo, hi], about `count` of them, each step 1, 2 or 5 times a power of ten. */
export function niceTicks(lo: number, hi: number, count: number): number[] {
  const raw = (hi - lo) / count;
  if (!(raw > 0)) return [lo];
  const power = 10 ** Math.floor(Math.log10(raw));
  const m = raw / power;
  const step = (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * power;
  const ticks: number[] = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) ticks.push(+t.toFixed(9));
  return ticks;
}

export function evenTicks(lo: number, hi: number, n: number): number[] {
  return Array.from({ length: n + 1 }, (_, i) => lo + (i / n) * (hi - lo));
}

/** Decimals that keep ticks `step` apart distinct in their labels, and at least `min`. */
export function tickDecimals(step: number, min = 0): number {
  if (!(step > 0) || !Number.isFinite(step)) return min;
  return Math.min(8, Math.max(min, Math.ceil(-Math.log10(step) - 1e-9)));
}

/** Indices of up to `max` + 1 values of an ascending grid inside [lo, hi],
 * evenly spread, both ends of that stretch included. Empty when none is inside. */
export function gridTickIndices(grid: number[], lo: number, hi: number, max: number): number[] {
  // The full view's ends are the grid's own ends, give or take rounding.
  const eps = (hi - lo) * 1e-9;
  let first = -1;
  let last = -1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] >= lo - eps && grid[i] <= hi + eps) {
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
  const idx = gridTickIndices(positionsM, minPositionM, maxPositionM, 8);
  if (idx.length >= 2 || idx.length === positionsM.length) {
    return idx.map((k) => ({ positionM: positionsM[k], label: positionsM[k].toFixed(1) }));
  }
  const decimals = tickDecimals((maxPositionM - minPositionM) / 6, 1);
  return evenTicks(minPositionM, maxPositionM, 6).map((positionM) => ({ positionM, label: positionM.toFixed(decimals) }));
}
