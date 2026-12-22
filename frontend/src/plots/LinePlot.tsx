import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { CANVAS_FONT, canvasPalette, useTheme } from "../theme";
import { useContainerWidth } from "./useContainerWidth";
import { useZoom, type PlotRect, type Range } from "./useZoom";
import { areaAt, drawAxes, drawAxisTitles, drawGrid, inkOn, strokeWaterTable, writtenRow } from "./plotDraw";
import { ZoomSelection } from "./ZoomOverlay";
import { Plot } from "../kit/kit";
import { reading, type Readout } from "../kit/tips";
import { num } from "../kit/numbers";
import { alongProfile } from "./profile";
import { useLeastWidth, usePlotRoom } from "../kit/media";

// One plot of lines, points and shaded areas against two axes, sized to its column: the plots
// of a selected window's card (its Vs against depth, its curve against the model's, its soil
// column). Zooms like every plot of PAC; its readout gives the named area under the pointer and
// the nearest point.

export interface PlotSeries {
  label: string;
  color: string;
  points: [number, number][];
  dash?: number[];
  width?: number;
  /** Join the points (the default), and draw a dot at each, with its error bar along y. */
  line?: boolean;
  dots?: boolean;
  errors?: number[];
  /** Left out of the readout (a step drawing's corners). */
  quiet?: boolean;
}

export interface PlotArea {
  color: string;
  polygon: [number, number][];
  /** Named in the readout where the pointer is over it (a soil column's layer). */
  label?: string;
  /** Its label written across it too, where it fits (a soil column's layer). */
  written?: boolean;
}

export interface PlotRef {
  axis: "x" | "y";
  at: number;
  label: string;
  color: string;
  dash?: number[];
  /** A depth's (axis y) water table, drawn as every plot draws it (strokeWaterTable). */
  waterTable?: boolean;
}


const MARGIN_LEFT_PX = 54, MARGIN_RIGHT_PX = 12, MARGIN_TOP_PX = 10, MARGIN_BOTTOM_PX = 38;

export function LinePlot({
  series,
  areas = [],
  refs = [],
  xLabel,
  yLabel,
  yDown = false,
  height: askedHeight = 300,
  xRange,
  yRange,
  resetKey,
  minWidth = 240,
  depthLink,
  yAxis = true,
  xAxis = true,
  legend,
}: {
  series: PlotSeries[];
  areas?: PlotArea[];
  refs?: PlotRef[];
  xLabel: string;
  yLabel: string;
  /** y grows downward (depth). */
  yDown?: boolean;
  height?: number;
  xRange?: Range;
  yRange?: Range;
  resetKey?: unknown;
  /** The narrowest the drawing gets, in CSS pixels. */
  minWidth?: number;
  /** A zoom along y shared with plots beside it (null: all of it); x the plot's own. */
  depthLink?: { y: Range | null; setY: (y: Range | null) => void };
  /** Its y axis drawn (ticks, title); without, a plot beside another sharing it. */
  yAxis?: boolean;
  /** Its x axis drawn and read; without, a column whose width means nothing (a soil column). */
  xAxis?: boolean;
  /** Under the plot, on the left: what its marks are. */
  legend?: ReactNode;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  const palette = canvasPalette(theme);
  const [containerRef, containerWidth] = useContainerWidth<HTMLDivElement>();
  const width = Math.max(useLeastWidth(minWidth), Math.floor(containerWidth || 360));
  // As tall as asked, within a phone's room.
  const height = Math.min(askedHeight, usePlotRoom());
  const marginLeftPx = yAxis ? MARGIN_LEFT_PX : 6;
  const plotW = width - marginLeftPx - MARGIN_RIGHT_PX;
  const plotH = height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX;
  const [mouse, setMouse] = useState<{ x: number; y: number } | null>(null);

  const extent = useMemo(() => {
    const xValues: number[] = [];
    const yValues: number[] = [];
    for (const one of series) {
      one.points.forEach(([x, y], i) => {
        xValues.push(x);
        yValues.push(y);
        const error = one.errors?.[i];
        if (error != null) yValues.push(y - error, y + error);
      });
    }
    for (const area of areas) for (const [x, y] of area.polygon) {
      xValues.push(x);
      yValues.push(y);
    }
    for (const ref of refs) (ref.axis === "x" ? xValues : yValues).push(ref.at);
    const fit = (values: number[], given?: Range): [number, number] => {
      if (given) return [given[0], given[1]];
      const finite = values.filter(Number.isFinite);
      if (finite.length === 0) return [0, 1];
      const minValue = Math.min(...finite);
      const maxValue = Math.max(...finite);
      const pad = (maxValue - minValue) * 0.06 || Math.abs(maxValue) * 0.1 || 1;
      return [minValue - pad, maxValue + pad];
    };
    return { x: fit(xValues, xRange), y: fit(yValues, yRange) };
  }, [series, areas, refs, xRange, yRange]);
  const plots: PlotRect[] = [{ left: marginLeftPx, top: MARGIN_TOP_PX, width: plotW, height: plotH, xAxis: MARGIN_BOTTOM_PX, yAxis: yAxis ? MARGIN_LEFT_PX : 0 }];
  // Sharing y: its x zoom its own, back to all of it with new data (`resetKey`).
  const [ownX, setOwnX] = useState<{ key: unknown; x: Range | null }>({ key: resetKey, x: null });
  const xZoom = Object.is(ownX.key, resetKey) ? ownX.x : null;
  const link = depthLink
    ? alongProfile(xZoom, (next) => setOwnX({ key: resetKey, x: next }), depthLink.y, depthLink.setY, extent)
    : undefined;
  const zoom = useZoom({ extent, plots, width, height, yDown, resetKey, canvas: canvasRef, link, onTouchPoint: setMouse });
  const [viewMinX, viewMaxX] = zoom.view.x;
  const [viewMinY, viewMaxY] = zoom.view.y;

  // What the pointer reads: the named area under it (areaAt), then the nearest point of a series,
  // when one is that near (its name, its x and its y, a pick's y with its uncertainty), else the
  // place under it.
  const readout = useMemo((): Readout | null => {
    if (!mouse || mouse.x < marginLeftPx || mouse.x > marginLeftPx + plotW || mouse.y < MARGIN_TOP_PX || mouse.y > MARGIN_TOP_PX + plotH) return null;
    const xOf = (x: number) => marginLeftPx + ((x - viewMinX) / (viewMaxX - viewMinX)) * plotW;
    const yOf = (y: number) =>
      yDown ? MARGIN_TOP_PX + ((y - viewMinY) / (viewMaxY - viewMinY)) * plotH : MARGIN_TOP_PX + plotH - ((y - viewMinY) / (viewMaxY - viewMinY)) * plotH;
    let best: { label: string; point: [number, number]; error: number | null; distancePx: number } | null = null;
    for (const one of series) {
      if (one.quiet) continue;
      for (let i = 0; i < one.points.length; i++) {
        const point = one.points[i];
        const distancePx = Math.hypot(xOf(point[0]) - mouse.x, yOf(point[1]) - mouse.y);
        if (distancePx < 14 && (!best || distancePx < best.distancePx)) best = { label: one.label, point, error: one.errors?.[i] ?? null, distancePx: distancePx };
      }
    }
    const x = viewMinX + ((mouse.x - marginLeftPx) / plotW) * (viewMaxX - viewMinX);
    const t = (mouse.y - MARGIN_TOP_PX) / plotH;
    const y = yDown ? viewMinY + t * (viewMaxY - viewMinY) : viewMaxY - t * (viewMaxY - viewMinY);
    const [px, py] = best ? best.point : [x, y];
    const error = best?.error != null ? ` ± ${num(best.error)}` : "";
    const values = [...(xAxis ? [reading(xLabel, num(px))] : []), reading(yLabel, `${num(py)}${error}`)];
    const over = areaAt(areas, x, y);
    // The point's series named where the plot has more than one.
    const named = best && series.filter((one) => !one.quiet).length > 1 ? [best.label] : [];
    return [...(over?.label ? [over.label] : []), ...named, ...values];
  }, [mouse, series, areas, viewMinX, viewMaxX, viewMinY, viewMaxY, plotW, plotH, yDown, xLabel, yLabel, marginLeftPx, xAxis]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.width = width + "px";
    canvas.style.height = height + "px";
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    const xOf = (x: number) => marginLeftPx + ((x - viewMinX) / (viewMaxX - viewMinX)) * plotW;
    const yOf = (y: number) =>
      yDown ? MARGIN_TOP_PX + ((y - viewMinY) / (viewMaxY - viewMinY)) * plotH : MARGIN_TOP_PX + plotH - ((y - viewMinY) / (viewMaxY - viewMinY)) * plotH;

    // The grid under the lines, at the ticks drawAxes writes.
    const plot = { left: marginLeftPx, top: MARGIN_TOP_PX, width: plotW, height: plotH };
    const horizontal = { view: [viewMinX, viewMaxX] as Range, at: xOf };
    const vertical = { view: [viewMinY, viewMaxY] as Range, at: yOf };
    drawGrid(ctx, plot, xAxis ? horizontal : null, vertical, palette.grid);

    ctx.save();
    ctx.beginPath();
    ctx.rect(marginLeftPx, MARGIN_TOP_PX, plotW, plotH);
    ctx.clip();
    for (const area of areas) {
      if (area.polygon.length < 3) continue;
      ctx.fillStyle = area.color;
      ctx.beginPath();
      area.polygon.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(xOf(x), yOf(y)) : ctx.lineTo(xOf(x), yOf(y))));
      ctx.closePath();
      ctx.fill();
    }
    // A band's label written across it, at the plot's middle, where it fits.
    ctx.font = CANVAS_FONT;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const area of areas) {
      if (!area.written || !area.label) continue;
      const row = writtenRow(area.polygon, yOf, MARGIN_TOP_PX, MARGIN_TOP_PX + plotH);
      if (row === null || ctx.measureText(area.label).width > plotW - 8) continue;
      ctx.fillStyle = inkOn(area.color);
      ctx.fillText(area.label, marginLeftPx + plotW / 2, row);
    }
    for (const ref of refs) {
      if (ref.waterTable) {
        strokeWaterTable(ctx, [[marginLeftPx, marginLeftPx + plotW, yOf(ref.at)]]);
      } else {
        ctx.strokeStyle = ref.color;
        ctx.lineWidth = 1.3;
        ctx.setLineDash(ref.dash ?? [5, 4]);
        ctx.beginPath();
        if (ref.axis === "x") {
          ctx.moveTo(xOf(ref.at), MARGIN_TOP_PX);
          ctx.lineTo(xOf(ref.at), MARGIN_TOP_PX + plotH);
        } else {
          ctx.moveTo(marginLeftPx, yOf(ref.at));
          ctx.lineTo(marginLeftPx + plotW, yOf(ref.at));
        }
        ctx.stroke();
      }
      ctx.setLineDash([]);
      ctx.fillStyle = ref.color;
      ctx.font = CANVAS_FONT;
      if (ref.axis === "y") {
        ctx.textAlign = "right";
        ctx.textBaseline = "bottom";
        ctx.fillText(ref.label, marginLeftPx + plotW - 4, yOf(ref.at) - 2);
      } else {
        ctx.save();
        ctx.translate(xOf(ref.at) + 3, MARGIN_TOP_PX + 4);
        ctx.rotate(Math.PI / 2);
        ctx.textAlign = "left";
        ctx.textBaseline = "bottom";
        ctx.fillText(ref.label, 0, 0);
        ctx.restore();
      }
    }
    for (const one of series) {
      if (one.points.length === 0) continue;
      ctx.strokeStyle = one.color;
      ctx.fillStyle = one.color;
      ctx.lineWidth = one.width ?? 1.8;
      if (one.line !== false && one.points.length > 1) {
        ctx.setLineDash(one.dash ?? []);
        ctx.beginPath();
        one.points.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(xOf(x), yOf(y)) : ctx.lineTo(xOf(x), yOf(y))));
        ctx.stroke();
        ctx.setLineDash([]);
      }
      if (one.dots) {
        one.points.forEach(([x, y], i) => {
          const error = one.errors?.[i];
          if (error != null && error > 0) {
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(xOf(x), yOf(y - error));
            ctx.lineTo(xOf(x), yOf(y + error));
            ctx.stroke();
          }
          ctx.beginPath();
          ctx.arc(xOf(x), yOf(y), 2.6, 0, 2 * Math.PI);
          ctx.fill();
        });
      }
    }
    ctx.restore();

    // Axes, as every plot's: the values up its left edge where it has its own (a profile's panels
    // beside it share its depths).
    drawAxes(ctx, plot, xAxis ? horizontal : null, yAxis ? vertical : null, palette);
    drawAxisTitles(ctx, plot, height, { x: xAxis ? xLabel : undefined, y: yAxis ? yLabel : undefined }, palette.title);
  }, [series, areas, refs, width, height, plotW, plotH, viewMinX, viewMaxX, viewMinY, viewMaxY, yDown, palette, xLabel, yLabel, marginLeftPx, yAxis, xAxis]);

  return (
    <Plot readout={readout} legend={legend}>
      <div ref={containerRef} style={{ position: "relative", width: "100%" }}>
        <canvas
          ref={canvasRef}
          style={{ display: "block", height, cursor: zoom.cursorAt(mouse), touchAction: zoom.touchAction }}
          onMouseMove={(e) => {
            const box = e.currentTarget.getBoundingClientRect();
            setMouse({ x: ((e.clientX - box.left) / box.width) * width, y: ((e.clientY - box.top) / box.height) * height });
          }}
          onMouseLeave={() => setMouse(null)}
          onMouseDown={zoom.onMouseDown}
        />
        <ZoomSelection box={zoom.selection} />
      </div>
    </Plot>
  );
}
