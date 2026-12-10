import { useEffect, useMemo, useRef, useState } from "react";
import { CANVAS_FONT, canvasPalette, useTheme } from "../theme";
import { useContainerWidth } from "./useContainerWidth";
import { tickDecimals, useZoom, type PlotRect, type Range, TICK_MARGIN_IN_STEPS } from "./useZoom";
import { ZoomSelection } from "./ZoomOverlay";
import { TipLines } from "../kit/HoverTooltip";
import { withUnit, type Tip } from "../kit/tips";
import { num } from "../kit/numbers";
import { alongLine } from "./line";

// One plot of lines, points and shaded areas against two axes, sized to its column: the plots
// of a selected window's card (its Vs against depth, its curve against the model's). Zooms like
// every plot of PAC; its hover reads the nearest point.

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
  /** Left out of the hover's read-out (a step drawing's corners). */
  quiet?: boolean;
}

export interface PlotArea {
  color: string;
  polygon: [number, number][];
}

export interface PlotRef {
  axis: "x" | "y";
  at: number;
  label: string;
  color: string;
  dash?: number[];
}

const MARGIN_LEFT_PX = 54, MARGIN_RIGHT_PX = 12, MARGIN_TOP_PX = 10, MARGIN_BOTTOM_PX = 38;

export function LinePlot({
  series,
  areas = [],
  refs = [],
  xLabel,
  yLabel,
  yDown = false,
  height = 300,
  xRange,
  yRange,
  resetKey,
  minWidth = 240,
  depthLink,
  yAxis = true,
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
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  const palette = canvasPalette(theme);
  const [containerRef, containerWidth] = useContainerWidth<HTMLDivElement>();
  const width = Math.max(minWidth, Math.floor(containerWidth || 360));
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
    ? alongLine(xZoom, (next) => setOwnX({ key: resetKey, x: next }), depthLink.y, depthLink.setY, extent)
    : undefined;
  const zoom = useZoom({ extent, plots, width, height, yDown, resetKey, canvas: canvasRef, link });
  const [viewMinX, viewMaxX] = zoom.view.x;
  const [viewMinY, viewMaxY] = zoom.view.y;

  const hover = useMemo((): Tip | null => {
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
    // x; y with their axes' units, a pick's y with its uncertainty: the series nearest named
    // first, when one is that near.
    const [px, py] = best ? best.point : [x, y];
    const error = best?.error != null ? ` ± ${num(best.error)}` : "";
    const values = `${withUnit(xLabel, num(px))}; ${withUnit(yLabel, `${num(py)}${error}`)}`;
    return best ? { title: best.label, values } : { values };
  }, [mouse, series, viewMinX, viewMaxX, viewMinY, viewMaxY, plotW, plotH, yDown, xLabel, yLabel, marginLeftPx]);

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

    // Grid and ticks.
    const xTicks = ticks(viewMinX, viewMaxX, Math.max(3, Math.floor(plotW / 70)));
    const yTicks = ticks(Math.min(viewMinY, viewMaxY), Math.max(viewMinY, viewMaxY), Math.max(3, Math.floor(plotH / 45)));
    ctx.strokeStyle = theme === "dark" ? "#2a2c31" : "#eeeef0";
    ctx.lineWidth = 1;
    for (const t of xTicks) {
      ctx.beginPath();
      ctx.moveTo(xOf(t), MARGIN_TOP_PX);
      ctx.lineTo(xOf(t), MARGIN_TOP_PX + plotH);
      ctx.stroke();
    }
    for (const t of yTicks) {
      ctx.beginPath();
      ctx.moveTo(marginLeftPx, yOf(t));
      ctx.lineTo(marginLeftPx + plotW, yOf(t));
      ctx.stroke();
    }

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
    for (const ref of refs) {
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

    // Axes.
    ctx.strokeStyle = palette.axis;
    ctx.lineWidth = 1;
    ctx.strokeRect(marginLeftPx + 0.5, MARGIN_TOP_PX + 0.5, plotW - 1, plotH - 1);
    ctx.font = CANVAS_FONT;
    ctx.fillStyle = palette.tick;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const xDecimals = tickDecimals(xTicks.length > 1 ? xTicks[1] - xTicks[0] : 1);
    for (const t of xTicks) ctx.fillText(t.toFixed(xDecimals), xOf(t), MARGIN_TOP_PX + plotH + 4);
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const yDecimals = tickDecimals(yTicks.length > 1 ? yTicks[1] - yTicks[0] : 1);
    if (yAxis) for (const t of yTicks) ctx.fillText(t.toFixed(yDecimals), marginLeftPx - 5, yOf(t));
    ctx.fillStyle = palette.title;
    ctx.font = CANVAS_FONT;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(xLabel, marginLeftPx + plotW / 2, height - 2);
    if (yAxis) {
      ctx.save();
      ctx.translate(13, MARGIN_TOP_PX + plotH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textBaseline = "middle";
      ctx.fillText(yLabel, 0, 0);
      ctx.restore();
    }
  }, [series, areas, refs, width, height, plotW, plotH, viewMinX, viewMaxX, viewMinY, viewMaxY, yDown, palette, theme, xLabel, yLabel, marginLeftPx, yAxis]);

  return (
    <div ref={containerRef} style={{ position: "relative", width: "100%" }}>
      <canvas
        ref={canvasRef}
        style={{ display: "block", height, cursor: zoom.cursorAt(mouse) }}
        onMouseMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          setMouse({ x: ((e.clientX - box.left) / box.width) * width, y: ((e.clientY - box.top) / box.height) * height });
        }}
        onMouseLeave={() => setMouse(null)}
        onMouseDown={zoom.onMouseDown}
      />
      <ZoomSelection box={zoom.selection} />
      {hover && mouse && (
        <div
          className="viz-tooltip"
          style={mouse.x > width / 2 ? { right: width - mouse.x + 12, top: mouse.y + 12 } : { left: mouse.x + 12, top: mouse.y + 12 }}
        >
          <TipLines tip={hover} />
        </div>
      )}
    </div>
  );
}

/** Round ticks about `count` apart over [`low`, `high`]. */
function ticks(low: number, high: number, count: number): number[] {
  const raw = (high - low) / count;
  if (!(raw > 0) || !Number.isFinite(raw)) return [low];
  const power = 10 ** Math.floor(Math.log10(raw));
  const mantissa = raw / power;
  const step = (mantissa < 1.5 ? 1 : mantissa < 3.5 ? 2 : mantissa < 7.5 ? 5 : 10) * power;
  const found: number[] = [];
  for (let t = Math.ceil(low / step) * step; t <= high + step * TICK_MARGIN_IN_STEPS; t += step) found.push(+t.toFixed(10));
  return found;
}
