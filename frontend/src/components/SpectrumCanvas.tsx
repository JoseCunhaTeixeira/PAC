import { useEffect, useMemo, useRef } from "react";
import { COLOR_MAPS } from "./colormaps";
import { HoverTooltip } from "./HoverTooltip";
import { CANVAS_FONT, canvasPalette, useTheme } from "../theme";
import { nearestIndex, useCanvasHover } from "./useCanvasHover";
import { useContainerWidth } from "./useContainerWidth";
import { niceTicks, tickDecimals, useZoom, type PlotRect, type Range } from "./useZoom";
import { ZoomSelection } from "./ZoomOverlay";
import type { Tip } from "./tips";
import { num } from "./viz/format";
import { vizPalette } from "./viz/palette";
import type { TraceSpectra } from "../arrays";

/** A record's spectra on a light page: their map reversed, the strongest dark. */
const spectraOnLight = (t: number) => COLOR_MAPS.spectral_amplitude(1 - t);

// A record's spectra as its saved figure draws them (sigpipe's plot_trace_spectra): each trace's
// amplitude spectrum at its receiver along the line, frequency up, in bone (reversed on a light
// page, white nothing and black the trace's largest, as the figure; on a dark one, black
// nothing), the whole of it, 0 to Nyquist; a band's bounds dashed.
// The wheel zooms; a drag does what its box's tools say. Its zoom is its own, along the line as
// in frequency: under a gather, it starts on the gather's extent, its margins the gather's (its
// colour bar above it), and zooms apart from it.

// A gather's margins (LineGather), the colour bar in the top one.
const MARGIN_LEFT_PX = 84, MARGIN_RIGHT_PX = 16, MARGIN_TOP_PX = 30, MARGIN_BOTTOM_PX = 46;
const BASE_W = 716; // the drawing's width until its card is measured
const FONT = CANVAS_FONT;
const LEGEND_W = 120, LEGEND_H = 8;

interface Column {
  trace: number;
  positionM: number;
  leftPositionM: number;
  rightPositionM: number;
}

/** The first index of ascending `values` at or above `value`. */
function lowerBound(values: number[], value: number): number {
  let low = 0;
  let high = values.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (values[middle] < value) low = middle + 1;
    else high = middle;
  }
  return low;
}

/** The spectra on show, put device pixel by device pixel in the plot (its top left at MARGIN_LEFT_PX, MARGIN_TOP_PX):
 * each pixel column its trace's, each row the largest of the frequencies it covers (a narrow
 * peak kept, as the saved figure's groups keep it). No seams between the traces, no frequency
 * skipped: drawn scaled, a column a trace, they showed as a grid. */
function putSpectra(
  ctx: CanvasRenderingContext2D,
  spectra: TraceSpectra,
  columns: Column[],
  [viewMinPositionM, viewMaxPositionM]: Range,
  [viewMinFrequencyHz, viewMaxFrequencyHz]: Range,
  dpr: number,
  plotW: number,
  plotH: number,
  colour: (t: number) => [number, number, number],
) {
  const pixelWidth = Math.max(1, Math.round(plotW * dpr));
  const pixelHeight = Math.max(1, Math.round(plotH * dpr));
  const { frequencies_hz: frequenciesHz } = spectra;
  // Each device row's frequencies, as indices [from, to] into frequencies; none past the spectra.
  const rows: [number, number][] = [];
  for (let py = 0; py < pixelHeight; py++) {
    const top = viewMaxFrequencyHz - (py / pixelHeight) * (viewMaxFrequencyHz - viewMinFrequencyHz);
    const bottom = viewMaxFrequencyHz - ((py + 1) / pixelHeight) * (viewMaxFrequencyHz - viewMinFrequencyHz);
    let from = lowerBound(frequenciesHz, bottom);
    let to = lowerBound(frequenciesHz, top) - 1;
    if (to < from) {
      const middle = (top + bottom) / 2;
      from = to = middle < frequenciesHz[0] || middle > frequenciesHz[frequenciesHz.length - 1] ? -1 : nearestIndex(frequenciesHz, middle);
    }
    rows.push([from, to]);
  }
  // Each trace on show, its colours down the rows, once.
  const colours = new Map<number, Uint8ClampedArray>();
  const colourOf = (trace: number) => {
    const found = colours.get(trace);
    if (found) return found;
    const amplitudes = spectra.amplitudes[trace] ?? [];
    const traceColours = new Uint8ClampedArray(pixelHeight * 4);
    rows.forEach(([from, to], py) => {
      if (from < 0) return;
      let most = 0;
      for (let j = from; j <= to; j++) most = Math.max(most, amplitudes[j] ?? 0);
      const [r, g, b] = colour(most);
      traceColours.set([r, g, b, 255], py * 4);
    });
    colours.set(trace, traceColours);
    return traceColours;
  };
  const image = ctx.createImageData(pixelWidth, pixelHeight);
  const data = image.data;
  let columnIndex = 0;
  for (let px = 0; px < pixelWidth; px++) {
    const positionM = viewMinPositionM + ((px + 0.5) / pixelWidth) * (viewMaxPositionM - viewMinPositionM);
    while (columnIndex < columns.length - 1 && columns[columnIndex].rightPositionM < positionM) columnIndex++;
    const column = columns[columnIndex];
    if (!column || positionM < column.leftPositionM || positionM > column.rightPositionM) continue;
    const traceColours = colourOf(column.trace);
    for (let py = 0, from = 0, to = px * 4; py < pixelHeight; py++, from += 4, to += pixelWidth * 4) {
      data[to] = traceColours[from];
      data[to + 1] = traceColours[from + 1];
      data[to + 2] = traceColours[from + 2];
      data[to + 3] = traceColours[from + 3];
    }
  }
  ctx.putImageData(image, Math.round(MARGIN_LEFT_PX * dpr), Math.round(MARGIN_TOP_PX * dpr));
}

export function SpectrumCanvas({
  spectra,
  receiverPositionsM,
  bandHz: bandHz = null,
  outside = "cut by the filter",
  extent,
}: {
  spectra: TraceSpectra;
  /** Each trace's receiver along the line, m, in the record's order. */
  receiverPositionsM: number[];
  /** The band dashed, Hz (a filter's cuts, a record's usable band); none, none drawn. */
  bandHz?: [number, number] | null;
  /** What the hover says outside the band. */
  outside?: string;
  /** Its whole view along x: the line's, as the gather above it has it; else its traces'. */
  extent?: Range;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  const palette = canvasPalette(theme);
  const pass = vizPalette(theme).status.pass;
  const colour = theme === "dark" ? COLOR_MAPS.spectral_amplitude : spectraOnLight;
  const [containerRef, containerWidth] = useContainerWidth<HTMLDivElement>();
  const TOTAL_W = Math.max(420, Math.round(containerWidth || BASE_W));
  const PLOT_W = TOTAL_W - MARGIN_LEFT_PX - MARGIN_RIGHT_PX;
  const PLOT_H = Math.round(Math.min(420, Math.max(260, PLOT_W * 0.45)));
  const TOTAL_H = MARGIN_TOP_PX + PLOT_H + MARGIN_BOTTOM_PX;
  const PLOTS: PlotRect[] = [{ left: MARGIN_LEFT_PX, top: MARGIN_TOP_PX, width: PLOT_W, height: PLOT_H, xAxis: MARGIN_BOTTOM_PX, yAxis: MARGIN_LEFT_PX }];
  const { pos: hoverPos, onMouseMove, onMouseLeave } = useCanvasHover(1);

  // The traces along the line, each a column reaching halfway to its neighbours.
  const columns = useMemo((): Column[] => {
    const positionsM = spectra.amplitudes.map((_, i) => receiverPositionsM[i] ?? i);
    const order = positionsM.map((_, i) => i).sort((a, b) => positionsM[a] - positionsM[b]);
    return order.map((trace, k) => {
      const positionM = positionsM[trace];
      const beforeM = k > 0 ? positionsM[order[k - 1]] : null;
      const afterM = k < order.length - 1 ? positionsM[order[k + 1]] : null;
      const halfBeforeM = (beforeM !== null ? positionM - beforeM : afterM !== null ? afterM - positionM : 2) / 2;
      const halfAfterM = (afterM !== null ? afterM - positionM : beforeM !== null ? positionM - beforeM : 2) / 2;
      return { trace, positionM, leftPositionM: positionM - halfBeforeM, rightPositionM: positionM + halfAfterM };
    });
  }, [spectra, receiverPositionsM]);

  const minFrequencyHz = spectra.frequencies_hz[0] ?? 0;
  const maxFrequencyHz = spectra.frequencies_hz[spectra.frequencies_hz.length - 1] ?? 1;
  const minPositionM = columns[0]?.leftPositionM ?? 0;
  const maxPositionM = columns[columns.length - 1]?.rightPositionM ?? 1;
  const full = useMemo(
    () => ({ x: extent ?? ([minPositionM, maxPositionM] as Range), y: [minFrequencyHz, maxFrequencyHz] as Range }),
    [extent, minPositionM, maxPositionM, minFrequencyHz, maxFrequencyHz],
  );
  const zoom = useZoom({
    extent: full,
    plots: PLOTS,
    width: TOTAL_W,
    height: TOTAL_H,
    canvas: canvasRef,
  });
  const [viewMinPositionM, viewMaxPositionM] = zoom.view.x;
  const [viewMinFrequencyHz, viewMaxFrequencyHz] = zoom.view.y;

  // The colour bar's image, 0 on the left: drawn whole, no seams between columns.
  const legend = useMemo(() => {
    const legendCanvas = document.createElement("canvas");
    legendCanvas.width = 256;
    legendCanvas.height = 1;
    const legendContext = legendCanvas.getContext("2d");
    if (!legendContext) return legendCanvas;
    const data = legendContext.createImageData(256, 1);
    for (let px = 0; px < 256; px++) {
      const [r, g, b] = colour(px / 255);
      data.data.set([r, g, b, 255], px * 4);
    }
    legendContext.putImageData(data, 0, 0);
    return legendCanvas;
  }, [colour]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(TOTAL_W * dpr);
    canvas.height = Math.round(TOTAL_H * dpr);
    canvas.style.width = TOTAL_W + "px";
    canvas.style.height = TOTAL_H + "px";
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, TOTAL_W, TOTAL_H);
    const xOf = (positionM: number) => MARGIN_LEFT_PX + ((positionM - viewMinPositionM) / (viewMaxPositionM - viewMinPositionM)) * PLOT_W;
    const yOf = (frequencyHz: number) => MARGIN_TOP_PX + PLOT_H - ((frequencyHz - viewMinFrequencyHz) / (viewMaxFrequencyHz - viewMinFrequencyHz)) * PLOT_H;
    putSpectra(ctx, spectra, columns, [viewMinPositionM, viewMaxPositionM], [viewMinFrequencyHz, viewMaxFrequencyHz], dpr, PLOT_W, PLOT_H, colour);

    ctx.save();
    ctx.beginPath();
    ctx.rect(MARGIN_LEFT_PX, MARGIN_TOP_PX, PLOT_W, PLOT_H);
    ctx.clip();
    if (bandHz) {
      ctx.strokeStyle = pass;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      for (const frequencyHz of bandHz) {
        ctx.beginPath();
        ctx.moveTo(MARGIN_LEFT_PX, yOf(frequencyHz));
        ctx.lineTo(MARGIN_LEFT_PX + PLOT_W, yOf(frequencyHz));
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    ctx.restore();

    // The colour bar above the plot, on its right: 0 to each trace's largest.
    const legendX = MARGIN_LEFT_PX + PLOT_W - LEGEND_W - 12;
    const legendY = (MARGIN_TOP_PX - LEGEND_H) / 2 - 2;
    ctx.drawImage(legend, 0, 0, legend.width, 1, legendX, legendY, LEGEND_W, LEGEND_H);
    ctx.strokeStyle = palette.axis;
    ctx.lineWidth = 1;
    ctx.strokeRect(legendX, legendY, LEGEND_W, LEGEND_H);
    ctx.font = FONT;
    ctx.textBaseline = "middle";
    ctx.fillStyle = palette.tick;
    ctx.textAlign = "right";
    ctx.fillText("0", legendX - 5, legendY + LEGEND_H / 2);
    ctx.textAlign = "left";
    ctx.fillText("1", legendX + LEGEND_W + 5, legendY + LEGEND_H / 2);
    ctx.fillStyle = palette.title;
    ctx.textAlign = "right";
    ctx.fillText("Amplitude (normalized per trace)", legendX - 18, legendY + LEGEND_H / 2);

    // Axes.
    ctx.strokeStyle = palette.axis;
    ctx.beginPath();
    ctx.moveTo(MARGIN_LEFT_PX, MARGIN_TOP_PX);
    ctx.lineTo(MARGIN_LEFT_PX, MARGIN_TOP_PX + PLOT_H);
    ctx.lineTo(MARGIN_LEFT_PX + PLOT_W, MARGIN_TOP_PX + PLOT_H);
    ctx.stroke();
    ctx.fillStyle = palette.tick;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const frequencyTicks = niceTicks(viewMinFrequencyHz, viewMaxFrequencyHz, Math.max(3, Math.floor(PLOT_H / 55)));
    const frequencyDecimals = tickDecimals(frequencyTicks.length > 1 ? frequencyTicks[1] - frequencyTicks[0] : viewMaxFrequencyHz - viewMinFrequencyHz);
    for (const frequencyHz of frequencyTicks) {
      ctx.beginPath();
      ctx.moveTo(MARGIN_LEFT_PX - 4, yOf(frequencyHz));
      ctx.lineTo(MARGIN_LEFT_PX, yOf(frequencyHz));
      ctx.stroke();
      ctx.fillText(frequencyHz.toFixed(frequencyDecimals), MARGIN_LEFT_PX - 7, yOf(frequencyHz));
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const xTicks = niceTicks(viewMinPositionM, viewMaxPositionM, Math.max(3, Math.floor(PLOT_W / 90)));
    const xDecimals = tickDecimals(xTicks.length > 1 ? xTicks[1] - xTicks[0] : viewMaxPositionM - viewMinPositionM);
    for (const positionM of xTicks) {
      ctx.beginPath();
      ctx.moveTo(xOf(positionM), MARGIN_TOP_PX + PLOT_H);
      ctx.lineTo(xOf(positionM), MARGIN_TOP_PX + PLOT_H + 4);
      ctx.stroke();
      ctx.fillText(positionM.toFixed(xDecimals), xOf(positionM), MARGIN_TOP_PX + PLOT_H + 6);
    }
    ctx.fillStyle = palette.title;
    ctx.textBaseline = "alphabetic";
    ctx.fillText("Position (m)", MARGIN_LEFT_PX + PLOT_W / 2, TOTAL_H - 4);
    ctx.save();
    ctx.translate(16, MARGIN_TOP_PX + PLOT_H / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Frequency (Hz)", 0, 0);
    ctx.restore();
  }, [spectra, legend, colour, columns, bandHz, pass, palette, viewMinPositionM, viewMaxPositionM, viewMinFrequencyHz, viewMaxFrequencyHz, TOTAL_W, TOTAL_H, PLOT_W, PLOT_H]);

  // Over the plot: the receiver under the pointer, the frequency, its amplitude there; whether
  // it lies outside the band.
  const tip = ((): Tip | null => {
    if (!hoverPos) return null;
    const { x, y } = hoverPos;
    if (x < MARGIN_LEFT_PX || x > MARGIN_LEFT_PX + PLOT_W || y < MARGIN_TOP_PX || y > MARGIN_TOP_PX + PLOT_H) return null;
    const pointerPositionM = viewMinPositionM + ((x - MARGIN_LEFT_PX) / PLOT_W) * (viewMaxPositionM - viewMinPositionM);
    const frequencyHz = viewMinFrequencyHz + ((MARGIN_TOP_PX + PLOT_H - y) / PLOT_H) * (viewMaxFrequencyHz - viewMinFrequencyHz);
    const column = columns.find(
      ({ leftPositionM, rightPositionM }) => pointerPositionM >= leftPositionM && pointerPositionM <= rightPositionM,
    );
    if (!column) return null;
    const value = spectra.amplitudes[column.trace]?.[nearestIndex(spectra.frequencies_hz, frequencyHz)];
    const cut = bandHz !== null && (frequencyHz < bandHz[0] || frequencyHz > bandHz[1]);
    return {
      title: `Receiver ${column.trace + 1}`,
      values: `${num(column.positionM, 4)} m; ${frequencyHz.toFixed(1)} Hz${value !== undefined ? `; ${value.toFixed(2)}` : ""}`,
      notes: cut ? [outside] : [],
    };
  })();

  return (
    <div ref={containerRef} style={{ width: "100%", position: "relative" }}>
      <canvas
        ref={canvasRef}
        style={{ cursor: zoom.cursorAt(hoverPos), touchAction: "none", display: "block", height: TOTAL_H }}
        onMouseDown={zoom.onMouseDown}
        onMouseMove={onMouseMove}
        onMouseLeave={onMouseLeave}
      />
      <ZoomSelection box={zoom.selection} />
      {tip && hoverPos && <HoverTooltip x={hoverPos.x} y={hoverPos.y} tip={tip} />}
    </div>
  );
}
