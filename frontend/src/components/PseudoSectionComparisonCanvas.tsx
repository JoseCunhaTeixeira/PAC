import { useEffect, useMemo, useRef } from "react";
import { bwr, cividis } from "./colormaps";
import { HoverTooltip } from "./HoverTooltip";
import { withUnit } from "./tips";
import { CANVAS_FONT, canvasPalette, useTheme } from "../theme";
import { nearestIndex, useCanvasHover } from "./useCanvasHover";
import { useContainerWidth } from "./useContainerWidth";
import {
  evenTicks,
  positionTicks,
  tickDecimals,
  useZoom,
  valueRange,
  visibleCells,
  visibleColumns,
  type PlotRect,
} from "./useZoom";
import { ZoomSelection } from "./ZoomOverlay";
import { drawMarker, useClick } from "./sectionPick";
import type { WaveType } from "./modes";

/** A mode's picked phase velocities against the modelled along the line, of one wave: picked,
 * modelled and their residual (a fraction of the modelled) by position and frequency, and by
 * position and wavelength (sigpipe's ComparisonGrids). */
export interface ComparisonGrids {
  wave_type: WaveType;
  mode: number;
  positions_m: number[];
  frequencies_hz: number[];
  wavelengths_m: number[];
  observed_phase_velocities_by_frequency_m_per_s: (number | null)[][];
  predicted_phase_velocities_by_frequency_m_per_s: (number | null)[][];
  phase_velocity_residual_fractions_by_frequency: (number | null)[][];
  observed_phase_velocities_by_wavelength_m_per_s: (number | null)[][];
  predicted_phase_velocities_by_wavelength_m_per_s: (number | null)[][];
  phase_velocity_residual_fractions_by_wavelength: (number | null)[][];
}

/** The comparison along `mode`'s axis: its values, and the three grids on them. */
function along(comparison: ComparisonGrids, mode: "frequency" | "wavelength") {
  return mode === "frequency"
    ? {
        axisValues: comparison.frequencies_hz,
        observed: comparison.observed_phase_velocities_by_frequency_m_per_s,
        predicted: comparison.predicted_phase_velocities_by_frequency_m_per_s,
        residual: comparison.phase_velocity_residual_fractions_by_frequency,
      }
    : {
        axisValues: comparison.wavelengths_m,
        observed: comparison.observed_phase_velocities_by_wavelength_m_per_s,
        predicted: comparison.predicted_phase_velocities_by_wavelength_m_per_s,
        residual: comparison.phase_velocity_residual_fractions_by_wavelength,
      };
}

/** `text` written up the canvas, centred on (x, centreY): on two lines when longer than `room`. */
function verticalLabel(ctx: CanvasRenderingContext2D, text: string, x: number, centreY: number, room: number) {
  ctx.save();
  ctx.translate(x, centreY);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  if (ctx.measureText(text).width <= room) {
    ctx.fillText(text, 0, 0);
  } else {
    // Split at the space nearest the middle; the first line left of the second.
    const words = text.split(" ");
    let best = 1;
    for (let k = 1; k < words.length; k++) {
      const gap = Math.abs(words.slice(0, k).join(" ").length - text.length / 2);
      if (gap < Math.abs(words.slice(0, best).join(" ").length - text.length / 2)) best = k;
    }
    ctx.fillText(words.slice(0, best).join(" "), 0, -14);
    ctx.fillText(words.slice(best).join(" "), 0, 0);
  }
  ctx.restore();
}

const MARGIN_LEFT_PX = 60, MARGIN_RIGHT_PX = 130, MARGIN_TOP_PX = 16, MARGIN_BOTTOM_PX = 40, PANEL_GAP = 30;
const PLOT_H = 130;
const BASE_W = 830; // the drawing's width until its card is measured
const FONT = CANVAS_FONT;
const TOTAL_H = MARGIN_TOP_PX + 3 * PLOT_H + 2 * PANEL_GAP + MARGIN_BOTTOM_PX;
// The three panels share their axes: a zoom in one zooms them all. Each has
// its own ticks, in the gap under it and the margin left of it.
function panels(plotW: number): PlotRect[] {
  return [0, 1, 2].map((i) => ({
    left: MARGIN_LEFT_PX,
    top: MARGIN_TOP_PX + i * (PLOT_H + PANEL_GAP),
    width: plotW,
    height: PLOT_H,
    xAxis: i < 2 ? PANEL_GAP : MARGIN_BOTTOM_PX,
    yAxis: MARGIN_LEFT_PX,
  }));
}

// Observed/predicted/residual pseudo-sections stacked vertically, like
// sigpipe's `plot_pseudo_section_comparison`: obs+pred share one scale, in the
// other pseudo-sections' cividis, so they're directly comparable; residual uses
// a symmetric bwr scale.
export function PseudoSectionComparisonCanvas({
  comparison,
  velocityLabel,
  mode = "frequency",
  marker,
  onPick,
}: {
  comparison: ComparisonGrids;
  velocityLabel: string;
  /** The vertical axis: frequency, up, or wavelength, down like a depth (as a pseudo-section's). */
  mode?: "frequency" | "wavelength";
  // A position to mark down the panels (the selected window), and what a click on a column
  // (not a zoom's drag) selects: its position.
  marker?: number;
  onPick?: (positionM: number) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  const palette = useMemo(() => canvasPalette(theme), [theme]);
  const [containerRef, containerWidth] = useContainerWidth<HTMLDivElement>();
  // As wide as its card, the text at its own size.
  const TOTAL_W = Math.max(480, Math.round(containerWidth || BASE_W));
  const PLOT_W = TOTAL_W - MARGIN_LEFT_PX - MARGIN_RIGHT_PX;
  const PANELS = panels(PLOT_W);
  const scale = 1;
  const { pos: hoverPos, onMouseMove, onMouseLeave } = useCanvasHover(scale);

  // The full view; a switch between the axes starts from it again.
  const invertY = mode === "wavelength";
  const firstPositionM = comparison.positions_m[0];
  const positionExtentM = comparison.positions_m[comparison.positions_m.length - 1] - firstPositionM || 1;
  const axisValues = along(comparison, mode).axisValues;
  const firstAxisValue = axisValues[0];
  const axisExtent = axisValues[axisValues.length - 1] - firstAxisValue || 1;
  const zoom = useZoom({
    extent: { x: [firstPositionM, firstPositionM + positionExtentM], y: [firstAxisValue, firstAxisValue + axisExtent] },
    plots: PANELS,
    width: TOTAL_W,
    height: TOTAL_H,
    yDown: invertY,
    resetKey: mode,
    canvas: canvasRef,
  });
  // The positions and frequencies (or wavelengths) on show, in all three panels.
  const [viewMinPositionM, viewMaxPositionM] = zoom.view.x;
  const [viewMinAxisValue, viewMaxAxisValue] = zoom.view.y;

  const hover = useMemo(() => {
    if (!hoverPos) return null;
    if (hoverPos.x < MARGIN_LEFT_PX || hoverPos.x > MARGIN_LEFT_PX + PLOT_W) return null;

    const { positions_m: positionsM } = comparison;
    const { axisValues: ys, observed, predicted, residual } = along(
      comparison,
      mode,
    );

    const top1 = MARGIN_TOP_PX;
    const top2 = top1 + PLOT_H + PANEL_GAP;
    const top3 = top2 + PLOT_H + PANEL_GAP;

    let top: number;
    let grid: (number | null)[][];
    let label: string;
    // The residuals are fractions, written in percents.
    let writtenPerValue = 1;
    if (hoverPos.y >= top1 && hoverPos.y <= top1 + PLOT_H) {
      top = top1;
      grid = observed;
      label = `Picked ${velocityLabel.toLowerCase()}`;
    } else if (hoverPos.y >= top2 && hoverPos.y <= top2 + PLOT_H) {
      top = top2;
      grid = predicted;
      label = `Modelled ${velocityLabel.toLowerCase()}`;
    } else if (hoverPos.y >= top3 && hoverPos.y <= top3 + PLOT_H) {
      top = top3;
      grid = residual;
      label = "Residual (%)";
      writtenPerValue = 100;
    } else {
      return null;
    }

    const positionM = viewMinPositionM + ((hoverPos.x - MARGIN_LEFT_PX) / PLOT_W) * (viewMaxPositionM - viewMinPositionM);
    const hoveredAxisValue = invertY
      ? viewMinAxisValue + ((hoverPos.y - top) / PLOT_H) * (viewMaxAxisValue - viewMinAxisValue)
      : viewMinAxisValue + ((top + PLOT_H - hoverPos.y) / PLOT_H) * (viewMaxAxisValue - viewMinAxisValue);

    const positionIndex = nearestIndex(positionsM, positionM);
    const axisIndex = nearestIndex(ys, hoveredAxisValue);
    const value = grid[positionIndex]?.[axisIndex] ?? null;

    return {
      px: hoverPos.x * scale,
      py: hoverPos.y * scale,
      tip: {
        title: `xmid ${positionsM[positionIndex].toFixed(2)} m`,
        values: `${ys[axisIndex].toFixed(2)} ${invertY ? "m" : "Hz"}; ${
          value === null ? "—" : withUnit(label, (writtenPerValue * value).toFixed(1))
        }`,
      },
    };
  }, [hoverPos, comparison, mode, invertY, velocityLabel, scale, PLOT_W, viewMinPositionM, viewMaxPositionM, viewMinAxisValue, viewMaxAxisValue]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const renderScale = dpr * scale;
    canvas.width = Math.round(TOTAL_W * renderScale);
    canvas.height = Math.round(TOTAL_H * renderScale);
    canvas.style.width = TOTAL_W * scale + "px";
    canvas.style.height = TOTAL_H * scale + "px";
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(renderScale, 0, 0, renderScale, 0, 0);
    ctx.clearRect(0, 0, TOTAL_W, TOTAL_H);
    ctx.font = FONT;

    const { positions_m: positionsM } = comparison;
    const { axisValues: ys, observed, predicted, residual } = along(
      comparison,
      mode,
    );
    const positionCount = positionsM.length;
    const axisValueCount = ys.length;
    const minAxisValue = ys[0];
    const maxAxisValue = ys[ys.length - 1];
    const axisSpan = maxAxisValue - minAxisValue || 1;

    const minPositionM = positionsM[0];
    const maxPositionM = positionsM[positionCount - 1];

    const xOf = (positionM: number) =>
      MARGIN_LEFT_PX + ((positionM - viewMinPositionM) / (viewMaxPositionM - viewMinPositionM)) * PLOT_W;

    // Cell boundaries clipped to the actual position range
    const cellEdges: number[] = new Array(positionCount + 1);

    cellEdges[0] = minPositionM;
    cellEdges[positionCount] = maxPositionM;

    for (let i = 1; i < positionCount; i++) {
      cellEdges[i] = (positionsM[i - 1] + positionsM[i]) / 2;
    }

    // Only the cells on show, the same in the three panels: a column's rows
    // run from rowTop at the top (the highest frequency, or the shortest
    // wavelength) to rowBottom, and each panel's edges clip those they cut
    // through. The image's rows are the data's entries bottom up for
    // frequencies, top down for wavelengths.
    const [firstColumn, endColumn] = visibleColumns(cellEdges, viewMinPositionM, viewMaxPositionM);
    const rowTop = invertY ? minAxisValue : minAxisValue + axisSpan;
    const rowBottom = invertY ? minAxisValue + axisSpan : minAxisValue;
    const [firstRow, endRow] = visibleCells(axisValueCount, rowTop, rowBottom, viewMinAxisValue, viewMaxAxisValue);
    const [firstEntry, endEntry] = invertY ? [firstRow, endRow] : [axisValueCount - endRow, axisValueCount - firstRow];

    // The colour scales span the values on show: all of them in the full
    // view, those in the window when zoomed.
    const merge = (a: [number, number] | null, b: [number, number] | null): [number, number] | null =>
      a && b ? [Math.min(a[0], b[0]), Math.max(a[1], b[1])] : (a ?? b);
    // Obs and pred share one color scale so the two panels are directly comparable.
    const [minVelocityMPerS, maxVelocityMPerS] =
      merge(valueRange(observed, firstColumn, endColumn, firstEntry, endEntry), valueRange(predicted, firstColumn, endColumn, firstEntry, endEntry)) ??
      merge(valueRange(observed, 0, positionCount, 0, axisValueCount), valueRange(predicted, 0, positionCount, 0, axisValueCount)) ??
      [0, 1];
    // The residuals' scale stays symmetric about zero.
    const residuals = valueRange(residual, firstColumn, endColumn, firstEntry, endEntry) ?? valueRange(residual, 0, positionCount, 0, axisValueCount);
    const residualLimit = (residuals && Math.max(Math.abs(residuals[0]), Math.abs(residuals[1]))) || 1;

    function drawPanel(
      ctx: CanvasRenderingContext2D,
      top: number,
      grid: (number | null)[][],
      minValue: number,
      maxValue: number,
      colormap: (t: number) => [number, number, number],
      legendLabel: string,
      // The colour bar's values as written: velocities whole, as a pseudo-section's, residuals (a
      // fraction) in percents to 0.1.
      writtenPerValue: number,
      decimals: number,
    ) {
      const valueSpan = maxValue - minValue || 1;
      const yOf = (axisValue: number) =>
        invertY ? top + ((axisValue - viewMinAxisValue) / (viewMaxAxisValue - viewMinAxisValue)) * PLOT_H : top + PLOT_H - ((axisValue - viewMinAxisValue) / (viewMaxAxisValue - viewMinAxisValue)) * PLOT_H;

      const yTop = yOf(rowTop + (firstRow / axisValueCount) * (rowBottom - rowTop));
      const yBottom = yOf(rowTop + (endRow / axisValueCount) * (rowBottom - rowTop));
      ctx.save();
      ctx.beginPath();
      ctx.rect(MARGIN_LEFT_PX, top, PLOT_W, PLOT_H);
      ctx.clip();
      for (let i = firstColumn; i < endColumn && endRow > firstRow; i++) {
        const xLeft = xOf(cellEdges[i]);
        const xRight = xOf(cellEdges[i + 1]);
        const columnCanvas = document.createElement("canvas");
        columnCanvas.width = 1;
        columnCanvas.height = axisValueCount;
        const columnContext = columnCanvas.getContext("2d");
        if (!columnContext) continue;
        const imageData = columnContext.createImageData(1, axisValueCount);
        for (let j = 0; j < axisValueCount; j++) {
          const value = grid[i][j];
          const y = invertY ? j : axisValueCount - 1 - j;
          const byteIndex = y * 4;
          if (value === null) {
            imageData.data[byteIndex + 3] = 0;
            continue;
          }
          const [r, g, b] = colormap((value - minValue) / valueSpan);
          imageData.data[byteIndex] = r;
          imageData.data[byteIndex + 1] = g;
          imageData.data[byteIndex + 2] = b;
          imageData.data[byteIndex + 3] = 255;
        }
        columnContext.putImageData(imageData, 0, 0);
        ctx.drawImage(columnCanvas, 0, firstRow, 1, endRow - firstRow, xLeft, yTop, Math.max(1, xRight - xLeft), yBottom - yTop);
      }
      ctx.restore();
      if (marker !== undefined && marker >= viewMinPositionM && marker <= viewMaxPositionM) drawMarker(ctx, xOf(marker), top, top + PLOT_H);

      ctx.strokeStyle = palette.axis;
      ctx.lineWidth = 1;
      ctx.strokeRect(MARGIN_LEFT_PX, top, PLOT_W, PLOT_H);

      ctx.fillStyle = palette.tick;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      const axisTickCount = 4;
      const axisDecimals = tickDecimals((viewMaxAxisValue - viewMinAxisValue) / axisTickCount, 1);
      for (const axisValue of evenTicks(viewMinAxisValue, viewMaxAxisValue, axisTickCount)) {
        const py = yOf(axisValue);
        ctx.beginPath();
        ctx.moveTo(MARGIN_LEFT_PX - 4, py);
        ctx.lineTo(MARGIN_LEFT_PX, py);
        ctx.stroke();
        ctx.fillText(axisValue.toFixed(axisDecimals), MARGIN_LEFT_PX - 7, py);
      }

      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const { positionM, label } of positionTicks(positionsM, viewMinPositionM, viewMaxPositionM)) {
        const x = xOf(positionM);
        ctx.beginPath();
        ctx.moveTo(x, top + PLOT_H);
        ctx.lineTo(x, top + PLOT_H + 4);
        ctx.stroke();
        ctx.fillText(label, x, top + PLOT_H + 6);
      }

      // color legend — offscreen image + drawImage, like the pcolormesh
      // columns above, to avoid antialiasing seams from per-row fillRect.
      const legendX = MARGIN_LEFT_PX + PLOT_W + 20;
      const legendWidth = 14;
      const legendRowCount = 256;
      const legendCanvas = document.createElement("canvas");
      legendCanvas.width = 1;
      legendCanvas.height = legendRowCount;
      const legendContext = legendCanvas.getContext("2d");
      if (legendContext) {
        const legendImageData = legendContext.createImageData(1, legendRowCount);
        for (let py = 0; py < legendRowCount; py++) {
          const t = 1 - py / (legendRowCount - 1);
          const [r, g, b] = colormap(t);
          const byteIndex = py * 4;
          legendImageData.data[byteIndex] = r;
          legendImageData.data[byteIndex + 1] = g;
          legendImageData.data[byteIndex + 2] = b;
          legendImageData.data[byteIndex + 3] = 255;
        }
        legendContext.putImageData(legendImageData, 0, 0);
        ctx.drawImage(legendCanvas, 0, 0, 1, legendRowCount, legendX, top, legendWidth, PLOT_H);
      }
      ctx.strokeStyle = palette.axis;
      ctx.strokeRect(legendX, top, legendWidth, PLOT_H);
      ctx.fillStyle = palette.tick;
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      const legendTickCount = 4;
      for (let i = 0; i <= legendTickCount; i++) {
        const value = minValue + (i / legendTickCount) * valueSpan;
        const py = top + PLOT_H - (i / legendTickCount) * PLOT_H;
        ctx.fillText((writtenPerValue * value).toFixed(decimals), legendX + legendWidth + 6, py);
      }

      ctx.fillStyle = palette.title;
      verticalLabel(ctx, legendLabel, TOTAL_W - 6, top + PLOT_H / 2, PLOT_H - 8);
      verticalLabel(ctx, invertY ? "Wavelength (m)" : "Frequency (Hz)", 16, top + PLOT_H / 2, PLOT_H - 8);
    }

    const top1 = MARGIN_TOP_PX;
    const top2 = top1 + PLOT_H + PANEL_GAP;
    const top3 = top2 + PLOT_H + PANEL_GAP;

    drawPanel(ctx, top1, observed, minVelocityMPerS, maxVelocityMPerS, cividis, `Picked ${velocityLabel.toLowerCase()}`, 1, 0);
    drawPanel(ctx, top2, predicted, minVelocityMPerS, maxVelocityMPerS, cividis, `Modelled ${velocityLabel.toLowerCase()}`, 1, 0);
    drawPanel(ctx, top3, residual, -residualLimit, residualLimit, bwr, "Residual (%)", 100, 1);

    ctx.fillStyle = palette.title;
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText("Position (m)", MARGIN_LEFT_PX + PLOT_W / 2, TOTAL_H - 4);
  }, [comparison, mode, invertY, velocityLabel, palette, scale, TOTAL_W, PLOT_W, viewMinPositionM, viewMaxPositionM, viewMinAxisValue, viewMaxAxisValue, marker]);

  const click = useClick(
    TOTAL_W,
    TOTAL_H,
    onPick &&
      ((x, y) => {
        const inside = PANELS.some(
          (panel) => x >= panel.left && x <= panel.left + panel.width && y >= panel.top && y <= panel.top + panel.height,
        );
        if (!inside) return;
        const positionsM = comparison.positions_m;
        onPick(positionsM[nearestIndex(positionsM, viewMinPositionM + ((x - MARGIN_LEFT_PX) / PLOT_W) * (viewMaxPositionM - viewMinPositionM))]);
      }),
    zoom.onMouseDown,
  );

  return (
    <div ref={containerRef} style={{ width: "100%", position: "relative" }}>
      <canvas
        ref={canvasRef}
        style={{ display: "block", cursor: zoom.cursorAt(hoverPos) }}
        onMouseMove={onMouseMove}
        onMouseLeave={onMouseLeave}
        onMouseDown={click.onMouseDown}
        onClick={click.onClick}
      />
      <ZoomSelection box={zoom.selection} />
      {hover && <HoverTooltip x={hover.px} y={hover.py} tip={hover.tip} />}
    </div>
  );
}
