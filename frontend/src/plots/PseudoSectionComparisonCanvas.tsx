import { useEffect, useMemo, useRef } from "react";
import { COLOR_MAPS } from "./colormaps";
import { Plot } from "../kit/kit";
import { reading, type Readout } from "../kit/tips";
import { canvasPalette, useTheme } from "../theme";
import { nearestIndex, useCanvasHover } from "./useCanvasHover";
import { AXES, drawAxes, drawAxisTitles, drawColourBar, SECTION_MARGINS, sectionHeight, sectionPanels } from "./plotDraw";
import { useContainerWidth } from "./useContainerWidth";
import { useZoom, valueRange, visibleCells, visibleColumns, type PlotRect } from "./useZoom";
import { ZoomSelection } from "./ZoomOverlay";
import { drawMarker, useClick } from "./sectionPick";
import { metresNumber } from "../kit/numbers";
import type { SchemaComparisonGrids as ComparisonGrids } from "../schema";
import { useLeastWidth, usePlotRoom } from "../kit/media";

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

const PANEL_GAP = 50;
const PANEL_H = 130; // a panel's height, but on a phone where the three share the room between its bars
const BASE_W = 830; // the drawing's width until its card is measured
// The three panels share their axes: a zoom in one zooms them all. Each has
// its own ticks, in the gap under it and the margin left of it, and its colour
// bar above it, in the gap over it.
const panels = (plotW: number, plotH: number): PlotRect[] => sectionPanels(plotW, 3, plotH, PANEL_GAP);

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
  const TOTAL_W = Math.max(useLeastWidth(480), Math.round(containerWidth || BASE_W));
  const PLOT_W = TOTAL_W - SECTION_MARGINS.left - SECTION_MARGINS.right;
  const PLOT_H = Math.min(PANEL_H, Math.floor((usePlotRoom() - sectionHeight(panels(PLOT_W, 0))) / 3));
  const PANELS = panels(PLOT_W, PLOT_H);
  const TOTAL_H = sectionHeight(PANELS);
  const scale = 1;
  const { pos: hoverPos, onMouseMove, onMouseLeave, hoverAt } = useCanvasHover(scale);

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
    onTouchPoint: hoverAt,
  });
  // The positions and frequencies (or wavelengths) on show, in all three panels.
  const [viewMinPositionM, viewMaxPositionM] = zoom.view.x;
  const [viewMinAxisValue, viewMaxAxisValue] = zoom.view.y;

  // What the pointer reads: the column's position, the cell's frequency (or wavelength), and the
  // value of the panel under it (picked, modeled, or their residual).
  const readout = useMemo((): Readout | null => {
    if (!hoverPos) return null;
    if (hoverPos.x < SECTION_MARGINS.left || hoverPos.x > SECTION_MARGINS.left + PLOT_W) return null;

    const { positions_m: positionsM } = comparison;
    const { axisValues: ys, observed, predicted, residual } = along(
      comparison,
      mode,
    );

    const [top1, top2, top3] = panels(PLOT_W, PLOT_H).map((panel) => panel.top);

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
      label = `Modeled ${velocityLabel.toLowerCase()}`;
    } else if (hoverPos.y >= top3 && hoverPos.y <= top3 + PLOT_H) {
      top = top3;
      grid = residual;
      label = "Residual (%)";
      writtenPerValue = 100;
    } else {
      return null;
    }

    const positionM = viewMinPositionM + ((hoverPos.x - SECTION_MARGINS.left) / PLOT_W) * (viewMaxPositionM - viewMinPositionM);
    const hoveredAxisValue = invertY
      ? viewMinAxisValue + ((hoverPos.y - top) / PLOT_H) * (viewMaxAxisValue - viewMinAxisValue)
      : viewMinAxisValue + ((top + PLOT_H - hoverPos.y) / PLOT_H) * (viewMaxAxisValue - viewMinAxisValue);

    const positionIndex = nearestIndex(positionsM, positionM);
    const axisIndex = nearestIndex(ys, hoveredAxisValue);
    const value = grid[positionIndex]?.[axisIndex] ?? null;

    return [
      reading(AXES.position, metresNumber(positionsM[positionIndex])),
      reading(invertY ? AXES.wavelength : AXES.frequency, ys[axisIndex].toFixed(2)),
      reading(label, value === null ? "—" : (writtenPerValue * value).toFixed(1)),
    ];
  }, [hoverPos, comparison, mode, invertY, velocityLabel, PLOT_W, PLOT_H, viewMinPositionM, viewMaxPositionM, viewMinAxisValue, viewMaxAxisValue]);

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
      SECTION_MARGINS.left + ((positionM - viewMinPositionM) / (viewMaxPositionM - viewMinPositionM)) * PLOT_W;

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
      panel: PlotRect,
      grid: (number | null)[][],
      minValue: number,
      maxValue: number,
      colormap: (t: number) => [number, number, number],
      barTitle: string,
      // The colour bar's values as written: velocities whole, as a pseudo-section's, residuals (a
      // fraction) in percents to 0.1.
      writtenPerValue: number,
      decimals: number,
    ) {
      const { top } = panel;
      const valueSpan = maxValue - minValue || 1;
      const yOf = (axisValue: number) =>
        invertY ? top + ((axisValue - viewMinAxisValue) / (viewMaxAxisValue - viewMinAxisValue)) * PLOT_H : top + PLOT_H - ((axisValue - viewMinAxisValue) / (viewMaxAxisValue - viewMinAxisValue)) * PLOT_H;

      const yTop = yOf(rowTop + (firstRow / axisValueCount) * (rowBottom - rowTop));
      const yBottom = yOf(rowTop + (endRow / axisValueCount) * (rowBottom - rowTop));
      ctx.save();
      ctx.beginPath();
      ctx.rect(SECTION_MARGINS.left, top, PLOT_W, PLOT_H);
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

      drawAxes(ctx, panel, { view: [viewMinPositionM, viewMaxPositionM], at: xOf }, { view: [viewMinAxisValue, viewMaxAxisValue], at: yOf }, palette);
      drawColourBar(
        ctx,
        panel,
        colormap,
        barTitle,
        [(writtenPerValue * minValue).toFixed(decimals), (writtenPerValue * (minValue + valueSpan)).toFixed(decimals)],
        palette,
      );
      drawAxisTitles(ctx, panel, TOTAL_H, { y: invertY ? AXES.wavelength : AXES.frequency }, palette.title);
    }

    const [panel1, panel2, panel3] = panels(PLOT_W, PLOT_H);
    drawPanel(ctx, panel1, observed, minVelocityMPerS, maxVelocityMPerS, COLOR_MAPS.phase_velocity, `Picked ${velocityLabel.toLowerCase()}`, 1, 0);
    drawPanel(ctx, panel2, predicted, minVelocityMPerS, maxVelocityMPerS, COLOR_MAPS.phase_velocity, `Modeled ${velocityLabel.toLowerCase()}`, 1, 0);
    drawPanel(ctx, panel3, residual, -residualLimit, residualLimit, COLOR_MAPS.phase_velocity_residual, "Residual (%)", 100, 1);
    drawAxisTitles(ctx, panel3, TOTAL_H, { x: AXES.position }, palette.title);
  }, [comparison, mode, invertY, velocityLabel, palette, scale, TOTAL_W, TOTAL_H, PLOT_W, PLOT_H, viewMinPositionM, viewMaxPositionM, viewMinAxisValue, viewMaxAxisValue, marker]);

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
        onPick(positionsM[nearestIndex(positionsM, viewMinPositionM + ((x - SECTION_MARGINS.left) / PLOT_W) * (viewMaxPositionM - viewMinPositionM))]);
      }),
    zoom.onMouseDown,
  );

  return (
    <Plot readout={readout}>
      <div ref={containerRef} style={{ width: "100%", position: "relative" }}>
        <canvas
          ref={canvasRef}
          style={{ display: "block", cursor: zoom.cursorAt(hoverPos), touchAction: zoom.touchAction }}
          onMouseMove={onMouseMove}
          onMouseLeave={onMouseLeave}
          onMouseDown={click.onMouseDown}
          onClick={click.onClick}
        />
        <ZoomSelection box={zoom.selection} />
      </div>
    </Plot>
  );
}
