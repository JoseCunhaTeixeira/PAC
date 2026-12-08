import { useEffect, useMemo, useRef } from "react";
import { cividis } from "./colormaps";
import { HoverTooltip } from "./HoverTooltip";
import { Badge } from "./kit";
import { CANVAS_FONT, canvasPalette, useTheme } from "../theme";
import { nearestIndex, useCanvasHover } from "./useCanvasHover";
import { drawMarker, useClick } from "./sectionPick";
import { useContainerWidth } from "./useContainerWidth";
import {
  evenTicks,
  positionTicks,
  tickDecimals,
  useZoom,
  valueRange,
  visibleCells,
  visibleColumns,
} from "./useZoom";
import { ZoomSelection } from "./ZoomOverlay";
import { modeName, WAVE_TYPE, type WaveType } from "./modes";

/** A mode's phase velocities along the line, of one wave. */
export interface PseudoSection {
  wave_type: WaveType;
  mode: number;
  positions_m: number[];
  frequencies_hz: number[];
  phase_velocities_by_frequency_m_per_s: (number | null)[][];
  wavelengths_m: number[];
  phase_velocities_by_wavelength_m_per_s: (number | null)[][];
}

const MARGIN_LEFT_PX = 60, MARGIN_RIGHT_PX = 120, MARGIN_TOP_PX = 16, MARGIN_BOTTOM_PX = 40;
const BASE_W = 820; // the drawing's width until its card is measured
const FONT = CANVAS_FONT;

/** A mode's pseudo-section's head, alike on every page: its name (rayleigh_0, rayleigh_1…: PAC's
 * lines are of Rayleigh waves), and on how many of the positions it is drawn. */
export function ModeHead({
  mode,
  count,
  total,
  unit,
}: {
  mode: number;
  count?: number;
  total: number;
  unit: string;
}) {
  return (
    <div className="section-label">
      <strong>{modeName(WAVE_TYPE, mode)}</strong>
      {count !== undefined && total > 0 && (
        <Badge tone={count === total ? "ok" : "neutral"}>
          {count}/{total} {unit}
        </Badge>
      )}
    </div>
  );
}

export function PseudoSectionCanvas({
  section,
  mode,
  height = 320,
  marker,
  onPick,
}: {
  section: PseudoSection;
  mode: "frequency" | "wavelength";
  height?: number;
  // A position to mark down the section (the selected window), and what a click on a column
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
  const scale = 1;
  const PLOT_H = height;
  const TOTAL_H = MARGIN_TOP_PX + PLOT_H + MARGIN_BOTTOM_PX;
  const { pos: hoverPos, onMouseMove, onMouseLeave } = useCanvasHover(scale);

  // The full view. Wavelengths run down like depths, frequencies up; a
  // switch between the two starts from the full view again.
  const firstPositionM = section.positions_m[0];
  const positionExtentM = section.positions_m[section.positions_m.length - 1] - firstPositionM || 1;
  const fullAxisValues = mode === "frequency" ? section.frequencies_hz : section.wavelengths_m;
  const firstAxisValue = fullAxisValues[0];
  const axisExtent = fullAxisValues[fullAxisValues.length - 1] - firstAxisValue || 1;
  const zoom = useZoom({
    extent: { x: [firstPositionM, firstPositionM + positionExtentM], y: [firstAxisValue, firstAxisValue + axisExtent] },
    plots: [{ left: MARGIN_LEFT_PX, top: MARGIN_TOP_PX, width: PLOT_W, height: PLOT_H, xAxis: MARGIN_BOTTOM_PX, yAxis: MARGIN_LEFT_PX }],
    width: TOTAL_W,
    height: TOTAL_H,
    yDown: mode === "wavelength",
    resetKey: mode,
    canvas: canvasRef,
  });
  // The positions and frequencies (or wavelengths) on show.
  const [viewMinPositionM, viewMaxPositionM] = zoom.view.x;
  const [viewMinAxisValue, viewMaxAxisValue] = zoom.view.y;

  const hover = useMemo(() => {
    if (!hoverPos) return null;
    if (
      hoverPos.x < MARGIN_LEFT_PX || hoverPos.x > MARGIN_LEFT_PX + PLOT_W ||
      hoverPos.y < MARGIN_TOP_PX || hoverPos.y > MARGIN_TOP_PX + PLOT_H
    ) {
      return null;
    }

    const axisValues = mode === "frequency" ? section.frequencies_hz : section.wavelengths_m;
    const velocitiesMPerS = mode === "frequency" ? section.phase_velocities_by_frequency_m_per_s : section.phase_velocities_by_wavelength_m_per_s;
    const yUnit = mode === "frequency" ? "Hz" : "m";
    const invertY = mode === "wavelength";
    const positionsM = section.positions_m;

    const positionM = viewMinPositionM + ((hoverPos.x - MARGIN_LEFT_PX) / PLOT_W) * (viewMaxPositionM - viewMinPositionM);
    const yValue = invertY
      ? viewMinAxisValue + ((hoverPos.y - MARGIN_TOP_PX) / PLOT_H) * (viewMaxAxisValue - viewMinAxisValue)
      : viewMinAxisValue + ((MARGIN_TOP_PX + PLOT_H - hoverPos.y) / PLOT_H) * (viewMaxAxisValue - viewMinAxisValue);

    const positionIndex = nearestIndex(positionsM, positionM);
    const axisIndex = nearestIndex(axisValues, yValue);
    const value = velocitiesMPerS[positionIndex]?.[axisIndex] ?? null;

    return {
      px: hoverPos.x * scale,
      py: hoverPos.y * scale,
      tip: {
        title: `xmid ${positionsM[positionIndex].toFixed(2)} m`,
        values: `${axisValues[axisIndex].toFixed(2)} ${yUnit}; ${value === null ? "—" : value.toFixed(1)} m/s`,
      },
    };
  }, [hoverPos, section, mode, scale, PLOT_H, PLOT_W, viewMinPositionM, viewMaxPositionM, viewMinAxisValue, viewMaxAxisValue]);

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

    const axisValues = mode === "frequency" ? section.frequencies_hz : section.wavelengths_m;
    const velocitiesMPerS = mode === "frequency" ? section.phase_velocities_by_frequency_m_per_s : section.phase_velocities_by_wavelength_m_per_s;
    const yLabel = mode === "frequency" ? "Frequency (Hz)" : "Wavelength (m)";
    const positionsM = section.positions_m;
    const positionCount = positionsM.length;
    const rowCount = axisValues.length;

    // Wavelength roughly tracks depth sensitivity, so unlike frequency it is
    // plotted like a depth axis: smaller (shallower) at the top, larger
    // (deeper) at the bottom — the reverse of the frequency orientation.
    const invertY = mode === "wavelength";
    const minAxisValue = axisValues[0];
    const maxAxisValue = axisValues[axisValues.length - 1];
    const axisSpan = maxAxisValue - minAxisValue || 1;
    const yOf = (y: number) =>
      invertY
        ? MARGIN_TOP_PX + ((y - viewMinAxisValue) / (viewMaxAxisValue - viewMinAxisValue)) * PLOT_H
        : MARGIN_TOP_PX + PLOT_H - ((y - viewMinAxisValue) / (viewMaxAxisValue - viewMinAxisValue)) * PLOT_H;

    // Plot exactly between min(position) and max(position)
    const minPositionM = positionsM[0];
    const maxPositionM = positionsM[positionCount - 1];

    const xOf = (positionM: number) =>
      MARGIN_LEFT_PX + ((positionM - viewMinPositionM) / (viewMaxPositionM - viewMinPositionM)) * PLOT_W;

    // Midpoint boundaries, clipped to plot limits
    const columnEdges: number[] = new Array(positionCount + 1);

    columnEdges[0] = minPositionM;
    columnEdges[positionCount] = maxPositionM;

    for (let i = 1; i < positionCount; i++) {
      columnEdges[i] = (positionsM[i - 1] + positionsM[i]) / 2;
    }

    // Only the cells on show: a column's rows run from rowTop at the top of
    // the plot to rowBottom, and the plot's edges clip those they cut through.
    const [firstColumn, endColumn] = visibleColumns(columnEdges, viewMinPositionM, viewMaxPositionM);
    const rowTop = invertY ? minAxisValue : minAxisValue + axisSpan;
    const rowBottom = invertY ? minAxisValue + axisSpan : minAxisValue;
    const [firstRow, endRow] = visibleCells(rowCount, rowTop, rowBottom, viewMinAxisValue, viewMaxAxisValue);
    const yTop = yOf(rowTop + (firstRow / rowCount) * (rowBottom - rowTop));
    const yBottom = yOf(rowTop + (endRow / rowCount) * (rowBottom - rowTop));

    // The colour scale spans the values on show: all of them in the full
    // view, those in the window when zoomed. The image's rows are the data's
    // entries top down for wavelengths, bottom up for frequencies.
    const [firstEntry, endEntry] = invertY ? [firstRow, endRow] : [rowCount - endRow, rowCount - firstRow];
    const [minVelocityMPerS, maxVelocityMPerS] =
      valueRange(velocitiesMPerS, firstColumn, endColumn, firstEntry, endEntry) || valueRange(velocitiesMPerS, 0, positionCount, 0, rowCount) || [0, 1];
    const velocitySpanMPerS = maxVelocityMPerS - minVelocityMPerS || 1;

    ctx.save();
    ctx.beginPath();
    ctx.rect(MARGIN_LEFT_PX, MARGIN_TOP_PX, PLOT_W, PLOT_H);
    ctx.clip();

    for (let i = firstColumn; i < endColumn && endRow > firstRow; i++) {
      const xLeft = xOf(columnEdges[i]);
      const xRight = xOf(columnEdges[i + 1]);

      const columnCanvas = document.createElement("canvas");
      columnCanvas.width = 1;
      columnCanvas.height = rowCount;

      const columnContext = columnCanvas.getContext("2d");
      if (!columnContext) continue;

      const imageData = columnContext.createImageData(1, rowCount);

      for (let j = 0; j < rowCount; j++) {
        const velocityMPerS = velocitiesMPerS[i][j];
        const y = invertY ? j : rowCount - 1 - j;
        const byteIndex = y * 4;

        if (velocityMPerS === null) {
          imageData.data[byteIndex + 3] = 0;
          continue;
        }

        const [r, g, b] = cividis((velocityMPerS - minVelocityMPerS) / velocitySpanMPerS);

        imageData.data[byteIndex] = r;
        imageData.data[byteIndex + 1] = g;
        imageData.data[byteIndex + 2] = b;
        imageData.data[byteIndex + 3] = 255;
      }

      columnContext.putImageData(imageData, 0, 0);

      ctx.drawImage(
        columnCanvas,
        0,
        firstRow,
        1,
        endRow - firstRow,
        xLeft,
        yTop,
        Math.max(1, xRight - xLeft),
        yBottom - yTop
      );
    }
    ctx.restore();
    if (marker !== undefined && marker >= viewMinPositionM && marker <= viewMaxPositionM) drawMarker(ctx, xOf(marker), MARGIN_TOP_PX, MARGIN_TOP_PX + PLOT_H);

    // axes
    ctx.strokeStyle = palette.axis;
    ctx.lineWidth = 1;
    ctx.font = FONT;
    ctx.strokeRect(MARGIN_LEFT_PX, MARGIN_TOP_PX, PLOT_W, PLOT_H);

    ctx.fillStyle = palette.tick;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const axisTickCount = 6;
    const yDecimals = tickDecimals((viewMaxAxisValue - viewMinAxisValue) / axisTickCount, 1);
    for (const y of evenTicks(viewMinAxisValue, viewMaxAxisValue, axisTickCount)) {
      const py = yOf(y);
      ctx.beginPath();
      ctx.moveTo(MARGIN_LEFT_PX - 4, py);
      ctx.lineTo(MARGIN_LEFT_PX, py);
      ctx.stroke();
      ctx.fillText(y.toFixed(yDecimals), MARGIN_LEFT_PX - 7, py);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const { positionM, label } of positionTicks(positionsM, viewMinPositionM, viewMaxPositionM)) {
      const x = xOf(positionM);
      ctx.beginPath();
      ctx.moveTo(x, MARGIN_TOP_PX + PLOT_H);
      ctx.lineTo(x, MARGIN_TOP_PX + PLOT_H + 4);
      ctx.stroke();
      ctx.fillText(label, x, MARGIN_TOP_PX + PLOT_H + 6);
    }

    // color legend — rendered through an offscreen image + drawImage (like
    // the pcolormesh columns above) rather than per-row fillRect, since
    // tiling many 1px fillRects leaves visible seams once the canvas is
    // rasterized at a non-integer scale (fractional container widths).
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
        const [r, g, b] = cividis(t);
        const byteIndex = py * 4;
        legendImageData.data[byteIndex] = r;
        legendImageData.data[byteIndex + 1] = g;
        legendImageData.data[byteIndex + 2] = b;
        legendImageData.data[byteIndex + 3] = 255;
      }
      legendContext.putImageData(legendImageData, 0, 0);
      ctx.drawImage(legendCanvas, 0, 0, 1, legendRowCount, legendX, MARGIN_TOP_PX, legendWidth, PLOT_H);
    }
    ctx.strokeStyle = palette.axis;
    ctx.strokeRect(legendX, MARGIN_TOP_PX, legendWidth, PLOT_H);
    ctx.fillStyle = palette.tick;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    const legendTickCount = 4;
    for (let i = 0; i <= legendTickCount; i++) {
      const legendVelocityMPerS = minVelocityMPerS + (i / legendTickCount) * velocitySpanMPerS;
      const py = MARGIN_TOP_PX + PLOT_H - (i / legendTickCount) * PLOT_H;
      ctx.fillText(legendVelocityMPerS.toFixed(0), legendX + legendWidth + 6, py);
    }

    ctx.fillStyle = palette.title;
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText("Position (m)", MARGIN_LEFT_PX + PLOT_W / 2, TOTAL_H - 4);
    ctx.save();
    ctx.translate(16, MARGIN_TOP_PX + PLOT_H / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(yLabel, 0, 0);
    ctx.restore();
    ctx.save();
    ctx.translate(TOTAL_W - 14, MARGIN_TOP_PX + PLOT_H / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.fillText("Phase velocity (m/s)", 0, 0);
    ctx.restore();
  }, [section, mode, PLOT_H, TOTAL_H, TOTAL_W, PLOT_W, palette, scale, viewMinPositionM, viewMaxPositionM, viewMinAxisValue, viewMaxAxisValue, marker]);

  const click = useClick(
    TOTAL_W,
    TOTAL_H,
    onPick &&
      ((x, y) => {
        if (x < MARGIN_LEFT_PX || x > MARGIN_LEFT_PX + PLOT_W || y < MARGIN_TOP_PX || y > MARGIN_TOP_PX + PLOT_H) return;
        const positionsM = section.positions_m;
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
