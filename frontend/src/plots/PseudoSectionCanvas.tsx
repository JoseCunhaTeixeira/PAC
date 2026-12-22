import { useEffect, useMemo, useRef } from "react";
import { COLOR_MAPS } from "./colormaps";
import { Badge, Plot } from "../kit/kit";
import { reading, type Readout } from "../kit/tips";
import { canvasPalette, useTheme } from "../theme";
import { nearestIndex, useCanvasHover } from "./useCanvasHover";
import { AXES, drawAxes, drawAxisTitles, drawColourBar, SECTION_MARGINS, sectionHeight, sectionPanels } from "./plotDraw";
import { drawMarker, useClick } from "./sectionPick";
import { useContainerWidth } from "./useContainerWidth";
import { useZoom, valueRange, visibleCells, visibleColumns } from "./useZoom";
import { ZoomSelection } from "./ZoomOverlay";
import { modeName, WAVE_TYPE } from "./modes";
import { metresNumber } from "../kit/numbers";
import type { SchemaPseudoSection as PseudoSection } from "../schema";
import { useLeastWidth, usePlotRoom } from "../kit/media";

const BASE_W = 820; // the drawing's width until its card is measured
// The pseudo-section's values, as its colour bar names them.
const PHASE_VELOCITY_AXIS = "Phase velocity (m/s)";

/** A mode's pseudo-section's head, alike on every page: its name (rayleigh_0, rayleigh_1…: PAC's
 * profiles are of Rayleigh waves), and on how many of the positions it is drawn. */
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
  const TOTAL_W = Math.max(useLeastWidth(480), Math.round(containerWidth || BASE_W));
  const PLOT_W = TOTAL_W - SECTION_MARGINS.left - SECTION_MARGINS.right;
  const scale = 1;
  const PLOT_H = Math.min(height, usePlotRoom() - SECTION_MARGINS.top - SECTION_MARGINS.bottom);
  const PANELS = sectionPanels(PLOT_W, 1, PLOT_H);
  const TOTAL_H = sectionHeight(PANELS);
  const { pos: hoverPos, onMouseMove, onMouseLeave, hoverAt } = useCanvasHover(scale);

  // The full view. Wavelengths run down like depths, frequencies up; a
  // switch between the two starts from the full view again.
  const firstPositionM = section.positions_m[0];
  const positionExtentM = section.positions_m[section.positions_m.length - 1] - firstPositionM || 1;
  const fullAxisValues = mode === "frequency" ? section.frequencies_hz : section.wavelengths_m;
  const firstAxisValue = fullAxisValues[0];
  const axisExtent = fullAxisValues[fullAxisValues.length - 1] - firstAxisValue || 1;
  const zoom = useZoom({
    extent: { x: [firstPositionM, firstPositionM + positionExtentM], y: [firstAxisValue, firstAxisValue + axisExtent] },
    plots: PANELS,
    width: TOTAL_W,
    height: TOTAL_H,
    yDown: mode === "wavelength",
    resetKey: mode,
    canvas: canvasRef,
    onTouchPoint: hoverAt,
  });
  // The positions and frequencies (or wavelengths) on show.
  const [viewMinPositionM, viewMaxPositionM] = zoom.view.x;
  const [viewMinAxisValue, viewMaxAxisValue] = zoom.view.y;

  // What the pointer reads: the column's position, the cell's frequency (or wavelength), its
  // phase velocity.
  const readout = useMemo((): Readout | null => {
    if (!hoverPos) return null;
    if (
      hoverPos.x < SECTION_MARGINS.left || hoverPos.x > SECTION_MARGINS.left + PLOT_W ||
      hoverPos.y < SECTION_MARGINS.top || hoverPos.y > SECTION_MARGINS.top + PLOT_H
    ) {
      return null;
    }

    const axisValues = mode === "frequency" ? section.frequencies_hz : section.wavelengths_m;
    const velocitiesMPerS = mode === "frequency" ? section.phase_velocities_by_frequency_m_per_s : section.phase_velocities_by_wavelength_m_per_s;
    const invertY = mode === "wavelength";
    const positionsM = section.positions_m;

    const positionM = viewMinPositionM + ((hoverPos.x - SECTION_MARGINS.left) / PLOT_W) * (viewMaxPositionM - viewMinPositionM);
    const yValue = invertY
      ? viewMinAxisValue + ((hoverPos.y - SECTION_MARGINS.top) / PLOT_H) * (viewMaxAxisValue - viewMinAxisValue)
      : viewMinAxisValue + ((SECTION_MARGINS.top + PLOT_H - hoverPos.y) / PLOT_H) * (viewMaxAxisValue - viewMinAxisValue);

    const positionIndex = nearestIndex(positionsM, positionM);
    const axisIndex = nearestIndex(axisValues, yValue);
    const value = velocitiesMPerS[positionIndex]?.[axisIndex] ?? null;

    return [
      reading(AXES.position, metresNumber(positionsM[positionIndex])),
      reading(mode === "frequency" ? AXES.frequency : AXES.wavelength, axisValues[axisIndex].toFixed(2)),
      reading(PHASE_VELOCITY_AXIS, value === null ? "—" : value.toFixed(1)),
    ];
  }, [hoverPos, section, mode, PLOT_H, PLOT_W, viewMinPositionM, viewMaxPositionM, viewMinAxisValue, viewMaxAxisValue]);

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
    const yLabel = mode === "frequency" ? AXES.frequency : AXES.wavelength;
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
        ? SECTION_MARGINS.top + ((y - viewMinAxisValue) / (viewMaxAxisValue - viewMinAxisValue)) * PLOT_H
        : SECTION_MARGINS.top + PLOT_H - ((y - viewMinAxisValue) / (viewMaxAxisValue - viewMinAxisValue)) * PLOT_H;

    // Plot exactly between min(position) and max(position)
    const minPositionM = positionsM[0];
    const maxPositionM = positionsM[positionCount - 1];

    const xOf = (positionM: number) =>
      SECTION_MARGINS.left + ((positionM - viewMinPositionM) / (viewMaxPositionM - viewMinPositionM)) * PLOT_W;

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
    ctx.rect(SECTION_MARGINS.left, SECTION_MARGINS.top, PLOT_W, PLOT_H);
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

        const [r, g, b] = COLOR_MAPS.phase_velocity((velocityMPerS - minVelocityMPerS) / velocitySpanMPerS);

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
    if (marker !== undefined && marker >= viewMinPositionM && marker <= viewMaxPositionM) drawMarker(ctx, xOf(marker), SECTION_MARGINS.top, SECTION_MARGINS.top + PLOT_H);

    const [panel] = sectionPanels(PLOT_W, 1, PLOT_H);
    drawAxes(ctx, panel, { view: [viewMinPositionM, viewMaxPositionM], at: xOf }, { view: [viewMinAxisValue, viewMaxAxisValue], at: yOf }, palette);
    drawColourBar(
      ctx,
      panel,
      COLOR_MAPS.phase_velocity,
      PHASE_VELOCITY_AXIS,
      [minVelocityMPerS.toFixed(0), (minVelocityMPerS + velocitySpanMPerS).toFixed(0)],
      palette,
    );
    drawAxisTitles(ctx, panel, TOTAL_H, { x: AXES.position, y: yLabel }, palette.title);
  }, [section, mode, PLOT_H, TOTAL_H, TOTAL_W, PLOT_W, palette, scale, viewMinPositionM, viewMaxPositionM, viewMinAxisValue, viewMaxAxisValue, marker]);

  const click = useClick(
    TOTAL_W,
    TOTAL_H,
    onPick &&
      ((x, y) => {
        if (x < SECTION_MARGINS.left || x > SECTION_MARGINS.left + PLOT_W || y < SECTION_MARGINS.top || y > SECTION_MARGINS.top + PLOT_H) return;
        const positionsM = section.positions_m;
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
