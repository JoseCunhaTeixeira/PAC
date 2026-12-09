import { useEffect, useMemo, useRef } from "react";
import { HoverTooltip } from "./HoverTooltip";
import { CANVAS_FONT, canvasPalette, useTheme } from "../theme";
import { nearestIndex, useCanvasHover } from "./useCanvasHover";
import { useContainerWidth } from "./useContainerWidth";
import { evenTicks, positionTicks, tickDecimals, useZoom, visibleCells, type PlotRect } from "./useZoom";
import { ZoomSelection } from "./ZoomOverlay";
import { drawMarker, useClick } from "./sectionPick";

/** sigpipe's PetroGrid: the soils (their names, "" outside a column's model) and coordination
 * numbers (null outside) by position and elevation, and each column's water table's elevation. */
export interface PetroGrid {
  positions_m: number[];
  elevations_m: number[];
  soil_names: string[][];
  coordination_numbers: (number | null)[][];
  water_table_elevations_m: number[];
}

/** PAC's PetroGridPlot: a run's soils along the line (`grid`) and their legend (`soil_colors`:
 * each soil's colour as sigpipe's figures draw it, in the legend's order). */
export interface PetroGridPlot {
  grid: PetroGrid;
  soil_colors: Record<string, string>;
}

// matplotlib's tab10/tab20 categorical palettes, as in sigpipe's
// dataio.plot_config.n_value_colors (tab10 for <=10 distinct values, else
// tab20), so N-value colors match sigpipe's own plots too.
const TAB10 = [
  "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
  "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
];
const TAB20 = [
  "#1f77b4", "#aec7e8", "#ff7f0e", "#ffbb78", "#2ca02c", "#98df8a",
  "#d62728", "#ff9896", "#9467bd", "#c5b0d5", "#8c564b", "#c49c94",
  "#e377c2", "#f7b6d2", "#7f7f7f", "#c7c7c7", "#bcbd22", "#dbdb8d",
  "#17becf", "#9edae5",
];

/** An N value (a coordination number) as said on hover: whole, or smoothed along the line, to a
 * tenth. */
function coordinationNumberText(coordinationNumber: number | null): string {
  if (coordinationNumber === null) return "—";
  return Number.isInteger(coordinationNumber) ? String(coordinationNumber) : coordinationNumber.toFixed(1);
}

function coordinationNumberColors(values: number[]): Record<number, string> {
  const sorted = Array.from(new Set(values.map((value) => Math.round(value)))).sort((a, b) => a - b);
  const palette = sorted.length <= 10 ? TAB10 : TAB20;
  const out: Record<number, string> = {};
  sorted.forEach((classValue, i) => {
    out[classValue] = palette[i % palette.length];
  });
  return out;
}

const MARGIN_LEFT_PX = 60, MARGIN_RIGHT_PX = 130, MARGIN_TOP_PX = 16, MARGIN_BOTTOM_PX = 40, PANEL_GAP = 40, LEGEND_ITEM_H = 18;
const PLOT_H = 170;
const BASE_W = 830; // the drawing's width until its card is measured
const FONT = CANVAS_FONT;
const TOTAL_H = MARGIN_TOP_PX + 2 * PLOT_H + PANEL_GAP + MARGIN_BOTTOM_PX;
// The two panels share their axes: a zoom in one zooms both. Each has its
// elevation ticks on the left; the position ticks are under the lower one only.
function panels(plotW: number): PlotRect[] {
  return [0, 1].map((i) => ({
    left: MARGIN_LEFT_PX,
    top: MARGIN_TOP_PX + i * (PLOT_H + PANEL_GAP),
    width: plotW,
    height: PLOT_H,
    xAxis: i === 1 ? MARGIN_BOTTOM_PX : 0,
    yAxis: MARGIN_LEFT_PX,
  }));
}

// Soil-type and N-value depth section, like sigpipe's
// plot_petro_models_section (two stacked panels, water table as a dashed
// step per position on both panels) as an interactive canvas instead of a
// static plot.
export function PetroSectionCanvas({
  section,
  soilColors,
  marker,
  onPick,
}: {
  section: PetroGrid;
  /** Each soil's colour, sigpipe's (PetroGridPlot's soil_colors): the soils' legend, in order. */
  soilColors: Record<string, string>;
  // A position to mark down both panels (the selected window), and what a click on a column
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

  // The full view: positions left to right, elevations from the highest at
  // the top down.
  const firstPositionM = section.positions_m[0];
  const positionExtentM = section.positions_m[section.positions_m.length - 1] - firstPositionM || 1;
  const topElevationM = section.elevations_m[0];
  const elevationExtentM = topElevationM - section.elevations_m[section.elevations_m.length - 1] || 1;
  const zoom = useZoom({
    extent: { x: [firstPositionM, firstPositionM + positionExtentM], y: [topElevationM - elevationExtentM, topElevationM] },
    plots: PANELS,
    width: TOTAL_W,
    height: TOTAL_H,
    canvas: canvasRef,
  });
  // The positions and elevations on show, in both panels.
  const [viewMinPositionM, viewMaxPositionM] = zoom.view.x;
  const [viewMinElevationM, viewMaxElevationM] = zoom.view.y;

  const colorsByCoordinationNumber = useMemo(() => {
    const values = section.coordination_numbers.flatMap((row) => row.filter((value): value is number => value !== null));
    return coordinationNumberColors(values);
  }, [section.coordination_numbers]);
  // A cell outside a column has no soil: its name "", none drawn.
  const soilNames = useMemo(
    () => section.soil_names.map((row) => row.map((name) => name || null)),
    [section.soil_names],
  );

  const hover = useMemo(() => {
    if (!hoverPos) return null;
    if (hoverPos.x < MARGIN_LEFT_PX || hoverPos.x > MARGIN_LEFT_PX + PLOT_W) return null;

    const { positions_m: positionsM, elevations_m: elevationsM } = section;

    const top1 = MARGIN_TOP_PX;
    const top2 = top1 + PLOT_H + PANEL_GAP;

    let panel: "soil" | "n";
    let top: number;
    if (hoverPos.y >= top1 && hoverPos.y <= top1 + PLOT_H) {
      panel = "soil";
      top = top1;
    } else if (hoverPos.y >= top2 && hoverPos.y <= top2 + PLOT_H) {
      panel = "n";
      top = top2;
    } else {
      return null;
    }

    const positionM = viewMinPositionM + ((hoverPos.x - MARGIN_LEFT_PX) / PLOT_W) * (viewMaxPositionM - viewMinPositionM);
    const elevationM = viewMaxElevationM - ((hoverPos.y - top) / PLOT_H) * (viewMaxElevationM - viewMinElevationM);

    const positionIndex = nearestIndex(positionsM, positionM);
    const elevationIndex = nearestIndex(elevationsM, elevationM);

    const value =
      panel === "soil"
        ? `${section.soil_names[positionIndex]?.[elevationIndex] || "—"}`
        : `N ${coordinationNumberText(section.coordination_numbers[positionIndex]?.[elevationIndex] ?? null)}`;

    return {
      px: hoverPos.x * scale,
      py: hoverPos.y * scale,
      tip: {
        title: `xmid ${positionsM[positionIndex].toFixed(2)} m`,
        values: `${elevationsM[elevationIndex].toFixed(2)} m; ${value}`,
      },
    };
  }, [hoverPos, section, scale, PLOT_W, viewMinPositionM, viewMaxPositionM, viewMinElevationM, viewMaxElevationM]);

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

    const { positions_m: positionsM, elevations_m: elevationsM } = section;
    const positionCount = positionsM.length;
    const elevationCount = elevationsM.length;

    const minElevationM = elevationsM[elevationsM.length - 1];
    const maxElevationM = elevationsM[0];
    const elevationSpanM = maxElevationM - minElevationM || 1;

    const minPositionM = positionsM[0];
    const maxPositionM = positionsM[positionCount - 1];
    const xOf = (positionM: number) => MARGIN_LEFT_PX + ((positionM - viewMinPositionM) / (viewMaxPositionM - viewMinPositionM)) * PLOT_W;

    const cellEdges: number[] = new Array(positionCount + 1);
    cellEdges[0] = minPositionM;
    cellEdges[positionCount] = maxPositionM;
    for (let i = 1; i < positionCount; i++) cellEdges[i] = (positionsM[i - 1] + positionsM[i]) / 2;

    function drawCategoricalPanel<T>(
      top: number,
      grid: (T | null)[][],
      colorOf: (value: T) => string,
    ) {
      const yOf = (elevationM: number) => top + ((viewMaxElevationM - elevationM) / (viewMaxElevationM - viewMinElevationM)) * PLOT_H;

      // Only the cells on show: a column's rows run from zMax at the top
      // down by zSpan, and the panel's edges clip those they cut through.
      const [firstRow, endRow] = visibleCells(elevationCount, maxElevationM, maxElevationM - elevationSpanM, viewMinElevationM, viewMaxElevationM);
      const yTop = yOf(maxElevationM - (firstRow / elevationCount) * elevationSpanM);
      const yBottom = yOf(maxElevationM - (endRow / elevationCount) * elevationSpanM);
      ctx!.save();
      ctx!.beginPath();
      ctx!.rect(MARGIN_LEFT_PX, top, PLOT_W, PLOT_H);
      ctx!.clip();
      ctx!.imageSmoothingEnabled = false;
      for (let i = 0; i < positionCount; i++) {
        if (endRow <= firstRow || cellEdges[i + 1] < viewMinPositionM || cellEdges[i] > viewMaxPositionM) continue;
        const xLeft = Math.round(xOf(cellEdges[i]));
        const xRight = Math.round(xOf(cellEdges[i + 1]));
        const columnCanvas = document.createElement("canvas");
        columnCanvas.width = 1;
        columnCanvas.height = elevationCount;
        const columnContext = columnCanvas.getContext("2d");
        if (!columnContext) continue;
        const imageData = columnContext.createImageData(1, elevationCount);
        for (let j = 0; j < elevationCount; j++) {
          const value = grid[i][j];
          const byteIndex = j * 4;
          if (value === null) {
            imageData.data[byteIndex + 3] = 0;
            continue;
          }
          const hex = colorOf(value);
          imageData.data[byteIndex] = parseInt(hex.slice(1, 3), 16);
          imageData.data[byteIndex + 1] = parseInt(hex.slice(3, 5), 16);
          imageData.data[byteIndex + 2] = parseInt(hex.slice(5, 7), 16);
          imageData.data[byteIndex + 3] = 255;
        }
        columnContext.putImageData(imageData, 0, 0);
        ctx!.drawImage(columnCanvas, 0, firstRow, 1, endRow - firstRow, xLeft, yTop, Math.max(1, xRight - xLeft), yBottom - yTop);
      }
      ctx!.imageSmoothingEnabled = true;
      ctx!.restore();

      ctx!.strokeStyle = palette.axis;
      ctx!.lineWidth = 1;
      ctx!.strokeRect(MARGIN_LEFT_PX, top, PLOT_W, PLOT_H);

      ctx!.fillStyle = palette.tick;
      ctx!.textAlign = "right";
      ctx!.textBaseline = "middle";
      const elevationTickCount = 5;
      const elevationDecimals = tickDecimals((viewMaxElevationM - viewMinElevationM) / elevationTickCount, 1);
      for (const elevationM of evenTicks(viewMinElevationM, viewMaxElevationM, elevationTickCount)) {
        const py = yOf(elevationM);
        ctx!.beginPath();
        ctx!.moveTo(MARGIN_LEFT_PX - 4, py);
        ctx!.lineTo(MARGIN_LEFT_PX, py);
        ctx!.stroke();
        ctx!.fillText(elevationM.toFixed(elevationDecimals), MARGIN_LEFT_PX - 7, py);
      }

      ctx!.save();
      ctx!.translate(16, top + PLOT_H / 2);
      ctx!.rotate(-Math.PI / 2);
      ctx!.textAlign = "center";
      ctx!.fillStyle = palette.title;
      ctx!.fillText("Elevation (m)", 0, 0);
      ctx!.restore();

      return { yOf, top };
    }

    // Water table as a dashed step, flat across each position's own cell
    // width (matching the piecewise-constant soil/N blocks) rather than a
    // continuous line interpolated between positions -- each position's
    // water table depth is its own discrete value, not a slope toward its
    // neighbors'.
    function drawWaterTable({ yOf, top }: { yOf: (elevationM: number) => number; top: number }) {
      ctx!.save();
      ctx!.beginPath();
      ctx!.rect(MARGIN_LEFT_PX, top, PLOT_W, PLOT_H);
      ctx!.clip();
      ctx!.strokeStyle = "darkblue";
      ctx!.lineWidth = 1.5;
      ctx!.setLineDash([5, 4]);
      ctx!.beginPath();
      for (let i = 0; i < positionCount; i++) {
        const xLeft = xOf(cellEdges[i]);
        const xRight = xOf(cellEdges[i + 1]);
        const y = yOf(section.water_table_elevations_m[i]);
        ctx!.moveTo(xLeft, y);
        ctx!.lineTo(xRight, y);
      }
      ctx!.stroke();
      ctx!.restore();
    }

    function drawWaterTableLegend(top: number, afterCount: number) {
      const legendX = MARGIN_LEFT_PX + PLOT_W + 16;
      const y = top + 8 + afterCount * LEGEND_ITEM_H;
      ctx!.save();
      ctx!.strokeStyle = "darkblue";
      ctx!.lineWidth = 1.5;
      ctx!.setLineDash([5, 4]);
      ctx!.beginPath();
      ctx!.moveTo(legendX, y);
      ctx!.lineTo(legendX + 12, y);
      ctx!.stroke();
      ctx!.restore();
      ctx!.fillStyle = palette.title;
      ctx!.textAlign = "left";
      ctx!.textBaseline = "middle";
      ctx!.fillText("Water table", legendX + 18, y);
    }

    const top1 = MARGIN_TOP_PX;
    const top2 = top1 + PLOT_H + PANEL_GAP;

    drawWaterTable(drawCategoricalPanel(top1, soilNames, (soil) => soilColors[soil] ?? "#999999"));
    drawWaterTable(
      drawCategoricalPanel(top2, section.coordination_numbers, (coordinationNumber) => colorsByCoordinationNumber[Math.round(coordinationNumber)] ?? "#999999"),
    );
    if (marker !== undefined && marker >= viewMinPositionM && marker <= viewMaxPositionM) {
      for (const top of [top1, top2]) drawMarker(ctx, xOf(marker), top, top + PLOT_H);
    }

    // x-axis ticks only on the bottom (N) panel.
    ctx.fillStyle = palette.tick;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const { positionM, label } of positionTicks(positionsM, viewMinPositionM, viewMaxPositionM)) {
      const x = xOf(positionM);
      ctx.beginPath();
      ctx.moveTo(x, top2 + PLOT_H);
      ctx.lineTo(x, top2 + PLOT_H + 4);
      ctx.stroke();
      ctx.fillText(label, x, top2 + PLOT_H + 6);
    }
    ctx.fillStyle = palette.title;
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText("Position (m)", MARGIN_LEFT_PX + PLOT_W / 2, TOTAL_H - 4);

    // Categorical legends: swatch + label, stacked vertically.
    function drawLegend(top: number, items: { color: string; label: string }[]) {
      const legendX = MARGIN_LEFT_PX + PLOT_W + 16;
      ctx!.textAlign = "left";
      ctx!.textBaseline = "middle";
      items.forEach((item, i) => {
        const y = top + 8 + i * LEGEND_ITEM_H;
        ctx!.fillStyle = item.color;
        ctx!.fillRect(legendX, y - 6, 12, 12);
        ctx!.strokeStyle = palette.axis;
        ctx!.strokeRect(legendX, y - 6, 12, 12);
        ctx!.fillStyle = palette.title;
        ctx!.fillText(item.label, legendX + 18, y);
      });
    }

    const soilItems = Object.entries(soilColors).map(([soil, color]) => ({ color, label: soil }));
    drawLegend(top1, soilItems);
    drawWaterTableLegend(top1, soilItems.length);

    // Object.entries on numeric-like keys always iterates ascending
    // regardless of insertion order, so colorsByCoordinationNumber's entries come out lowest N
    // first -- reversed here so the legend reads highest-N-at-top,
    // lowest-N-at-bottom (drawLegend draws top-to-bottom in array order).
    const coordinationNumberItems = Object.entries(colorsByCoordinationNumber)
      .map(([coordinationNumber, color]) => ({ color, label: `N = ${coordinationNumber}` }))
      .reverse();
    drawLegend(top2, coordinationNumberItems);
    drawWaterTableLegend(top2, coordinationNumberItems.length);
  }, [section, soilNames, soilColors, palette, scale, TOTAL_W, PLOT_W, colorsByCoordinationNumber, viewMinPositionM, viewMaxPositionM, viewMinElevationM, viewMaxElevationM, marker]);

  const click = useClick(
    TOTAL_W,
    TOTAL_H,
    onPick &&
      ((x, y) => {
        const inside = PANELS.some(
          (panel) => x >= panel.left && x <= panel.left + panel.width && y >= panel.top && y <= panel.top + panel.height,
        );
        if (!inside) return;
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
