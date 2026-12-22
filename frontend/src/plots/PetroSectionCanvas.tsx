import { useEffect, useMemo, useRef } from "react";
import { Plot } from "../kit/kit";
import { metresNumber, roundHalfToEven } from "../kit/numbers";
import { reading, type Readout } from "../kit/tips";
import { canvasPalette, useTheme } from "../theme";
import { nearestIndex, useCanvasHover } from "./useCanvasHover";
import {
  AXES,
  drawAxes,
  drawAxisTitles,
  SECTION_MARGINS,
  sectionHeight,
  sectionPanels,
  strokeWaterTable,
  WATER_TABLE_COLOUR,
} from "./plotDraw";
import { useContainerWidth } from "./useContainerWidth";
import { holds, useZoom, visibleCells, type PlotRect, type View } from "./useZoom";
import { ZoomSelection } from "./ZoomOverlay";
import { drawMarker, useClick } from "./sectionPick";
import type { SchemaPetroGrid as PetroGrid } from "../schema";
import { panelHeight, useLeastWidth, usePlotRoom } from "../kit/media";

/** What a soil's N is, as both apps' hovers say it (sigpipe's coordination_number). */
export const COORDINATION_NUMBER_TIP = "Contacts per grain (coordination number)";

/** An N value (a coordination number) as said on hover: whole, or smoothed along the profile, to a
 * tenth. */
function coordinationNumberText(coordinationNumber: number | null): string {
  if (coordinationNumber === null) return "—";
  return Number.isInteger(coordinationNumber) ? String(coordinationNumber) : coordinationNumber.toFixed(1);
}

const PANEL_GAP = 40;
const PANEL_H = 170; // a panel's height, but on a phone where the two share the room between its bars
const BASE_W = 830; // the drawing's width until its card is measured
// The two panels share their axes: a zoom in one zooms both. Each has its
// elevation ticks on the left; the position ticks are under the lower one only.
const panels = (plotW: number, plotH: number): PlotRect[] => sectionPanels(plotW, 2, plotH, PANEL_GAP, true);

// Soil-type and N-value depth section, like sigpipe's
// plot_petro_models_section (two stacked panels, water table as a dashed
// step per position on both panels) as an interactive canvas instead of a
// static plot.
export function PetroSectionCanvas({
  section,
  soilColors,
  coordinationNumberColors,
  marker,
  onPick,
}: {
  section: PetroGrid;
  /** Each soil's colour, sigpipe's (PetroGridPlot's soil_colors): the soils' legend, in order. */
  soilColors: Record<string, string>;
  /** Each N's colour, sigpipe's (PetroGridPlot's coordination_number_colors), by its class: its
   * nearest whole number, a half to the even one, as sigpipe classes it. */
  coordinationNumberColors: Record<string, string>;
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
  const TOTAL_W = Math.max(useLeastWidth(480), Math.round(containerWidth || BASE_W));
  const PLOT_W = TOTAL_W - SECTION_MARGINS.left - SECTION_MARGINS.right;
  const PLOT_H = panelHeight(PANEL_H, usePlotRoom(), sectionHeight(panels(PLOT_W, 0)), 2);
  const PANELS = panels(PLOT_W, PLOT_H);
  const TOTAL_H = sectionHeight(PANELS);
  const scale = 1;
  const { pos: hoverPos, onMouseMove, onMouseLeave, hoverAt } = useCanvasHover(scale);

  // The full view: positions left to right, elevations from the highest at
  // the top down.
  const firstPositionM = section.positions_m[0];
  const positionExtentM = section.positions_m[section.positions_m.length - 1] - firstPositionM || 1;
  const topElevationM = section.elevations_m[0];
  const elevationExtentM = topElevationM - section.elevations_m[section.elevations_m.length - 1] || 1;
  const extent = useMemo(
    (): View => ({ x: [firstPositionM, firstPositionM + positionExtentM], y: [topElevationM - elevationExtentM, topElevationM] }),
    [firstPositionM, positionExtentM, topElevationM, elevationExtentM],
  );
  const zoom = useZoom({ extent, plots: PANELS, width: TOTAL_W, height: TOTAL_H, canvas: canvasRef, xzSection: true, onTouchPoint: hoverAt });
  // The positions and elevations on show, in both panels.
  const [viewMinPositionM, viewMaxPositionM] = zoom.view.x;
  const [viewMinElevationM, viewMaxElevationM] = zoom.view.y;

  // A cell outside a column has no soil: its name "", none drawn.
  const soilNames = useMemo(
    () => section.soil_names.map((row) => row.map((name) => name || null)),
    [section.soil_names],
  );

  // What the pointer reads: the column's position, the cell's elevation, and its soil or its N.
  const readout = useMemo((): Readout | null => {
    if (!hoverPos) return null;
    if (hoverPos.x < SECTION_MARGINS.left || hoverPos.x > SECTION_MARGINS.left + PLOT_W) return null;

    const { positions_m: positionsM, elevations_m: elevationsM } = section;

    const [top1, top2] = panels(PLOT_W, PLOT_H).map((panel) => panel.top);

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

    const positionM = viewMinPositionM + ((hoverPos.x - SECTION_MARGINS.left) / PLOT_W) * (viewMaxPositionM - viewMinPositionM);
    const elevationM = viewMaxElevationM - ((hoverPos.y - top) / PLOT_H) * (viewMaxElevationM - viewMinElevationM);
    // Beside or under the section (the room its true scale leaves): nothing to read.
    if (!holds(extent, positionM, elevationM)) return null;

    const positionIndex = nearestIndex(positionsM, positionM);
    const elevationIndex = nearestIndex(elevationsM, elevationM);

    return [
      reading(AXES.position, metresNumber(positionsM[positionIndex])),
      reading(AXES.elevation, metresNumber(elevationsM[elevationIndex])),
      panel === "soil"
        ? section.soil_names[positionIndex]?.[elevationIndex] || "—"
        : `N ${coordinationNumberText(section.coordination_numbers[positionIndex]?.[elevationIndex] ?? null)}`,
    ];
  }, [hoverPos, section, PLOT_W, PLOT_H, viewMinPositionM, viewMaxPositionM, viewMinElevationM, viewMaxElevationM, extent]);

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

    const { positions_m: positionsM, elevations_m: elevationsM } = section;
    const positionCount = positionsM.length;
    const elevationCount = elevationsM.length;

    const minElevationM = elevationsM[elevationsM.length - 1];
    const maxElevationM = elevationsM[0];
    const elevationSpanM = maxElevationM - minElevationM || 1;

    const minPositionM = positionsM[0];
    const maxPositionM = positionsM[positionCount - 1];
    const xOf = (positionM: number) => SECTION_MARGINS.left + ((positionM - viewMinPositionM) / (viewMaxPositionM - viewMinPositionM)) * PLOT_W;

    const cellEdges: number[] = new Array(positionCount + 1);
    cellEdges[0] = minPositionM;
    cellEdges[positionCount] = maxPositionM;
    for (let i = 1; i < positionCount; i++) cellEdges[i] = (positionsM[i - 1] + positionsM[i]) / 2;

    function drawCategoricalPanel<T>(
      panel: PlotRect,
      grid: (T | null)[][],
      colorOf: (value: T) => string,
      positionsUnder: boolean,
    ) {
      const { top } = panel;
      const yOf = (elevationM: number) => top + ((viewMaxElevationM - elevationM) / (viewMaxElevationM - viewMinElevationM)) * PLOT_H;

      // Only the cells on show: a column's rows run from zMax at the top
      // down by zSpan, and the panel's edges clip those they cut through.
      const [firstRow, endRow] = visibleCells(elevationCount, maxElevationM, maxElevationM - elevationSpanM, viewMinElevationM, viewMaxElevationM);
      const yTop = yOf(maxElevationM - (firstRow / elevationCount) * elevationSpanM);
      const yBottom = yOf(maxElevationM - (endRow / elevationCount) * elevationSpanM);
      ctx!.save();
      ctx!.beginPath();
      ctx!.rect(SECTION_MARGINS.left, top, PLOT_W, PLOT_H);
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

      drawAxes(
        ctx!,
        panel,
        positionsUnder ? { view: [viewMinPositionM, viewMaxPositionM], at: xOf } : null,
        { view: [viewMinElevationM, viewMaxElevationM], at: yOf },
        palette,
      );
      drawAxisTitles(ctx!, panel, TOTAL_H, { y: AXES.elevation }, palette.title);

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
      ctx!.rect(SECTION_MARGINS.left, top, PLOT_W, PLOT_H);
      ctx!.clip();
      const steps = Array.from(
        { length: positionCount },
        (_, i) => [xOf(cellEdges[i]), xOf(cellEdges[i + 1]), yOf(section.water_table_elevations_m[i])] as const,
      );
      strokeWaterTable(ctx!, steps);
      ctx!.restore();
    }

    const [panel1, panel2] = panels(PLOT_W, PLOT_H);
    const [top1, top2] = [panel1.top, panel2.top];
    drawWaterTable(drawCategoricalPanel(panel1, soilNames, (soil) => soilColors[soil] ?? "#999999", false));
    drawWaterTable(
      drawCategoricalPanel(
        panel2,
        section.coordination_numbers,
        (coordinationNumber) => coordinationNumberColors[roundHalfToEven(coordinationNumber)] ?? "#999999",
        true,
      ),
    );
    if (marker !== undefined && marker >= viewMinPositionM && marker <= viewMaxPositionM) {
      for (const top of [top1, top2]) drawMarker(ctx, xOf(marker), top, top + PLOT_H);
    }

    drawAxisTitles(ctx, panel2, TOTAL_H, { x: AXES.position }, palette.title);

  }, [section, soilNames, soilColors, palette, scale, TOTAL_W, TOTAL_H, PLOT_W, PLOT_H, coordinationNumberColors, viewMinPositionM, viewMaxPositionM, viewMinElevationM, viewMaxElevationM, marker]);

  // Under the sections: each soil's colour, each N's (the highest first), and the water table.
  const legend = (
    <>
      {Object.entries(soilColors).map(([soil, color]) => (
        <span key={soil}>
          <i className="area" style={{ background: color }} />
          {soil}
        </span>
      ))}
      {Object.entries(coordinationNumberColors)
        .reverse()
        .map(([coordinationNumber, color]) => (
          <span key={`n${coordinationNumber}`}>
            <i className="area" style={{ background: color }} />
            N = {coordinationNumber}
          </span>
        ))}
      <span>
        <i className="dashed" style={{ color: WATER_TABLE_COLOUR }} />
        Water table
      </span>
    </>
  );

  const click = useClick(
    TOTAL_W,
    TOTAL_H,
    onPick &&
      ((x, y) => {
        const panel = PANELS.find(
          (one) => x >= one.left && x <= one.left + one.width && y >= one.top && y <= one.top + one.height,
        );
        if (!panel) return;
        const positionsM = section.positions_m;
        const positionM = viewMinPositionM + ((x - SECTION_MARGINS.left) / PLOT_W) * (viewMaxPositionM - viewMinPositionM);
        const elevationM = viewMaxElevationM - ((y - panel.top) / PLOT_H) * (viewMaxElevationM - viewMinElevationM);
        if (holds(extent, positionM, elevationM)) onPick(positionsM[nearestIndex(positionsM, positionM)]);
      }),
    zoom.onMouseDown,
  );

  return (
    <Plot readout={readout} legend={legend}>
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
