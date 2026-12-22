import { type ReactNode, useEffect, useMemo, useRef } from "react";
import { Plot } from "../kit/kit";
import { reading, type Readout } from "../kit/tips";
import { canvasPalette, useTheme } from "../theme";
import { nearestIndex, useCanvasHover } from "./useCanvasHover";
import { AXES, drawAxes, drawAxisTitles, drawColourBar, SECTION_MARGINS, sectionHeight, sectionPanels } from "./plotDraw";
import { useContainerWidth } from "./useContainerWidth";
import { holds, useZoom, valueRange, visibleCells, visibleColumns, type View, type ZoomLink } from "./useZoom";
import { ZoomSelection } from "./ZoomOverlay";
import { drawMarker, useClick } from "./sectionPick";
import type { SchemaSectionWindow as SectionWindow } from "../schema";
import { metresNumber, POSITION_MARGIN_M } from "../kit/numbers";
import { useLeastWidth, usePlotRoom } from "../kit/media";

const BASE_W = 820; // the drawing's width until its card is measured

// Module-level (not inline) so it's referentially stable across renders when
// callers don't override it, matching `colormap`'s default (cividis) --
// an inline arrow default would be a new function every render, forcing the
// hover/draw effects below to always see a "changed" dependency. Velocities
// whole, in m/s, as the pseudo-sections' colour bars write them.
const DEFAULT_FORMAT_VALUE = (value: number) => value.toFixed(0);

/** The depth the data inform, over a section: `informed_elevations_m`, per column of its grid,
 * the elevation down to which they do (smoothed across positions as the section is; null: not
 * known), and `windows`, what each window's own measures say, for the hover. */
export interface InformedOverlay {
  informed_elevations_m: (number | null)[];
  windows: SectionWindow[];
  // Per column, the elevation its models end at: the veil goes no deeper.
  floor_elevations_m?: number[];
}

/** What the hover says of `one`'s depth informed; null: nothing measured. */
function informedText(one: SectionWindow): string | null {
  if (one.informed_depth_m === null) return null;
  const metres = (value: number) => `${+value.toFixed(2)} m`;
  if (one.informed_depth_m >= one.max_depth_m - POSITION_MARGIN_M) return `Informed to ${metres(one.max_depth_m)} (its bottom)`;
  return one.informed_depth_m > 0 ? `Informed to ${metres(one.informed_depth_m)}` : "Not informed";
}

/** Below each column's informed elevation, the column veiled down to its floor (the section's
 * `bottom` without floor elevations): greyed (its colours' hue taken out, as the Vs profile's
 * grey band, never a colour of the scale), then lightened by the veil; a thin dashed line at that
 * elevation, joined from column to column (`edges`, the grid's columns). */
function drawInformed(
  ctx: CanvasRenderingContext2D,
  informedElevationsM: (number | null)[],
  floorElevationsM: number[] | undefined,
  edges: number[],
  xOf: (positionM: number) => number,
  yOf: (elevationM: number) => number,
  bottom: number,
  colours: { veil: string; informed: string },
) {
  const veil = () =>
    informedElevationsM.forEach((level, i) => {
      const floor = floorElevationsM?.[i] ?? bottom;
      if (level === null || level <= floor) return;
      const xLeft = Math.round(xOf(edges[i]));
      const xRight = Math.round(xOf(edges[i + 1]));
      const yLevel = yOf(level);
      ctx.fillRect(xLeft, yLevel, Math.max(1, xRight - xLeft), yOf(floor) - yLevel);
    });
  ctx.save();
  ctx.globalCompositeOperation = "saturation";
  ctx.fillStyle = "rgb(128, 128, 128)";
  veil();
  ctx.restore();
  ctx.fillStyle = colours.veil;
  veil();
  ctx.beginPath();
  let drawing = false;
  informedElevationsM.forEach((level, i) => {
    if (level === null) {
      drawing = false;
      return;
    }
    const y = yOf(level);
    if (drawing) ctx.lineTo(Math.round(xOf(edges[i])), y);
    else ctx.moveTo(Math.round(xOf(edges[i])), y);
    ctx.lineTo(Math.round(xOf(edges[i + 1])), y);
    drawing = true;
  });
  ctx.lineJoin = "round";
  // A faint halo in the veil's colour, then the line: seen over any colour of the section.
  ctx.strokeStyle = colours.veil;
  ctx.lineWidth = 2.2;
  ctx.stroke();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = colours.informed;
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.setLineDash([]);
}

export function VelocitySectionCanvas({
  positionsM,
  elevationsM,
  values,
  colorLabel,
  colormap,
  height = 320,
  formatValue = DEFAULT_FORMAT_VALUE,
  link,
  colorRange,
  marker,
  onPick,
  informed,
  legend,
}: {
  positionsM: number[];
  elevationsM: number[];
  values: (number | null)[][];
  colorLabel: string;
  colormap: (t: number) => [number, number, number];
  height?: number;
  // Values are typically Vs-scale (tens to thousands) but this canvas is
  // reused for other continuous fields too (e.g. shear modulus in GPa,
  // ~0.05-0.5) where the default 1-decimal formatting would round
  // everything to "0.0" -- callers with a different value scale should
  // override this.
  formatValue?: (value: number) => string;
  // One zoom with the sections of the same grid shown beside it (a Vs
  // section and its std): zooming or resetting one does both.
  link?: ZoomLink;
  // Ends of the colour scale the user fixed. An end left out follows the
  // data: all of it in the full view, the values on show when zoomed.
  colorRange?: { min?: number; max?: number };
  // A position to mark down the section (the selected window), and what a click on a column
  // (not a zoom's drag) selects: its position.
  marker?: number;
  onPick?: (positionM: number) => void;
  // The depth the data inform: below it, the section veiled.
  informed?: InformedOverlay;
  /** Under the section, on the left. */
  legend?: ReactNode;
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

  // The full view: positions left to right, elevations from the highest at
  // the top down.
  const firstPositionM = positionsM[0];
  const positionExtentM = positionsM[positionsM.length - 1] - firstPositionM || 1;
  const topElevationM = elevationsM[0];
  const elevationExtentM = topElevationM - elevationsM[elevationsM.length - 1] || 1;
  const extent = useMemo(
    (): View => ({ x: [firstPositionM, firstPositionM + positionExtentM], y: [topElevationM - elevationExtentM, topElevationM] }),
    [firstPositionM, positionExtentM, topElevationM, elevationExtentM],
  );
  const zoom = useZoom({ extent, plots: PANELS, width: TOTAL_W, height: TOTAL_H, link, canvas: canvasRef, xzSection: true, onTouchPoint: hoverAt });
  // The positions and elevations on show: the whole section, or the zoom.
  const [viewMinPositionM, viewMaxPositionM] = zoom.view.x;
  const [viewMinElevationM, viewMaxElevationM] = zoom.view.y;
  const fixedMin = colorRange?.min;
  const fixedMax = colorRange?.max;

  // What the pointer reads: the column's position, the cell's elevation, its value, and how deep
  // its window's data inform.
  const readout = useMemo((): Readout | null => {
    if (!hoverPos) return null;
    if (
      hoverPos.x < SECTION_MARGINS.left || hoverPos.x > SECTION_MARGINS.left + PLOT_W ||
      hoverPos.y < SECTION_MARGINS.top || hoverPos.y > SECTION_MARGINS.top + PLOT_H
    ) {
      return null;
    }

    const positionM = viewMinPositionM + ((hoverPos.x - SECTION_MARGINS.left) / PLOT_W) * (viewMaxPositionM - viewMinPositionM);
    const elevationM = viewMaxElevationM - ((hoverPos.y - SECTION_MARGINS.top) / PLOT_H) * (viewMaxElevationM - viewMinElevationM);
    // Beside or under the section (the room its true scale leaves): nothing to read.
    if (!holds(extent, positionM, elevationM)) return null;

    const positionIndex = nearestIndex(positionsM, positionM);
    const elevationIndex = nearestIndex(elevationsM, elevationM);
    const value = values[positionIndex]?.[elevationIndex] ?? null;
    const windows = informed?.windows ?? [];
    const column = windows.length
      ? windows[nearestIndex(windows.map((one) => one.position_m), positionM)]
      : undefined;
    const said = column ? informedText(column) : null;

    return [
      reading(AXES.position, metresNumber(positionsM[positionIndex])),
      reading(AXES.elevation, metresNumber(elevationsM[elevationIndex])),
      reading(colorLabel, value === null ? "—" : formatValue(value)),
      ...(said ? [said] : []),
    ];
  }, [hoverPos, positionsM, elevationsM, values, colorLabel, PLOT_H, PLOT_W, formatValue, viewMinPositionM, viewMaxPositionM, viewMinElevationM, viewMaxElevationM, informed, extent]);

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

    const positionCount = positionsM.length;
    const elevationCount = elevationsM.length;

    // Elevation decreases downward (shallow/high elevation at the top of the
    // chart, deep/low elevation at the bottom) — the same orientation as a
    // geological cross-section.
    const minElevationM = elevationsM[elevationsM.length - 1];
    const maxElevationM = elevationsM[0];
    const elevationSpanM = maxElevationM - minElevationM || 1;
    const yOf = (elevationM: number) => SECTION_MARGINS.top + ((viewMaxElevationM - elevationM) / (viewMaxElevationM - viewMinElevationM)) * PLOT_H;

    // Plot exactly between min(position) and max(position), like
    // PseudoSectionCanvas/PseudoSectionComparisonCanvas.
    const minPositionM = positionsM[0];
    const maxPositionM = positionsM[positionCount - 1];
    const xOf = (positionM: number) => SECTION_MARGINS.left + ((positionM - viewMinPositionM) / (viewMaxPositionM - viewMinPositionM)) * PLOT_W;

    // Midpoint boundaries, clipped to plot limits
    const cellEdges: number[] = new Array(positionCount + 1);
    cellEdges[0] = minPositionM;
    cellEdges[positionCount] = maxPositionM;
    for (let i = 1; i < positionCount; i++) cellEdges[i] = (positionsM[i - 1] + positionsM[i]) / 2;

    // Only the cells on show: a column's rows run from zMax at the top down
    // by zSpan, and the plot's edges clip those they cut through.
    const [firstColumn, endColumn] = visibleColumns(cellEdges, viewMinPositionM, viewMaxPositionM);
    const [firstRow, endRow] = visibleCells(elevationCount, maxElevationM, maxElevationM - elevationSpanM, viewMinElevationM, viewMaxElevationM);
    const yTop = yOf(maxElevationM - (firstRow / elevationCount) * elevationSpanM);
    const yBottom = yOf(maxElevationM - (endRow / elevationCount) * elevationSpanM);

    // The colour scale spans the values on show: all of them in the full
    // view, those in the window when zoomed. An end the user fixed stays.
    const [autoMin, autoMax] =
      valueRange(values, firstColumn, endColumn, firstRow, endRow) || valueRange(values, 0, positionCount, 0, elevationCount) || [0, 1];
    const minValue = fixedMin ?? autoMin;
    const maxValue = fixedMax ?? autoMax;
    // (A fixed end beyond all the values on show leaves them at one end of the colours.)
    const valueSpan = maxValue > minValue ? maxValue - minValue : 1;

    ctx.save();
    ctx.beginPath();
    ctx.rect(SECTION_MARGINS.left, SECTION_MARGINS.top, PLOT_W, PLOT_H);
    ctx.clip();
    ctx.imageSmoothingEnabled = false;
    for (let i = firstColumn; i < endColumn && endRow > firstRow; i++) {
      // Rounded to whole pixels so adjacent columns share an exact integer
      // boundary -- left as floats, each column's edge gets anti-aliased
      // against the background independently, leaving a thin seam of
      // blended color between every pair of columns.
      const xLeft = Math.round(xOf(cellEdges[i]));
      const xRight = Math.round(xOf(cellEdges[i + 1]));
      const columnCanvas = document.createElement("canvas");
      columnCanvas.width = 1;
      columnCanvas.height = elevationCount;
      const columnContext = columnCanvas.getContext("2d");
      if (!columnContext) continue;
      const imageData = columnContext.createImageData(1, elevationCount);
      for (let j = 0; j < elevationCount; j++) {
        const value = values[i][j];
        const byteIndex = j * 4;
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
    ctx.imageSmoothingEnabled = true;
    // (A backend from before the informed elevations sends none: nothing drawn.)
    if (informed?.informed_elevations_m?.length === positionCount) {
      drawInformed(ctx, informed.informed_elevations_m, informed.floor_elevations_m, cellEdges, xOf, yOf, minElevationM, palette);
    }
    ctx.restore();
    if (marker !== undefined && marker >= viewMinPositionM && marker <= viewMaxPositionM) drawMarker(ctx, xOf(marker), SECTION_MARGINS.top, SECTION_MARGINS.top + PLOT_H);

    const [panel] = sectionPanels(PLOT_W, 1, PLOT_H);
    drawAxes(ctx, panel, { view: [viewMinPositionM, viewMaxPositionM], at: xOf }, { view: [viewMinElevationM, viewMaxElevationM], at: yOf }, palette);
    drawColourBar(ctx, panel, colormap, colorLabel, [formatValue(minValue), formatValue(minValue + valueSpan)], palette);
    drawAxisTitles(ctx, panel, TOTAL_H, { x: AXES.position, y: AXES.elevation }, palette.title);
  }, [positionsM, elevationsM, values, colorLabel, colormap, PLOT_H, TOTAL_H, TOTAL_W, PLOT_W, palette, scale, formatValue, fixedMin, fixedMax, viewMinPositionM, viewMaxPositionM, viewMinElevationM, viewMaxElevationM, marker, informed]);

  const click = useClick(
    TOTAL_W,
    TOTAL_H,
    onPick &&
      ((x, y) => {
        if (x < SECTION_MARGINS.left || x > SECTION_MARGINS.left + PLOT_W || y < SECTION_MARGINS.top || y > SECTION_MARGINS.top + PLOT_H) return;
        const positionM = viewMinPositionM + ((x - SECTION_MARGINS.left) / PLOT_W) * (viewMaxPositionM - viewMinPositionM);
        const elevationM = viewMaxElevationM - ((y - SECTION_MARGINS.top) / PLOT_H) * (viewMaxElevationM - viewMinElevationM);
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
