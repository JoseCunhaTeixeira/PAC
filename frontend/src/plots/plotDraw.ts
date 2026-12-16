import { CANVAS_FONT } from "../theme";
import { axisTicks, type PlotRect, type Range } from "./useZoom";

// What the plots share beside a line's lanes (lineDraw.ts): a plot's frame, ticks and grid, a
// section's margins and its stacked panels, a colour bar, the axes' titles, the water table, the
// named area under the pointer and a band's text.

/** The axes PAC's plots share, as their titles name them (and their readouts read them). */
export const AXES = {
  position: "Position (m)",
  elevation: "Elevation (m)",
  depth: "Depth (m)",
  frequency: "Frequency (Hz)",
  wavelength: "Wavelength (m)",
  time: "Time (s)",
  shearVelocity: "Vs (m/s)",
} as const;

/** The colours of a plot's furniture: its frames' and ticks' lines, the ticks' values, its titles. */
export interface AxisColours {
  axis: string;
  tick: string;
  title: string;
}

/** A section's margins (positions along the line across; an elevation, a frequency or a
 * wavelength up or down): its ticks and titles left and under, its colour bar above it at its
 * right, as every plot's. */
export const SECTION_MARGINS = { left: 60, right: 16, top: 30, bottom: 40 } as const;

/** A section's `count` panels, `heightPx` tall, `gapPx` apart and `plotW` wide, their axes shared
 * (a zoom in one zooms them all): each with its ticks left, and the positions' under it, or
 * under the last alone (`positionsUnderLast`). */
export function sectionPanels(plotW: number, count: number, heightPx: number, gapPx = 0, positionsUnderLast = false): PlotRect[] {
  return Array.from({ length: count }, (_, i) => ({
    left: SECTION_MARGINS.left,
    top: SECTION_MARGINS.top + i * (heightPx + gapPx),
    width: plotW,
    height: heightPx,
    xAxis: i === count - 1 ? SECTION_MARGINS.bottom : positionsUnderLast ? 0 : gapPx,
    yAxis: SECTION_MARGINS.left,
  }));
}

/** The height of the canvas holding `panels`: down to the last's foot, and the margin under it. */
export function sectionHeight(panels: readonly PlotRect[]): number {
  const last = panels[panels.length - 1];
  return last.top + last.height + SECTION_MARGINS.bottom;
}

/** An axis of a plot: the values it shows (`view`, its ends in either order), where a value lies on
 * the canvas (`at`, px), the unit written after each of its ticks' values where it has one (a
 * share's %; its title says it elsewhere), and whether its values are whole numbers (a sample's
 * index: no tick between two). */
export interface Axis {
  view: Range;
  at: (value: number) => number;
  unit?: string;
  wholeNumbers?: boolean;
}

/** `axis`'s round ticks (axisTicks') along `lengthPx` in `direction`, each with where it lies and
 * its value written. */
function ticksOf(axis: Axis, lengthPx: number, direction: "across" | "up") {
  const ticks = axisTicks(Math.min(...axis.view), Math.max(...axis.view), lengthPx, direction, axis.wholeNumbers);
  return ticks.values.map((value) => ({
    px: axis.at(value),
    text: axis.unit ? `${ticks.label(value)} ${axis.unit}` : ticks.label(value),
  }));
}

/** Where a value `widthPx` wide is centred under its tick at `px`: on it, or flush with the end of
 * `plot` it would pass, every plot's values within its width (none cut by the canvas's edge or
 * written into the next plot's). */
export function valueCentre(px: number, widthPx: number, plot: { left: number; width: number }): number {
  return Math.min(Math.max(px, plot.left + widthPx / 2), plot.left + plot.width - widthPx / 2);
}

/** A plot's frame and ticks, every canvas plot's: a box round it, and its axes' round ticks
 * (axisTicks'), each a mark 4 px out of the box with its value beside it: `x`'s under the plot,
 * within its width (valueCentre), `y`'s up its left edge (none along an axis not given). */
export function drawAxes(ctx: CanvasRenderingContext2D, plot: PlotRect, x: Axis | null, y: Axis | null, colours: AxisColours) {
  const bottom = plot.top + plot.height;
  ctx.strokeStyle = colours.axis;
  ctx.lineWidth = 1;
  ctx.font = CANVAS_FONT;
  ctx.strokeRect(plot.left + 0.5, plot.top + 0.5, plot.width - 1, plot.height - 1);
  ctx.fillStyle = colours.tick;
  if (y) {
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (const { px, text } of ticksOf(y, plot.height, "up")) {
      ctx.beginPath();
      ctx.moveTo(plot.left - 4, px);
      ctx.lineTo(plot.left, px);
      ctx.stroke();
      ctx.fillText(text, plot.left - 7, px);
    }
  }
  if (x) {
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const { px, text } of ticksOf(x, plot.width, "across")) {
      ctx.beginPath();
      ctx.moveTo(px, bottom);
      ctx.lineTo(px, bottom + 4);
      ctx.stroke();
      ctx.fillText(text, valueCentre(px, ctx.measureText(text).width, plot), bottom + 6);
    }
  }
}

/** A plot of lines' light grid in `colour`, drawn under its lines: a line across the whole plot
 * at each of its axes' ticks (drawAxes'). */
export function drawGrid(ctx: CanvasRenderingContext2D, plot: PlotRect, x: Axis | null, y: Axis | null, colour: string) {
  ctx.strokeStyle = colour;
  ctx.lineWidth = 1;
  for (const { px } of x ? ticksOf(x, plot.width, "across") : []) {
    ctx.beginPath();
    ctx.moveTo(px, plot.top);
    ctx.lineTo(px, plot.top + plot.height);
    ctx.stroke();
  }
  for (const { px } of y ? ticksOf(y, plot.height, "up") : []) {
    ctx.beginPath();
    ctx.moveTo(plot.left, px);
    ctx.lineTo(plot.left + plot.width, px);
    ctx.stroke();
  }
}

/** A plot's axes' titles in `colour`: `x` under it, centred, at the canvas's foot (`canvasH`);
 * `y` up the canvas's left edge, centred on the plot. */
export function drawAxisTitles(ctx: CanvasRenderingContext2D, plot: PlotRect, canvasH: number, titles: { x?: string; y?: string }, colour: string) {
  ctx.font = CANVAS_FONT;
  ctx.fillStyle = colour;
  if (titles.x) {
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(titles.x, plot.left + plot.width / 2, canvasH - 4);
  }
  if (titles.y) upTitle(ctx, titles.y, 16, plot);
}

/** `text` written up the canvas, its foot at `x`, centred on `plot`: on two lines (the first left
 * of the second) when longer than the plot is tall. */
function upTitle(ctx: CanvasRenderingContext2D, text: string, x: number, plot: PlotRect) {
  ctx.save();
  ctx.translate(x, plot.top + plot.height / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  if (ctx.measureText(text).width <= plot.height - 8) {
    ctx.fillText(text, 0, 0);
  } else {
    // Split at the space nearest the middle.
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

// A colour bar's length and thickness, its height over its plot, and the gaps from it to its
// values and from them to its title: every plot's, Processing's canvases and Modeling's svgs.
export const COLOUR_BAR = { lengthPx: 120, shortestPx: 32, thicknessPx: 8, abovePx: 13, valueGapPx: 5, titleGapPx: 8 } as const;

/** Where a colour bar goes, as every plot's: above `plot`, at its right, its high end's value
 * (`highWidthPx` wide, written right of it) ending at the plot's right edge; shorter over a
 * narrow plot, down to its shortest, so that what is written left of it (`leftWidthPx`: its low
 * end's value and its title, with their gaps) stays above the plot. */
export function colourBarFrame(plot: { left: number; top: number; width: number }, highWidthPx: number, leftWidthPx: number) {
  const room = plot.width - highWidthPx - COLOUR_BAR.valueGapPx - leftWidthPx;
  const width = Math.max(COLOUR_BAR.shortestPx, Math.min(COLOUR_BAR.lengthPx, room));
  return {
    x: plot.left + plot.width - highWidthPx - COLOUR_BAR.valueGapPx - width,
    y: plot.top - COLOUR_BAR.abovePx - COLOUR_BAR.thicknessPx,
    width,
    height: COLOUR_BAR.thicknessPx,
  };
}

/** What a colour bar writes left of it, px: its low end's value (`lowWidthPx`) and its title
 * (`titleWidthPx`), with their gaps. */
export function colourBarLeftPx(lowWidthPx: number, titleWidthPx: number) {
  return COLOUR_BAR.valueGapPx + lowWidthPx + COLOUR_BAR.titleGapPx + titleWidthPx;
}

/** A colour bar above `plot`, at its right (colourBarFrame): `colour` from 0 at its left end to 1
 * at its right painted as one image (tiles a pixel each leave seams on a canvas scaled by a
 * fraction), edged, the values at its ends (`ends`, written) beside them, its `title` left of
 * them. */
export function drawColourBar(
  ctx: CanvasRenderingContext2D,
  plot: PlotRect,
  colour: (t: number) => readonly [number, number, number],
  title: string,
  ends: readonly [string, string],
  colours: AxisColours,
) {
  const [low, high] = ends;
  ctx.font = CANVAS_FONT;
  const bar = colourBarFrame(plot, ctx.measureText(high).width, colourBarLeftPx(ctx.measureText(low).width, ctx.measureText(title).width));
  const steps = 256;
  const strip = document.createElement("canvas");
  strip.width = steps;
  strip.height = 1;
  const stripContext = strip.getContext("2d");
  if (stripContext) {
    const image = stripContext.createImageData(steps, 1);
    for (let i = 0; i < steps; i++) {
      const [r, g, b] = colour(i / (steps - 1));
      image.data.set([r, g, b, 255], i * 4);
    }
    stripContext.putImageData(image, 0, 0);
    ctx.drawImage(strip, 0, 0, steps, 1, bar.x, bar.y, bar.width, bar.height);
  }
  ctx.strokeStyle = colours.axis;
  ctx.lineWidth = 1;
  ctx.strokeRect(bar.x, bar.y, bar.width, bar.height);
  const middle = bar.y + bar.height / 2;
  ctx.textBaseline = "middle";
  ctx.fillStyle = colours.tick;
  ctx.textAlign = "right";
  ctx.fillText(low, bar.x - COLOUR_BAR.valueGapPx, middle);
  ctx.textAlign = "left";
  ctx.fillText(high, bar.x + bar.width + COLOUR_BAR.valueGapPx, middle);
  ctx.fillStyle = colours.title;
  ctx.textAlign = "right";
  ctx.fillText(title, bar.x - COLOUR_BAR.valueGapPx - ctx.measureText(low).width - COLOUR_BAR.titleGapPx, middle);
}

// The water table's dark blue dashes, on the petro sections and in their legend, over a white halo
// that sets them off any soil's colour, as sigpipe's figures draw them.
export const WATER_TABLE_COLOUR = "darkblue";
const WATER_TABLE_HALO = "rgba(255, 255, 255, 0.85)";

/** The water table's `steps` (each from x0 to x1 at y, px) stroked: its halo, then its dashes on it. */
export function strokeWaterTable(ctx: CanvasRenderingContext2D, steps: readonly (readonly [number, number, number])[]) {
  ctx.beginPath();
  for (const [x0, x1, y] of steps) {
    ctx.moveTo(x0, y);
    ctx.lineTo(x1, y);
  }
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = WATER_TABLE_HALO;
  ctx.lineWidth = 4.5;
  ctx.stroke();
  ctx.strokeStyle = WATER_TABLE_COLOUR;
  ctx.lineWidth = 1.5;
  ctx.stroke();
}

/** The last of the named `areas` holding the place (`x`, `y`, in the plot's units), the one drawn
 * over the others; null where none does. */
export function areaAt<Area extends { polygon: readonly (readonly [number, number])[]; label?: string }>(
  areas: readonly Area[],
  x: number,
  y: number,
): Area | null {
  for (let k = areas.length - 1; k >= 0; k--) {
    const { polygon, label } = areas[k];
    if (label === undefined) continue;
    // Inside where a ray from the place crosses the polygon's edges an odd number of times.
    let inside = false;
    for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
      const [xi, yi] = polygon[i];
      const [xj, yj] = polygon[j];
      if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
    }
    if (inside) return areas[k];
  }
  return null;
}

// A text's ink on a fill: sigpipe's figures' dark ink, or white on a dark fill.
const DARK_INK = "#1a1a1a";
const LIGHT_INK = "#ffffff";
// The relative luminance under which white reads better on a fill than the dark ink (their
// contrasts with it equal there).
const DARK_FILL_LUMINANCE = 0.2;
// A line of a plot's text (px): the least of a band that holds its text.
const TEXT_ROW_PX = 16;

/** The ink that reads on `colour` (#rrggbb): the dark one, or white on a dark colour, by its
 * relative luminance; the dark one on a colour written otherwise. */
export function inkOn(colour: string): string {
  const channels = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(colour);
  if (!channels) return DARK_INK;
  const [red, green, blue] = channels.slice(1).map((hex) => {
    const value = parseInt(hex, 16) / 255;
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * red + 0.7152 * green + 0.0722 * blue < DARK_FILL_LUMINANCE ? LIGHT_INK : DARK_INK;
}

/** Where a band's text goes down a plot (px): the middle of what shows of the band `polygon` (its
 * extent along y, placed by `yOf`) between the plot's `top` and `bottom`; null where less than a
 * line of text shows of it. */
export function writtenRow(
  polygon: readonly (readonly [number, number])[],
  yOf: (y: number) => number,
  top: number,
  bottom: number,
): number | null {
  const pxs = polygon.map(([, y]) => yOf(y));
  const from = Math.max(top, Math.min(...pxs));
  const to = Math.min(bottom, Math.max(...pxs));
  return to - from >= TEXT_ROW_PX ? (from + to) / 2 : null;
}

// A context measuring text in the plots' font, made at the first measure.
let measuring: CanvasRenderingContext2D | null = null;

/** `text`'s width (px) in the plots' font (CANVAS_FONT), as a canvas writes it: an svg laid out
 * before it is drawn. */
export function textWidthPx(text: string): number {
  measuring ??= document.createElement("canvas").getContext("2d");
  if (!measuring) return 0;
  measuring.font = CANVAS_FONT;
  return measuring.measureText(text).width;
}
