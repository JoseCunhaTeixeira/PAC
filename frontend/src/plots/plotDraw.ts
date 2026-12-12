import { CANVAS_FONT } from "../theme";
import { evenTicks, positionTicks, tickDecimals, type PlotRect, type Range } from "./useZoom";

// What the plots share beside a line's lanes (lineDraw.ts): a section's margins and its stacked
// panels, their frames and ticks, a colour bar, the axes' titles.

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

/** A section panel's frame and ticks: `tickCount` values of `view` up its left edge (at `yOf`),
 * and, given, the positions in view under it (at `xOf`). */
export function drawSectionAxes(
  ctx: CanvasRenderingContext2D,
  panel: PlotRect,
  view: Range,
  tickCount: number,
  yOf: (value: number) => number,
  positions: { positionsM: number[]; view: Range; xOf: (positionM: number) => number } | null,
  colours: AxisColours,
) {
  const bottom = panel.top + panel.height;
  ctx.strokeStyle = colours.axis;
  ctx.lineWidth = 1;
  ctx.font = CANVAS_FONT;
  ctx.strokeRect(panel.left, panel.top, panel.width, panel.height);
  ctx.fillStyle = colours.tick;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const decimals = tickDecimals((view[1] - view[0]) / tickCount, 1);
  for (const value of evenTicks(view[0], view[1], tickCount)) {
    const y = yOf(value);
    ctx.beginPath();
    ctx.moveTo(panel.left - 4, y);
    ctx.lineTo(panel.left, y);
    ctx.stroke();
    ctx.fillText(value.toFixed(decimals), panel.left - 7, y);
  }
  if (!positions) return;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const { positionM, label } of positionTicks(positions.positionsM, positions.view[0], positions.view[1])) {
    const x = positions.xOf(positionM);
    ctx.beginPath();
    ctx.moveTo(x, bottom);
    ctx.lineTo(x, bottom + 4);
    ctx.stroke();
    ctx.fillText(label, x, bottom + 6);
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
export const COLOUR_BAR = { lengthPx: 120, thicknessPx: 8, abovePx: 13, valueGapPx: 5, titleGapPx: 8 } as const;

/** Where a colour bar goes, as every plot's: above `plot`, at its right, its high end's value
 * (`highWidthPx` wide, written right of it) ending at the plot's right edge. */
export function colourBarFrame(plot: { left: number; top: number; width: number }, highWidthPx: number) {
  return {
    x: plot.left + plot.width - highWidthPx - COLOUR_BAR.valueGapPx - COLOUR_BAR.lengthPx,
    y: plot.top - COLOUR_BAR.abovePx - COLOUR_BAR.thicknessPx,
    width: COLOUR_BAR.lengthPx,
    height: COLOUR_BAR.thicknessPx,
  };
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
  const bar = colourBarFrame(plot, ctx.measureText(high).width);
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
