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
 * wavelength up or down): its ticks and titles left and under, its colour bar (or its legends)
 * and their title right. */
export const SECTION_MARGINS = { left: 60, right: 130, top: 16, bottom: 40 } as const;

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

/** Where a colour bar goes: right of a section's panel and as tall, its values (`written`, evenly
 * from `range`'s first at its foot to its last at its head) right of it, its title up the
 * canvas's right edge (`canvasW`); or above a plot, on its right, in its top margin, 0 and 1 (a
 * normalized amplitude) at its ends and its title left of them. */
export type ColourBarPlace = { side: "right"; range: Range; written: (value: number) => string; canvasW: number } | { side: "above" };

// A section's colour bar: its values' count less one, its width and its gap from the panel; an
// image's: its length and thickness.
const RIGHT_BAR = { steps: 4, width: 14, gap: 20 } as const;
const ABOVE_BAR = { length: 120, thickness: 8 } as const;

/** A colour bar beside `plot`: `colour` from 0 to 1 painted as one image (tiles a row each leave
 * seams on a canvas scaled by a fraction), edged, its values and its `title` beside it. */
export function drawColourBar(
  ctx: CanvasRenderingContext2D,
  plot: PlotRect,
  colour: (t: number) => readonly [number, number, number],
  title: string,
  place: ColourBarPlace,
  colours: AxisColours,
) {
  const up = place.side === "right";
  const bar = up
    ? { x: plot.left + plot.width + RIGHT_BAR.gap, y: plot.top, width: RIGHT_BAR.width, height: plot.height }
    : { x: plot.left + plot.width - ABOVE_BAR.length - 12, y: (plot.top - ABOVE_BAR.thickness) / 2 - 2, width: ABOVE_BAR.length, height: ABOVE_BAR.thickness };
  const steps = 256;
  const strip = document.createElement("canvas");
  strip.width = up ? 1 : steps;
  strip.height = up ? steps : 1;
  const stripContext = strip.getContext("2d");
  if (stripContext) {
    const image = stripContext.createImageData(strip.width, strip.height);
    for (let i = 0; i < steps; i++) {
      // 1 at a vertical bar's head, 0 at a horizontal one's left end.
      const [r, g, b] = colour(up ? 1 - i / (steps - 1) : i / (steps - 1));
      image.data.set([r, g, b, 255], i * 4);
    }
    stripContext.putImageData(image, 0, 0);
    ctx.drawImage(strip, 0, 0, strip.width, strip.height, bar.x, bar.y, bar.width, bar.height);
  }
  ctx.strokeStyle = colours.axis;
  ctx.lineWidth = 1;
  ctx.strokeRect(bar.x, bar.y, bar.width, bar.height);
  ctx.font = CANVAS_FONT;
  ctx.textBaseline = "middle";
  ctx.fillStyle = colours.tick;
  if (place.side === "right") {
    const [low, high] = place.range;
    ctx.textAlign = "left";
    for (let i = 0; i <= RIGHT_BAR.steps; i++) {
      const fraction = i / RIGHT_BAR.steps;
      ctx.fillText(place.written(low + fraction * (high - low)), bar.x + bar.width + 6, bar.y + bar.height - fraction * bar.height);
    }
    ctx.fillStyle = colours.title;
    upTitle(ctx, title, place.canvasW - 6, plot);
    return;
  }
  const middle = bar.y + bar.height / 2;
  ctx.textAlign = "right";
  ctx.fillText("0", bar.x - 5, middle);
  ctx.textAlign = "left";
  ctx.fillText("1", bar.x + bar.width + 5, middle);
  ctx.fillStyle = colours.title;
  ctx.textAlign = "right";
  ctx.fillText(title, bar.x - 18, middle);
}
