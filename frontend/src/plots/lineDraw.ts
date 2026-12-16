import { CANVAS_FONT, canvasFont, tokens, withAlpha, type Theme } from "../theme";
import { receiverSpacingM } from "../components/records";
import { axisTicks } from "./useZoom";
import type { SchemaStatus as Status } from "../schema";

// What every plot of a line from above shares, so that the computing pages' geometry and
// Visualization's line look alike: the lanes, the line's extent (a window as wide on both), the
// symbols' sizes and shapes (a star a shot, an inverted triangle a receiver), the position axis
// under them, and for a line that is not flat, its elevation.

export const LANE = {
  left: 84, // the lanes' labels
  right: 16,
  shotY: 28,
  receiverY: 62,
  windowY: 86,
  windowH: 34, // a window's cell: as tall as the rails'
  axisH: 30, // under the windows: ticks, their values
  axisGap: 12, // between the last lane and the position axis
} as const;

/** The windows' lane's bottom, where the position axis starts. */
export const LANE_BOTTOM = LANE.windowY + LANE.windowH;

// The least room between the position axis's name and a value after it: closer, they read as one.
const AXIS_NAME_GAP_PX = 6;

/** The line's extent along x: `xs` (its receivers, shots and windows), a margin around. */
export function lineSpan(positionsM: readonly number[]): [number, number] {
  if (positionsM.length === 0) return [0, 1];
  const minPositionM = Math.min(...positionsM);
  const maxPositionM = Math.max(...positionsM);
  const padM = (maxPositionM - minPositionM) * 0.015 || 1;
  return [minPositionM - padM, maxPositionM + padM];
}

/** The index of the position in `positionsM` drawn nearest `px` (each at `xOf`'s x), within
 * `tolerancePx`; the last of those drawn as near; -1 for none: what the pointer is on in a lane. */
export function nearestOnScreen(
  positionsM: readonly number[],
  xOf: (positionM: number) => number,
  px: number,
  tolerancePx: number,
): number {
  let nearest = -1;
  let nearestPx = tolerancePx;
  positionsM.forEach((positionM, i) => {
    const distancePx = Math.abs(xOf(positionM) - px);
    if (distancePx <= nearestPx) {
      nearest = i;
      nearestPx = distancePx;
    }
  });
  return nearest;
}

// A window's cell, as the rails draw theirs (kit.css's .rail-cell), so that a window looks the
// same on every page: as tall, 2 px from the next, rounded 4 px; a state's colour mixed into the
// page, stronger under the pointer (and 12 % taller) and when selected (and edged); a cell telling
// its parts apart, a band each, 1 px apart, rounded 2 px.
export const CELL = { gap: 2, radius: 4, bandGap: 1, bandRadius: 2, edge: 1, maxW: 12 } as const;
// A figure in a cell (how many modes were picked in it, when more than one), as the rails write
// it: in a cell as wide as a digit at least.
const CELL_FONT = canvasFont(9, 600);
export const COUNT_MIN_W = 5;

/** A cell's tone: a state (its own, or a part's: a curve by hand), picked but not measured (auto),
 * or a window as the computing pages show it (series). */
export type CellTone = Status | "auto" | "series";
export type CellStrength = "rest" | "hover" | "active";

// kit.css's mixes of each tone into the page, in %: at rest, under the pointer, selected.
const MIXES: Record<Exclude<CellTone, "none">, readonly [number, number, number]> = {
  pass: [34, 58, 72],
  note: [42, 66, 80],
  refused: [40, 64, 78],
  failed: [40, 64, 78],
  hand: [45, 70, 80],
  auto: [34, 55, 72],
  series: [34, 58, 80],
};
const BAND_MIXES = [38, 62, 80] as const;
const STRENGTHS: Record<CellStrength, 0 | 1 | 2> = { rest: 0, hover: 1, active: 2 };

/** A cell's colour, as the rails': `tone` at `strength`, a band's when `band`. */
export function cellColour(theme: Theme, tone: CellTone, strength: CellStrength, band = false): string {
  const page = tokens(theme);
  const i = STRENGTHS[strength];
  if (tone === "none") {
    return band ? withAlpha(page.borderStrong, BAND_MIXES[i] / 100) : i === 0 ? page.surfaceHover : page.borderStrong;
  }
  const base = {
    pass: page.ok,
    note: page.note,
    refused: page.bad,
    failed: page.warn,
    hand: page.accent,
    auto: page.textMuted,
    series: page.blue,
  }[tone];
  return withAlpha(base, (band ? BAND_MIXES : MIXES[tone])[i] / 100);
}

/** A window's cell centred on `x`, `widthPx` wide, as the rails draw theirs: its tones top down (one,
 * or a band each), at `strength`, `label` written small in the last (its curve's: how many modes
 * were picked in it, when more than one); selected, edged as a rail's (1 px of the text's colour and a faint ring);
 * under the pointer, 12 % taller. */
export function drawCell(
  ctx: CanvasRenderingContext2D,
  theme: Theme,
  x: number,
  widthPx: number,
  tones: readonly CellTone[],
  strength: CellStrength,
  selected = false,
  label?: string,
): void {
  const heightPx = LANE.windowH * (strength === "hover" ? 1.12 : 1);
  const top = LANE.windowY + (LANE.windowH - heightPx) / 2;
  const left = x - widthPx / 2;
  const band = tones.length <= 1 ? heightPx : (heightPx - CELL.bandGap * (tones.length - 1)) / tones.length;
  if (tones.length <= 1) {
    ctx.fillStyle = cellColour(theme, tones[0] ?? "none", strength);
    roundedRect(ctx, left, top, widthPx, heightPx, CELL.radius);
    ctx.fill();
  } else {
    tones.forEach((tone, i) => {
      ctx.fillStyle = cellColour(theme, tone, strength, true);
      roundedRect(ctx, left, top + i * (band + CELL.bandGap), widthPx, band, CELL.bandRadius);
      ctx.fill();
    });
  }
  if (label && widthPx >= COUNT_MIN_W) {
    ctx.font = CELL_FONT;
    ctx.fillStyle = tokens(theme).text;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(label, x, top + heightPx - band / 2 + 0.5);
  }
  if (selected) {
    // The edge inside the cell, the ring against it outside: each `CELL.edge` wide, as a rail's
    // border and box-shadow.
    const { text } = tokens(theme);
    const half = CELL.edge / 2;
    ctx.lineWidth = CELL.edge;
    ctx.strokeStyle = text;
    roundedRect(ctx, left + half, top + half, widthPx - CELL.edge, heightPx - CELL.edge, CELL.radius - half);
    ctx.stroke();
    ctx.strokeStyle = withAlpha(text, 0.16);
    roundedRect(ctx, left - half, top - half, widthPx + CELL.edge, heightPx + CELL.edge, CELL.radius + half);
    ctx.stroke();
  }
}

/** The tightest gap between `xs`; Infinity without two apart. */
function tightestGap(positionsM: readonly number[]): number {
  const sortedPositionsM = [...positionsM].sort((a, b) => a - b);
  let gapM = Infinity;
  for (let i = 1; i < sortedPositionsM.length; i++) if (sortedPositionsM[i] > sortedPositionsM[i - 1]) gapM = Math.min(gapM, sortedPositionsM[i] - sortedPositionsM[i - 1]);
  return gapM;
}

/** A cell's share of the line, in metres: a receiver's spacing, whatever the windows' step (the
 * tightest gap between windows at most, so that none overlap; that gap without receivers). */
export function cellMetres(xmidsM: readonly number[], receiverPositionsM: readonly number[]): number {
  return Math.min(tightestGap(xmidsM), receiverSpacingM(receiverPositionsM) ?? Infinity);
}

/** The cells' width on screen: their share of the line, less the rails' gap, never wider than
 * `CELL.maxW`: small cells whatever the step, a larger one leaving larger gaps between them. */
export function cellWidth(xmidsM: readonly number[], receiverPositionsM: readonly number[], spanM: number, plotW: number): number {
  const cellLengthM = cellMetres(xmidsM, receiverPositionsM);
  const px = Number.isFinite(cellLengthM) && spanM > 0 ? (cellLengthM / spanM) * plotW : 14;
  return Math.max(2, Math.min(CELL.maxW, px - CELL.gap));
}

/** A rounded rectangle's path, its corners never rounder than half its side. */
export function roundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  widthPx: number,
  heightPx: number,
  radiusPx: number,
): void {
  ctx.beginPath();
  ctx.roundRect(x, y, widthPx, heightPx, Math.max(0, Math.min(radiusPx, widthPx / 2, heightPx / 2)));
}

/** Symbols sized to their spacing on screen, so that a line of many keeps them apart. */
export function symbolSizes(
  shotPositionsM: number[],
  receiverPositionsM: number[],
  viewM: readonly [number, number],
  plotW: number,
): { starR: number; triangleR: number } {
  const spacing = (positionsM: number[]) => {
    const sortedPositionsM = [...positionsM].sort((a, b) => a - b);
    let gapM = Infinity;
    for (let i = 1; i < sortedPositionsM.length; i++) gapM = Math.min(gapM, sortedPositionsM[i] - sortedPositionsM[i - 1]);
    return Number.isFinite(gapM) && gapM > 0 ? (gapM / (viewM[1] - viewM[0])) * plotW : 20;
  };
  return {
    starR: Math.max(3, Math.min(7, spacing(shotPositionsM) * 0.55)),
    triangleR: Math.max(2.5, Math.min(5.5, spacing(receiverPositionsM) * 0.45)),
  };
}

/** A five-pointed star centred on (`x`, `y`), `radiusPx` its points' radius: a path to fill. */
export function starPath(ctx: CanvasRenderingContext2D, x: number, y: number, radiusPx: number) {
  ctx.beginPath();
  for (let i = 0; i < 10; i++) {
    const radius = i % 2 === 0 ? radiusPx : radiusPx * 0.45;
    const angle = -Math.PI / 2 + (i * Math.PI) / 5;
    const px = x + radius * Math.cos(angle);
    const py = y + radius * Math.sin(angle);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.closePath();
}

/** An inverted triangle `radiusPx` wide, its point at (`x`, `tip`): a path to fill. */
export function trianglePath(ctx: CanvasRenderingContext2D, x: number, tip: number, radiusPx: number) {
  ctx.beginPath();
  ctx.moveTo(x - radiusPx, tip - radiusPx * 1.7);
  ctx.lineTo(x + radiusPx, tip - radiusPx * 1.7);
  ctx.lineTo(x, tip);
  ctx.closePath();
}

/** A receiver on the receivers' lane: an inverted triangle `radiusPx` wide, its point where the lane's
 * size `size` puts every point, at the same height. */
export function receiverPath(ctx: CanvasRenderingContext2D, x: number, size: number, radiusPx: number) {
  trianglePath(ctx, x, LANE.receiverY + size * 0.9, radiusPx);
}

/** The lanes' labels, left of the plot: the shots' and the windows' where they are drawn. */
export function drawLaneLabels(ctx: CanvasRenderingContext2D, color: string, shots: boolean, windows: boolean) {
  ctx.font = CANVAS_FONT;
  ctx.fillStyle = color;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  if (shots) ctx.fillText("Shots", LANE.left - 12, LANE.shotY);
  ctx.fillText("Receivers", LANE.left - 12, LANE.receiverY);
  if (windows) ctx.fillText("Windows", LANE.left - 12, LANE.windowY + LANE.windowH / 2);
}

/** The position axis under the lanes (from `top`, the last lane's bottom): ticks at round
 * distances with their values, the first with its unit, and "Position" left of them as the lanes'
 * labels are written; each value centred on its tick, moved only as far as keeps it clear of that
 * name and within the canvas; no baseline. */
export function drawLineAxis(
  ctx: CanvasRenderingContext2D,
  viewM: readonly [number, number],
  plotW: number,
  colors: { axis: string; tick: string; title: string },
  top: number = LANE_BOTTOM,
) {
  const [viewMinM, viewMaxM] = viewM;
  const y = top + 4;
  ctx.strokeStyle = colors.axis;
  ctx.lineWidth = 1;
  ctx.font = CANVAS_FONT;
  ctx.fillStyle = colors.tick;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const ticks = axisTicks(viewMinM, viewMaxM, plotW, "across");
  // The axis's name ends where the lanes' labels end; a value starts at least a gap after it, and
  // ends within the canvas.
  const nameEndX = LANE.left - 12;
  const canvasEndX = LANE.left + plotW + LANE.right;
  let first = true;
  for (const tickPositionM of ticks.values) {
    const x = LANE.left + ((tickPositionM - viewMinM) / (viewMaxM - viewMinM)) * plotW;
    if (x < LANE.left - 1 || x > LANE.left + plotW + 1) continue;
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x, y + 4);
    ctx.stroke();
    const label = first ? `${ticks.label(tickPositionM)} m` : ticks.label(tickPositionM);
    const halfWidth = ctx.measureText(label).width / 2;
    const labelX = Math.min(Math.max(x, nameEndX + AXIS_NAME_GAP_PX + halfWidth), canvasEndX - halfWidth);
    ctx.fillText(label, labelX, y + 7);
    first = false;
  }
  // The axis's name as the lanes' labels are written, level with the ticks' values.
  ctx.font = CANVAS_FONT;
  ctx.fillStyle = colors.tick;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("Position", nameEndX, y + 12.5);
}

/** The elevation lane, under the windows' one: its gaps above and below (to the position
 * axis), its height, and its margins inside, where the highest and lowest points' values are
 * written. */
export const ELEVATION = { gap: 14, after: LANE.axisGap, h: 80, top: 18, bottom: 18 } as const;

/** The ground along the line, and the elevations its lane spans. */
export interface Relief {
  ground: [number, number][]; // (x, z), in x order
  elevationRangeM: [number, number]; // the ground's, widened to a metre at least
  flat: boolean; // to the millimetre: drawn straight
}

/** The ground from the receivers' elevations, extended by the shots beyond them; null without
 * a receiver. */
export function reliefOf(receiverPointsM: [number, number][], shotPointsM: [number, number][]): Relief | null {
  if (receiverPointsM.length === 0) return null;
  const elevationsM = [...receiverPointsM, ...shotPointsM].map(([, elevationM]) => elevationM);
  const minElevationM = Math.min(...elevationsM);
  const maxElevationM = Math.max(...elevationsM);
  const receiverPositionsM = receiverPointsM.map(([x]) => x);
  const firstPositionM = Math.min(...receiverPositionsM);
  const lastPositionM = Math.max(...receiverPositionsM);
  const ground = [...receiverPointsM, ...shotPointsM.filter(([positionM]) => positionM < firstPositionM || positionM > lastPositionM)].sort((a, b) => a[0] - b[0]);
  // A metre at least, so that a few centimetres of relief look flat.
  const halfM = Math.max(maxElevationM - minElevationM, 1) / 2;
  const midElevationM = (minElevationM + maxElevationM) / 2;
  return { ground, elevationRangeM: [midElevationM - halfM, midElevationM + halfM], flat: !(maxElevationM - minElevationM > 1e-3) };
}

/** The y of elevation `z` in the elevation lane at `top`. */
export function elevationY(relief: Relief, top: number): (elevationM: number) => number {
  const [minElevationM, maxElevationM] = relief.elevationRangeM;
  const topPx = top + ELEVATION.top;
  const bottomPx = top + ELEVATION.h - ELEVATION.bottom;
  return (elevationM: number) => bottomPx - ((elevationM - minElevationM) / (maxElevationM - minElevationM)) * (bottomPx - topPx);
}

/** The ground's elevation at `x`, between its points (the nearest end's beyond them). */
export function groundAt(relief: Relief, positionM: number): number {
  const { ground } = relief;
  if (positionM <= ground[0][0]) return ground[0][1];
  for (let i = 1; i < ground.length; i++) {
    const [startPositionM, startElevationM] = ground[i - 1];
    const [endPositionM, endElevationM] = ground[i];
    if (positionM <= endPositionM) return endPositionM > startPositionM ? startElevationM + ((positionM - startPositionM) / (endPositionM - startPositionM)) * (endElevationM - startElevationM) : endElevationM;
  }
  return ground[ground.length - 1][1];
}

/** The elevation lane at `top`: its label left of the plot, as the lanes' are written, the
 * ground's line, shaded below, and the elevations of its highest and lowest points in view,
 * written over and under them. */
export function drawElevation(
  ctx: CanvasRenderingContext2D,
  relief: Relief,
  top: number,
  viewM: readonly [number, number],
  plotW: number,
  colors: { tick: string; ground: string },
) {
  const yOf = elevationY(relief, top);
  ctx.font = CANVAS_FONT;
  ctx.fillStyle = colors.tick;
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  ctx.fillText("Elevation", LANE.left - 12, top + ELEVATION.h / 2);

  const [viewMinM, viewMaxM] = viewM;
  const xOf = (positionM: number) => LANE.left + ((positionM - viewMinM) / (viewMaxM - viewMinM)) * plotW;
  const bottom = top + ELEVATION.h;
  ctx.save();
  ctx.beginPath();
  ctx.rect(LANE.left, top, plotW, ELEVATION.h);
  ctx.clip();
  const points = relief.ground.map(([positionM, elevationM]) => [xOf(positionM), yOf(elevationM)] as const);
  const highest = Math.min(...points.map(([, y]) => y));
  // The ground: shaded from its line down, fading.
  const shade = ctx.createLinearGradient(0, highest, 0, bottom);
  shade.addColorStop(0, withAlpha(colors.ground, 0.22));
  shade.addColorStop(1, withAlpha(colors.ground, 0.03));
  ctx.beginPath();
  ctx.moveTo(points[0][0], bottom);
  for (const [x, y] of points) ctx.lineTo(x, y);
  ctx.lineTo(points[points.length - 1][0], bottom);
  ctx.closePath();
  ctx.fillStyle = shade;
  ctx.fill();
  ctx.beginPath();
  points.forEach(([x, y], i) => (i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
  ctx.strokeStyle = colors.ground;
  ctx.lineWidth = 1.5;
  ctx.lineJoin = "round";
  ctx.stroke();

  // The highest and lowest points in view, their elevations by them, kept inside the plot.
  const shown = relief.ground.filter(([positionM]) => positionM >= viewMinM && positionM <= viewMaxM);
  if (shown.length > 0) {
    const high = shown.reduce((a, b) => (b[1] > a[1] ? b : a));
    const low = shown.reduce((a, b) => (b[1] < a[1] ? b : a));
    const decimals = high[1] - low[1] < 1 ? 2 : 1;
    ctx.font = CANVAS_FONT;
    ctx.fillStyle = colors.tick;
    ctx.textAlign = "center";
    const write = ([positionM, elevationM]: [number, number], y: number, baseline: CanvasTextBaseline) => {
      const text = `${elevationM.toFixed(decimals)} m`;
      const half = ctx.measureText(text).width / 2;
      ctx.textBaseline = baseline;
      ctx.fillText(text, Math.min(Math.max(xOf(positionM), LANE.left + half + 2), LANE.left + plotW - half - 2), y);
    };
    if (relief.flat) {
      // One elevation: said once, in the middle.
      write([(viewMinM + viewMaxM) / 2, high[1]], yOf(high[1]) - 5, "bottom");
    } else {
      write(high, yOf(high[1]) - 5, "bottom");
      write(low, yOf(low[1]) + 5, "top");
    }
  }
  ctx.restore();
}

/** The slope in degrees of the line best through `points` (x, z): a window's ground. */
export function slopeDegrees(points: [number, number][]): number | null {
  if (points.length < 2) return null;
  const meanPositionM = points.reduce((sum, [positionM]) => sum + positionM, 0) / points.length;
  const meanElevationM = points.reduce((sum, [, elevationM]) => sum + elevationM, 0) / points.length;
  let crossDeviationSumM2 = 0;
  let squaredDeviationSumM2 = 0;
  for (const [positionM, elevationM] of points) {
    crossDeviationSumM2 += (positionM - meanPositionM) * (elevationM - meanElevationM);
    squaredDeviationSumM2 += (positionM - meanPositionM) ** 2;
  }
  return squaredDeviationSumM2 > 0 ? (Math.atan(Math.abs(crossDeviationSumM2 / squaredDeviationSumM2)) * 180) / Math.PI : null;
}
