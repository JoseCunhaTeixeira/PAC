// The ground's colours: Vs in its colour map (COLOR_MAPS: terrain, as Processing draws an inverted
// Vs), from the least to the most, for the painted grid and the layers' and shapes' swatches alike;
// a grid's values painted in any colour map.

import { COLOR_MAPS } from "../plots/colormaps";

/** Where `value` lies on a grid's picture of the values from `least` to `greatest`: a level
 * (one of 256), 0 the least, 1 the greatest; 0 where the grid holds one value (views' _pictured
 * gives it as both), or none. */
export function pictureLevel(value: number, least: number | null, greatest: number | null): number {
  if (least === null || greatest === null || greatest <= least) return 0;
  return Math.min(Math.max(Math.round((255 * (value - least)) / (greatest - least)), 0), 255) / 255;
}

/** The CSS colour of `shearVelocityMPerS` on the grid's Vs picture, from `lowMPerS` to
 * `highMPerS`: its cells' colour. */
export function shearVelocityColor(
  shearVelocityMPerS: number,
  lowMPerS: number | null,
  highMPerS: number | null,
): string {
  const [r, g, b] = COLOR_MAPS.shear_velocity(pictureLevel(shearVelocityMPerS, lowMPerS, highMPerS));
  return `rgb(${r} ${g} ${b})`;
}

/** A grid's values (a picture's: a row a depth from the surface down, a column a position, null
 * where a cell holds none) painted a pixel a cell in `color`'s colours (a colour map: `least` at
 * 0, `greatest` at 1, pictureLevel's), transparent where a cell holds none: a data URL. */
export function painted(
  values: readonly (readonly (number | null)[])[],
  least: number | null,
  greatest: number | null,
  color: (fraction: number) => [number, number, number],
): string {
  const levels = Array.from({ length: 256 }, (_, level) => color(level / 255));
  const rows = values.length;
  const columns = rows > 0 ? values[0].length : 0;
  const canvas = document.createElement("canvas");
  canvas.width = columns;
  canvas.height = rows;
  if (rows === 0 || columns === 0) return canvas.toDataURL();
  const context = canvas.getContext("2d")!;
  const pixels = context.createImageData(columns, rows);
  const data = pixels.data;
  values.forEach((row, r) =>
    row.forEach((value, c) => {
      if (value === null) return;
      const [red, green, blue] = levels[Math.round(255 * pictureLevel(value, least, greatest))];
      const i = 4 * (r * columns + c);
      data[i] = red;
      data[i + 1] = green;
      data[i + 2] = blue;
      data[i + 3] = 255;
    }),
  );
  context.putImageData(pixels, 0, 0);
  return canvas.toDataURL();
}
