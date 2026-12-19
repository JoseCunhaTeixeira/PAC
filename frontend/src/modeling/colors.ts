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

/** The CSS colour of `value` on a picture in `color`'s colours (a colour map), from `least` to
 * `greatest`: its cells' colour. */
export function valueColor(
  value: number,
  least: number | null,
  greatest: number | null,
  color: (fraction: number) => [number, number, number],
): string {
  const [r, g, b] = color(pictureLevel(value, least, greatest));
  return `rgb(${r} ${g} ${b})`;
}

/** The CSS colour of `shearVelocityMPerS` on the grid's Vs picture, from `lowMPerS` to
 * `highMPerS`: its cells' colour. */
export function shearVelocityColor(
  shearVelocityMPerS: number,
  lowMPerS: number | null,
  highMPerS: number | null,
): string {
  return valueColor(shearVelocityMPerS, lowMPerS, highMPerS, COLOR_MAPS.shear_velocity);
}

/** A grid's values (a picture's: a row a depth from the surface down, a column a position, null
 * where a cell holds none) painted into `pixels` (RGBA, a pixel a cell, row by row from the top)
 * in `color`'s colours (a colour map: `least` at 0, `greatest` at 1, pictureLevel's), clear where
 * a cell holds none. */
export function paintValues(
  values: readonly (readonly (number | null)[])[],
  least: number | null,
  greatest: number | null,
  color: (fraction: number) => [number, number, number],
  pixels: Uint8ClampedArray,
): void {
  const levels = Array.from({ length: 256 }, (_, level) => color(level / 255));
  const columns = values.length > 0 ? values[0].length : 0;
  values.forEach((row, r) =>
    row.forEach((value, c) => {
      const i = 4 * (r * columns + c);
      if (value === null) {
        pixels.fill(0, i, i + 4);
        return;
      }
      const [red, green, blue] = levels[Math.round(255 * pictureLevel(value, least, greatest))];
      pixels[i] = red;
      pixels[i + 1] = green;
      pixels[i + 2] = blue;
      pixels[i + 3] = 255;
    }),
  );
}
