// The ground's colours: Vs in its colour map (COLOR_MAPS: terrain, as Processing draws an inverted
// Vs), from the least to the most, for the painted grid and the layers' and shapes' swatches alike;
// a picture of the grid in any colour map.

import { COLOR_MAPS } from "../plots/colormaps";

/** Where `value` lies on a grid's picture of the values from `least` to `greatest`, as views'
 * _pictured greys its cells: a grey level, 0 the least, 1 the greatest; 0 where the grid holds
 * one value, or none. */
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

/** The grid's picture (grey levels, transparent where a cell is empty) in `color`'s colours (a
 * colour map: the least at 0, the greatest at 1): a data URL. */
export async function colored(png: string, color: (fraction: number) => [number, number, number]): Promise<string> {
  const levels = Array.from({ length: 256 }, (_, level) => color(level / 255));
  const image = new Image();
  image.src = png;
  await image.decode();
  const canvas = document.createElement("canvas");
  canvas.width = image.width;
  canvas.height = image.height;
  const context = canvas.getContext("2d")!;
  context.drawImage(image, 0, 0);
  const pixels = context.getImageData(0, 0, canvas.width, canvas.height);
  const data = pixels.data;
  for (let i = 0; i < data.length; i += 4) {
    const [r, g, b] = levels[data[i]];
    data[i] = r;
    data[i + 1] = g;
    data[i + 2] = b;
  }
  context.putImageData(pixels, 0, 0);
  return canvas.toDataURL();
}
