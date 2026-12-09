// The ground's colours: Vs in cividis, from the least (dark blue) to the most (yellow), as PAC
// draws a Vs section, for the painted grid and the regions' swatches alike.

import { cividis } from "../components/colormaps";

/** The colour of each grey level (0: the least Vs, 255: the most), as r, g, b. */
const LEVELS = Array.from({ length: 256 }, (_, level) => cividis(level / 255));

/** The CSS colour of `shearVelocityMPerS` between `lowMPerS` and `highMPerS`. */
export function shearVelocityColor(
  shearVelocityMPerS: number,
  lowMPerS: number | null,
  highMPerS: number | null,
): string {
  const level =
    lowMPerS === null || highMPerS === null || highMPerS <= lowMPerS
      ? 128
      : Math.round((255 * (shearVelocityMPerS - lowMPerS)) / (highMPerS - lowMPerS));
  const [r, g, b] = LEVELS[Math.min(Math.max(level, 0), 255)];
  return `rgb(${r} ${g} ${b})`;
}

/** The grid's picture (grey levels, transparent where a cell is empty) in the ground's colours:
 * a data URL. */
export async function colored(png: string): Promise<string> {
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
    const [r, g, b] = LEVELS[data[i]];
    data[i] = r;
    data[i + 1] = g;
    data[i + 2] = b;
  }
  context.putImageData(pixels, 0, 0);
  return canvas.toDataURL();
}
