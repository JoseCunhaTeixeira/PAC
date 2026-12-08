import { gistSternR } from "./colormaps";

/** A dispersion image's heatmap at its native resolution (a column a frequency, a row a
 * velocity, the fastest at the top), each frequency scaled to its own maximum, squared, in the
 * colours PAC draws dispersion images with. */
export function dispersionHeatmap(fvMap: number[][]): HTMLCanvasElement {
  const frequencyCount = fvMap.length;
  const velocityCount = frequencyCount > 0 ? fvMap[0].length : 0;
  const off = document.createElement("canvas");
  off.width = frequencyCount;
  off.height = velocityCount;
  const octx = off.getContext("2d");
  if (octx && frequencyCount > 0 && velocityCount > 0) {
    const imgData = octx.createImageData(frequencyCount, velocityCount);
    for (let i = 0; i < frequencyCount; i++) {
      const row = fvMap[i];
      let max = 0;
      for (let j = 0; j < velocityCount; j++) max = Math.max(max, row[j]);
      if (max <= 0) max = 1;
      for (let j = 0; j < velocityCount; j++) {
        const [r, g, b] = gistSternR((row[j] / max) ** 2);
        const idx = ((velocityCount - 1 - j) * frequencyCount + i) * 4;
        imgData.data[idx] = r;
        imgData.data[idx + 1] = g;
        imgData.data[idx + 2] = b;
        imgData.data[idx + 3] = 255;
      }
    }
    octx.putImageData(imgData, 0, 0);
  }
  return off;
}

/** A small dispersion image's heatmap (each frequency already scaled 0 to 255; rows the
 * velocities from the lowest, columns the frequencies), the fastest at the top, squared, in the
 * same colours. */
export function thumbHeatmap(image: number[][]): HTMLCanvasElement {
  const velocityCount = image.length;
  const frequencyCount = velocityCount > 0 ? image[0].length : 0;
  const off = document.createElement("canvas");
  off.width = frequencyCount;
  off.height = velocityCount;
  const octx = off.getContext("2d");
  if (octx && frequencyCount > 0 && velocityCount > 0) {
    const imgData = octx.createImageData(frequencyCount, velocityCount);
    for (let j = 0; j < velocityCount; j++) {
      for (let i = 0; i < frequencyCount; i++) {
        const [r, g, b] = gistSternR((image[j][i] / 255) ** 2);
        const idx = ((velocityCount - 1 - j) * frequencyCount + i) * 4;
        imgData.data[idx] = r;
        imgData.data[idx + 1] = g;
        imgData.data[idx + 2] = b;
        imgData.data[idx + 3] = 255;
      }
    }
    octx.putImageData(imgData, 0, 0);
  }
  return off;
}
