import { COLOR_MAPS } from "./colormaps";

/** A dispersion image's heatmap at its native resolution (a column a frequency, a row a
 * velocity, the fastest at the top), each frequency scaled to its own maximum, squared, in the
 * colours PAC draws dispersion images with. */
export function dispersionHeatmap(energies: number[][]): HTMLCanvasElement {
  const frequencyCount = energies.length;
  const velocityCount = frequencyCount > 0 ? energies[0].length : 0;
  const heatmapCanvas = document.createElement("canvas");
  heatmapCanvas.width = frequencyCount;
  heatmapCanvas.height = velocityCount;
  const heatmapContext = heatmapCanvas.getContext("2d");
  if (heatmapContext && frequencyCount > 0 && velocityCount > 0) {
    const imageData = heatmapContext.createImageData(frequencyCount, velocityCount);
    for (let i = 0; i < frequencyCount; i++) {
      const row = energies[i];
      let max = 0;
      for (let j = 0; j < velocityCount; j++) max = Math.max(max, row[j]);
      if (max <= 0) max = 1;
      for (let j = 0; j < velocityCount; j++) {
        const [r, g, b] = COLOR_MAPS.dispersion_energy((row[j] / max) ** 2);
        const byteIndex = ((velocityCount - 1 - j) * frequencyCount + i) * 4;
        imageData.data[byteIndex] = r;
        imageData.data[byteIndex + 1] = g;
        imageData.data[byteIndex + 2] = b;
        imageData.data[byteIndex + 3] = 255;
      }
    }
    heatmapContext.putImageData(imageData, 0, 0);
  }
  return heatmapCanvas;
}

/** A small dispersion image's heatmap (each frequency already scaled 0 to 255; rows the
 * velocities from the lowest, columns the frequencies), the fastest at the top, squared, in the
 * same colours. */
export function thumbHeatmap(image: number[][]): HTMLCanvasElement {
  const velocityCount = image.length;
  const frequencyCount = velocityCount > 0 ? image[0].length : 0;
  const heatmapCanvas = document.createElement("canvas");
  heatmapCanvas.width = frequencyCount;
  heatmapCanvas.height = velocityCount;
  const heatmapContext = heatmapCanvas.getContext("2d");
  if (heatmapContext && frequencyCount > 0 && velocityCount > 0) {
    const imageData = heatmapContext.createImageData(frequencyCount, velocityCount);
    for (let j = 0; j < velocityCount; j++) {
      for (let i = 0; i < frequencyCount; i++) {
        const [r, g, b] = COLOR_MAPS.dispersion_energy((image[j][i] / 255) ** 2);
        const byteIndex = ((velocityCount - 1 - j) * frequencyCount + i) * 4;
        imageData.data[byteIndex] = r;
        imageData.data[byteIndex + 1] = g;
        imageData.data[byteIndex + 2] = b;
        imageData.data[byteIndex + 3] = 255;
      }
    }
    heatmapContext.putImageData(imageData, 0, 0);
  }
  return heatmapCanvas;
}
