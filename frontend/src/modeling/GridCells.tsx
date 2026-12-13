// A grid's cells on a section's svg: a pixel a cell on a canvas, stretched over the grid's
// rectangle. Painted on the shown canvas itself, never read back from another: a browser that
// guards against fingerprinting (LibreWolf) gives a canvas's read-back as noise.

import { useLayoutEffect, useRef } from "react";

interface Props {
  /** The grid's rectangle on the svg (px): its top left corner, its width and its height. */
  x: number;
  y: number;
  width: number;
  height: number;
  /** Its cells across (columns) and down (rows). */
  columns: number;
  rows: number;
  /** Fills the cells' pixels (RGBA, row by row from the top); null keeps those painted last. */
  paint: ((pixels: Uint8ClampedArray) => void) | null;
  /** How the cells look (`picture`: each a sharp square; `waves-frame`: blended). */
  className: string;
}

export function GridCells({ x, y, width, height, columns, rows, paint, className }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null);
  // Painted before the page shows the canvas: a canvas resized is clear until painted again.
  useLayoutEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context || !paint || columns === 0 || rows === 0) return;
    const image = context.createImageData(columns, rows);
    paint(image.data);
    context.putImageData(image, 0, 0);
  }, [paint, columns, rows]);
  return (
    <foreignObject x={x} y={y} width={Math.max(width, 0)} height={Math.max(height, 0)}>
      <canvas ref={canvas} width={columns} height={rows} className={`cells ${className}`} />
    </foreignObject>
  );
}
