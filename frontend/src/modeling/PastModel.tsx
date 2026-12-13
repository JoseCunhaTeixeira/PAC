// The ground a shot's run carries past the model's sides, faded under the model's frame: past its
// sides, a drawing's ground is its end columns' (sigpipe's drawing), each painted over the stretch
// the run computes there (model's pastModelM) as the section paints the model: its picture's end
// cells, the empty ground's hatch under the surface where the drawing leaves some, and where the
// soils are shown, the end column's parts filled as PartFills fills them (columnParts).

import { useMemo } from "react";
import { POSITION_MARGIN_M } from "../kit/numbers";
import { COLOR_MAPS } from "../plots/colormaps";
import { paintValues } from "./colors";
import { GridCells } from "./GridCells";
import { columnParts, surfaceDepthM } from "./model";
import { EMPTY_GROUND, type View } from "./sectionView";
import type { SchemaDrawing as Drawing, SchemaShearVelocityPicture as ShearVelocityPicture } from "../schema";

/** A layer or a shape of a drawing. */
type Part = Drawing["layers"][number] | Drawing["shapes"][number];

export function PastModel({
  spansM,
  drawing,
  grid,
  surfaceM,
  empty,
  parts,
  view,
  sx,
  sz,
}: {
  /** The stretches past the model's sides (m along the line), the left one first. */
  spansM: [number, number][];
  drawing: Drawing;
  /** The model's picture, its Vs: its end cells carried. */
  grid: ShearVelocityPicture;
  /** The surface as drawn (null: none, the section's top). */
  surfaceM: number[][] | null;
  /** Whether the drawing leaves ground empty: hatched under the surface, as in the model. */
  empty: boolean;
  /** The parts as drawn, and each one's colour (fillOf, PartFills'), where the soils are shown. */
  parts: { interfacesM: number[][][]; shapesM: number[][][]; fillOf(part: Part): string | undefined } | null;
  view: View;
  sx: (xM: number) => number;
  sz: (depthM: number) => number;
}) {
  const [startM, endM] = drawing.span_m;
  const rows = grid.shear_velocities_m_per_s;
  const columns = rows[0]?.length ?? 0;
  // The picture's end cells a side, painted on a canvas one cell across.
  const paints = useMemo(
    () =>
      [0, columns - 1].map(
        (column) => (pixels: Uint8ClampedArray) =>
          paintValues(
            rows.map((row) => [row[column]]),
            grid.min_shear_velocity_m_per_s,
            grid.max_shear_velocity_m_per_s,
            COLOR_MAPS.shear_velocity,
            pixels,
          ),
      ),
    [rows, columns, grid.min_shear_velocity_m_per_s, grid.max_shear_velocity_m_per_s],
  );
  return (
    <g className="past-model">
      {spansM.map(([fromM, toM]) => {
        const left = fromM < startM;
        // The model's end column, a float's breadth inside its side.
        const atM = left ? startM + POSITION_MARGIN_M : endM - POSITION_MARGIN_M;
        const [x, width] = [sx(fromM), (toM - fromM) * view.xPxPerM];
        const surfaceDepth = surfaceDepthM(surfaceM, atM);
        return (
          <g key={left ? "left" : "right"}>
            {empty && (
              <rect x={x} y={sz(surfaceDepth)} width={width} height={(drawing.depth_m - surfaceDepth) * view.zPxPerM} fill={EMPTY_GROUND} />
            )}
            <GridCells
              x={x}
              y={sz(0)}
              width={width}
              height={grid.depth_m * view.zPxPerM}
              columns={1}
              rows={rows.length}
              paint={paints[left ? 0 : 1]}
              className="picture"
            />
            {parts &&
              columnParts(parts.interfacesM, surfaceM, parts.shapesM, drawing.depth_m, atM).map(({ part, index, topM, bottomM }) => (
                <rect
                  key={`${part} ${index} ${topM}`}
                  x={x}
                  y={sz(topM)}
                  width={width}
                  height={(bottomM - topM) * view.zPxPerM}
                  fill={parts.fillOf(part === "layer" ? drawing.layers[index] : drawing.shapes[index]) ?? EMPTY_GROUND}
                />
              ))}
          </g>
        );
      })}
    </g>
  );
}
