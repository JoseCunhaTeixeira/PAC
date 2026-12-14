// The ground a shot's run computes past the model, faded under the model's frame, as sigpipe's
// drawing carries it there (model's pastModelM), each stretch painted as the section paints the
// model, within where the run's absorbing layers begin. Past a side, the end column, flat: its
// picture's end cells, the empty ground's hatch under the surface where the drawing leaves some,
// and where the soils are shown, the end column's parts filled as PartFills fills them
// (columnParts). Under the model's bottom, what lies under the shapes: the half-space (the
// drawing's last layer, filled as its part), or over a background, its bottom cells carried down
// (the picture's bottom row under the model, its end cells beside it).

import { useId, useMemo } from "react";
import { POSITION_MARGIN_M } from "../kit/numbers";
import { COLOR_MAPS } from "../plots/colormaps";
import { paintValues } from "./colors";
import { GridCells } from "./GridCells";
import { columnParts, surfaceDepthM, type PastModelM } from "./model";
import { EMPTY_GROUND, type View } from "./sectionView";
import type { SchemaDrawing as Drawing, SchemaShearVelocityPicture as ShearVelocityPicture } from "../schema";

/** A layer or a shape of a drawing. */
type Part = Drawing["layers"][number] | Drawing["shapes"][number];

export function PastModel({
  pastM,
  drawing,
  grid,
  surfaceM,
  empty,
  fillOf,
  parts,
  view,
  sx,
  sz,
}: {
  /** Where the run computes the ground past the model. */
  pastM: PastModelM;
  drawing: Drawing;
  /** The model's picture, its Vs: its end cells carried. */
  grid: ShearVelocityPicture;
  /** The surface as drawn (null: none, the section's top). */
  surfaceM: number[][] | null;
  /** Whether the drawing leaves ground empty: hatched under the surface, as in the model. */
  empty: boolean;
  /** A part's colour (a soil its type's, an elastic part its Vs; undefined: not known yet,
   * hatched as empty ground). */
  fillOf(part: Part): string | undefined;
  /** The parts as drawn, where the soils are shown. */
  parts: { interfacesM: number[][][]; shapesM: number[][][] } | null;
  view: View;
  sx: (xM: number) => number;
  sz: (depthM: number) => number;
}) {
  const [startM, endM] = drawing.span_m;
  const rows = grid.shear_velocities_m_per_s;
  const columns = rows[0]?.length ?? 0;
  // The picture's end columns and its bottom row's end cells, the left one first, and that row,
  // each painted on a canvas a pixel a cell.
  const paints = useMemo(() => {
    const painting = (values: (number | null)[][]) => (pixels: Uint8ClampedArray) =>
      paintValues(values, grid.min_shear_velocity_m_per_s, grid.max_shear_velocity_m_per_s, COLOR_MAPS.shear_velocity, pixels);
    const bottom = rows[rows.length - 1] ?? [];
    return {
      sides: [0, columns - 1].map((column) => painting(rows.map((row) => [row[column]]))),
      corners: [0, columns - 1].map((column) => painting([[bottom[column]]])),
      bottom: painting([bottom]),
    };
  }, [rows, columns, grid.min_shear_velocity_m_per_s, grid.max_shear_velocity_m_per_s]);
  // Where the run's absorbing layers begin, its own clip's id (an SVG reference takes letters and
  // digits): the picture's bottom row reaches half a cell past the model's sides.
  const within = `modeling-past-${useId().replace(/[^A-Za-z0-9]/g, "")}`;
  const across = (fromM: number, toM: number) => ({ x: sx(fromM), width: (toM - fromM) * view.xPxPerM });
  const down = (topM: number, bottomM: number) => ({ y: sz(topM), height: (bottomM - topM) * view.zPxPerM });
  const [belowTopM, belowBottomM] = pastM.belowM ?? [drawing.depth_m, drawing.depth_m];
  const below = down(belowTopM, belowBottomM);
  const halfSpace = drawing.layers.at(-1);
  // Beside the model, its end column, a float's breadth inside its side: the left one first.
  const sides = pastM.sidesM.map(([fromM, toM]) => ({ fromM, toM, end: fromM < startM ? 0 : 1 }));
  return (
    <g className="past-model">
      <defs>
        <clipPath id={within}>
          <rect {...across(...pastM.acrossM)} {...down(0, belowBottomM)} />
        </clipPath>
      </defs>
      <g clipPath={`url(#${within})`}>
        {sides.map(({ fromM, toM, end }) => {
          const atM = end === 0 ? startM + POSITION_MARGIN_M : endM - POSITION_MARGIN_M;
          const surfaceDepth = surfaceDepthM(surfaceM, atM);
          return (
            <g key={end}>
              {empty && <rect {...across(fromM, toM)} {...down(surfaceDepth, drawing.depth_m)} fill={EMPTY_GROUND} />}
              <GridCells
                {...across(fromM, toM)}
                {...down(0, grid.depth_m)}
                columns={1}
                rows={rows.length}
                paint={paints.sides[end]}
                className="picture"
              />
              {parts &&
                columnParts(drawing, parts.interfacesM, surfaceM, parts.shapesM, atM).map(({ part, index, topM, bottomM }) => (
                  <rect
                    key={`${part} ${index} ${topM}`}
                    {...across(fromM, toM)}
                    {...down(topM, bottomM)}
                    fill={fillOf(part === "layer" ? drawing.layers[index] : drawing.shapes[index]) ?? EMPTY_GROUND}
                  />
                ))}
            </g>
          );
        })}
        {pastM.belowM &&
          (halfSpace ? (
            <rect {...across(...pastM.acrossM)} {...below} fill={fillOf(halfSpace) ?? EMPTY_GROUND} />
          ) : (
            <>
              {empty && <rect {...across(...pastM.acrossM)} {...below} fill={EMPTY_GROUND} />}
              <GridCells {...across(grid.start_m, grid.end_m)} {...below} columns={columns} rows={1} paint={paints.bottom} className="picture" />
              {sides.map(({ fromM, toM, end }) => (
                <GridCells key={end} {...across(fromM, toM)} {...below} columns={1} rows={1} paint={paints.corners[end]} className="picture" />
              ))}
            </>
          ))}
      </g>
    </g>
  );
}
