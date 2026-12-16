import { num } from "../../kit/numbers";
import type { PlotArea, PlotRef } from "../../plots/LinePlot";
import { WATER_TABLE_COLOUR } from "../../plots/plotDraw";
import type { Range } from "../../plots/useZoom";
import type { SchemaSoilColumn as SoilColumn } from "../../schema";

// A layered column against depth: a Vs profile's or a soil column's values as steps down it, a
// soil column's layers as bands, as sigpipe's figure draws them.

// A band's ends, past the plot's sides at any zoom.
const ACROSS = 1e6;
// The line between two layers, as sigpipe's figure draws it.
const INTERFACE_COLOUR = "#ffffff";
// A soil without a colour of its own, as the petro sections draw one.
const SOIL_COLOUR = "#999999";

/** A layered column's `values` as steps down it, each from its layer's top (`tops`, m) to the
 * next's, the last down to `bottom`. */
export function steps(tops: number[], values: number[], bottom: number): [number, number][] {
  const points: [number, number][] = [];
  tops.forEach((top, i) => {
    const next = i + 1 < tops.length ? tops[i + 1] : bottom;
    points.push([values[i], top], [values[i], next]);
  });
  return points;
}

/** A soil column's marks, as sigpipe's figure draws it: each layer a band in its soil's colour,
 * its soil, thickness and N written in it (where it fits) and named where the pointer is over it;
 * a white line at each interface and the water table at its depth; down to its bottom, or to the
 * water table below it. No axis across: the column's width means nothing. */
export function soilColumnMarks(column: SoilColumn): { areas: PlotArea[]; refs: PlotRef[]; depthRangeM: Range } {
  const { soils, thicknesses_m: thicknessesM, coordination_numbers: coordinationNumbers } = column;
  const tops = thicknessesM.map((_, i) => thicknessesM.slice(0, i).reduce((a, b) => a + b, 0));
  const bottomM = thicknessesM.reduce((a, b) => a + b, 0);
  const areas = soils.map(
    (soil, i): PlotArea => ({
      label: `${soil} · ${num(thicknessesM[i])} m · N ${num(coordinationNumbers[i])}`,
      written: true,
      color: column.soil_colors[soil] ?? SOIL_COLOUR,
      polygon: [
        [-ACROSS, tops[i]],
        [ACROSS, tops[i]],
        [ACROSS, tops[i] + thicknessesM[i]],
        [-ACROSS, tops[i] + thicknessesM[i]],
      ],
    }),
  );
  const refs: PlotRef[] = [
    ...tops.slice(1).map((at): PlotRef => ({ axis: "y", at, label: "", color: INTERFACE_COLOUR, dash: [] })),
    { axis: "y", at: column.water_table_depth_m, label: "", color: WATER_TABLE_COLOUR, waterTable: true },
  ];
  return { areas, refs, depthRangeM: [0, Math.max(bottomM, column.water_table_depth_m) * 1.04] };
}
