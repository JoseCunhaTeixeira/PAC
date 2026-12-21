// A drawing's parts as the Modeling pages fill them over a section's picture, and its soils'
// legend. The soils' names and colours are sigpipe's (soil_names, soil_colors; model's soilColor),
// as the server answers them for the drawing: the Drawing page's preview, Visualization's
// modeled profile.

import { useId } from "react";
import { capitalized } from "../kit/tips";
import { layerTopsM } from "./model";
import { EMPTY_GROUND, plotted, type View } from "./sectionView";
import type { SchemaDrawing as Drawing, SchemaPreview as Preview } from "../schema";

/** What the server answers of a drawing's section that its parts are filled from: a preview's, a
 * modeled profile's model's. */
export type DrawnParts = Pick<
  Preview,
  "drawn_interfaces_m" | "drawn_shapes_m" | "drawn_surface_m" | "drawn_water_table_m" | "water_table_pieces" | "soil_names" | "soil_colors"
>;

/** A layer or a shape of a drawing. */
type Part = Drawing["layers"][number] | Drawing["shapes"][number];

/** The layers and the shapes of `drawing` filled as sigpipe reads the drawing: each layer from its
 * top down (layerTopsM; the deeper painted over), then each shape, the last first (the first on
 * top), under the surface; each in `fillOf`'s colour (undefined: not known yet, as a soil the
 * server has not named, hatched as empty ground). */
export function PartFills({
  drawing,
  section,
  view,
  fillOf,
}: {
  drawing: Drawing;
  section: DrawnParts;
  view: View;
  fillOf(part: Part): string | undefined;
}) {
  const [startM, endM] = drawing.span_m;
  const bottomM = [
    [endM, drawing.depth_m],
    [startM, drawing.depth_m],
  ];
  const tops = layerTopsM(section.drawn_interfaces_m, section.drawn_surface_m, drawing.span_m);
  const underSurface = useId();
  return (
    <g className="parts">
      <defs>
        <clipPath id={underSurface}>
          <polygon points={plotted([...tops[0], ...bottomM], view)} />
        </clipPath>
      </defs>
      <g clipPath={`url(#${underSurface})`}>
        {drawing.layers.map((layer, i) => (
          <polygon key={`layer ${i}`} points={plotted([...tops[i], ...bottomM], view)} fill={fillOf(layer) ?? EMPTY_GROUND} />
        ))}
        {drawing.shapes
          .map((shape, i) => <polygon key={`shape ${i}`} points={plotted(section.drawn_shapes_m[i], view)} fill={fillOf(shape) ?? EMPTY_GROUND} />)
          .reverse()}
      </g>
    </g>
  );
}

/** The soils as their parts are filled, and the water table's lines drawn: solid in the soils,
 * dashed under them. */
export function SoilsLegend({ section }: { section: DrawnParts }) {
  return (
    <>
      {Object.entries(section.soil_colors).map(([soil, color]) => (
        <span key={soil}>
          <i className="area" style={{ background: color }} />
          {capitalized(soil)}
        </span>
      ))}
      {section.water_table_pieces.some((piece) => piece.in_soils) && (
        <span>
          <i style={{ color: "var(--blue)" }} />
          Water table
        </span>
      )}
      {section.water_table_pieces.some((piece) => !piece.in_soils) && (
        <span>
          <i className="dashed" style={{ color: "var(--blue)" }} />
          Water table under the soils
        </span>
      )}
    </>
  );
}
