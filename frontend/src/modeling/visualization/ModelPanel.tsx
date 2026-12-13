// Visualization's model: the made line's ground as its records were made over it, from the line's
// own files: the property picked (Vs, Vp, or its densities where known) painted over the section
// in cividis, or a soil drawing's parts filled as sigpipe reads the drawing (PartFills): a soil its
// soil's colour, an elastic part its Vs in soft greys, the grid's soft greys under all. Over
// either, the pieces one sees of the interfaces and the shapes, the surface and the water table,
// the receivers ▽ and the shots ★ where they stand, as the Computing page draws them; a drag pans,
// the wheel zooms. The soils' names and colours are sigpipe's, as the line's model gives them. A
// ground not drawn (a line made by code) is framed by its line and its deepest change, its
// boundaries drawn as pieces (a fault's line among them), the place alone under the pointer: no
// part of a drawing holds it.

import { useMemo } from "react";
import { softGreys } from "../../plots/colormaps";
import { Card, Failed, Loading, Segmented } from "../../kit/kit";
import { capitalized } from "../../kit/tips";
import { num } from "../../kit/numbers";
import { useJson } from "../../kit/useJson";
import { lineUrls } from "../api";
import { paintValues, pictureLevel } from "../colors";
import { GridCells } from "../GridCells";
import { offered, pictured, type Shown, valueAt } from "../madeLine";
import { drawnWaterTable, layerAt, shapeAt, soilColor, standingDepthM } from "../model";
import { SectionPlot } from "../SectionPlot";
import { placeReadout, useLooked, useSectionView } from "../sectionView";
import { PartFills, SoilsLegend } from "../PartFills";
import type { SchemaLineModel as LineModel } from "../../schema";

export function ModelPanel({
  line,
  shown,
  onShown,
}: {
  line: string;
  /** What is shown: the address's (null, or one not offered: Vs). */
  shown: Shown | null;
  onShown(shown: Shown): void;
}) {
  const model = useJson<LineModel>(lineUrls.model(line));
  if (model.error) return <Failed title="The line's model could not be read">{model.error}</Failed>;
  if (!model.data) return <Loading what="Reading the line's model…" height={560} />;
  const choices = offered(model.data);
  const picked = choices.find((choice) => choice.value === shown)?.value ?? choices[0].value;
  return (
    <Card aside={<Segmented label="Shown" value={picked} options={choices} onChange={onShown} />} className="made-line-card" plots>
      <ModelSection model={model.data} shown={picked} />
    </Card>
  );
}

function ModelSection({ model, shown }: { model: LineModel; shown: Shown }) {
  const { drawing } = model;
  const plot = useSectionView(model.span_m, model.depth_m);
  const { handlers, cursorM, cursor, zoomBox } = useLooked(plot);
  const { sx, sz, view } = plot;
  const property = pictured(model, shown);
  // The property in its colour map, its value read under the pointer; under the soils, the
  // ground's Vs in soft greys.
  const shear = model.shear_velocity_picture;
  const picture = property?.picture ?? shear;
  const values = property?.values ?? shear.shear_velocities_m_per_s;
  const [least, greatest] = property?.bar
    ? [property.bar.low, property.bar.high]
    : [shear.min_shear_velocity_m_per_s, shear.max_shear_velocity_m_per_s];
  const color = property?.color ?? softGreys;
  const paint = useMemo(
    () => (pixels: Uint8ClampedArray) => paintValues(values, least, greatest, color, pixels),
    [values, least, greatest, color],
  );
  const value = property && cursorM ? valueAt(picture, values, cursorM) : null;
  const surfaceM = model.drawn_surface_m;
  // The part of the drawing under the pointer, under the surface: the first shape holding it, else
  // its layer.
  const layer = drawing && cursorM ? layerAt(model.drawn_interfaces_m, surfaceM, cursorM) : -1;
  const shape = drawing && cursorM && layer >= 0 ? shapeAt(model.drawn_shapes_m, cursorM) : -1;
  const pointed = shape >= 0 ? drawing?.shapes[shape] : layer >= 0 ? drawing?.layers[layer] : undefined;
  return (
    <div className="made-line-plot">
      <SectionPlot
        plot={plot}
        spanM={model.span_m}
        depthM={model.depth_m}
        label="The made line's model"
        cursor={cursor}
        zoomBox={zoomBox}
        under={
          <>
            <GridCells
              x={sx(picture.start_m)}
              y={sz(0)}
              width={(picture.end_m - picture.start_m) * view.xPxPerM}
              height={picture.depth_m * view.zPxPerM}
              columns={values[0]?.length ?? 0}
              rows={values.length}
              paint={paint}
              className="picture"
            />
            {!property && drawing && (
              <PartFills
                drawing={drawing}
                section={model}
                view={view}
                fillOf={({ name, material }) =>
                  soilColor(model, name) ??
                  (material.kind === "elastic"
                    ? `rgb(${softGreys(pictureLevel(material.shear_velocity_m_per_s, shear.min_shear_velocity_m_per_s, shear.max_shear_velocity_m_per_s)).join(" ")})`
                    : undefined)
                }
              />
            )}
          </>
        }
        pieces={[...model.interface_pieces_m, ...model.shape_pieces_m].flat().map((pointsM) => ({ pointsM }))}
        surfaceM={surfaceM}
        waterTable={drawnWaterTable(model.drawn_water_table_m, model.water_table_pieces)}
        receivers={model.receiver_positions_m.map((xM, i) => ({
          xM,
          depthM: standingDepthM(surfaceM, xM, model.receiver_depths_m[i]),
        }))}
        shots={model.shot_positions_m.map((xM, i) => ({ xM, depthM: standingDepthM(surfaceM, xM, model.shot_depths_m[i]) }))}
        bar={property?.bar ?? null}
        legend={shown === "soils" && <SoilsLegend section={model} />}
        readout={
          cursorM && [
            ...placeReadout(cursorM),
            ...(pointed ? [pointed.name] : []),
            ...(pointed && model.soil_names[pointed.name] ? [capitalized(model.soil_names[pointed.name])] : []),
            ...(property && value !== null ? [`${property.name} ${num(value)} ${property.unit}`] : []),
          ]
        }
        handlers={handlers}
      />
    </div>
  );
}
