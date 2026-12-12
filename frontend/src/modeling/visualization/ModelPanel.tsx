// Visualization's model: the made line's ground as its records were made over it, from the line's
// own files: the property picked (Vs, Vp, or its densities where known) painted over the section
// in cividis, or a soil drawing's soils, each layer filled from its top down and each shape over
// them (the first on top), as sigpipe reads the drawing: a soil its soil's colour, an elastic part
// its Vs in soft greys, the grid's soft greys under all. Over either, the pieces one sees of the
// interfaces and the shapes, the surface and the water table, the receivers ▽ and the shots ★ where
// they stand, as the Computing page draws them; a drag pans, the wheel zooms. The soils' names and
// colours are sigpipe's, as the line's model gives them. A ground not drawn (a line made by code)
// is framed by its line and its deepest change, its boundaries drawn as pieces (a fault's line
// among them), the place alone under the pointer: no part of a drawing holds it.

import { useEffect, useState } from "react";
import { softGreys } from "../../plots/colormaps";
import { StrataIcon } from "../../kit/icons";
import { Card, Failed, Loading, Segmented } from "../../kit/kit";
import { useJson } from "../../kit/useJson";
import { lineUrls } from "../api";
import { colored, pictureLevel } from "../colors";
import { offered, pictured, type Shown } from "../madeLine";
import { described, drawnWaterTable, layerAt, layerTopsM, shapeAt, standingDepthM } from "../model";
import { SectionPlot } from "../SectionPlot";
import { placeText, plotted, type SectionView, useLooked, useSectionView } from "../sectionView";
import type { SchemaDrawing as Drawing, SchemaLineModel as LineModel } from "../../schema";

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
    <Card
      title="Its model"
      icon={<StrataIcon size={17} />}
      hint="The ground the line was made over"
      aside={<Segmented label="Shown" value={picked} options={choices} onChange={onShown} />}
      className="made-line-card"
      plots
    >
      <ModelSection model={model.data} shown={picked} />
      {picked === "soils" && <SoilsLegend model={model.data} />}
    </Card>
  );
}

/** `png` (a picture of grey levels) in `color`'s colours (colored): the last one painted while
 * the next is. */
function useColored(png: string, color: (fraction: number) => [number, number, number]): string | null {
  const [painted, setPainted] = useState<string | null>(null);
  useEffect(() => {
    let current = true;
    void colored(png, color).then((href) => current && setPainted(href));
    return () => {
      current = false;
    };
  }, [png, color]);
  return painted;
}

function ModelSection({ model, shown }: { model: LineModel; shown: Shown }) {
  const { drawing } = model;
  const plot = useSectionView(model.span_m, model.depth_m);
  const { handlers, cursorM, cursor, zoomBox, hint } = useLooked(plot);
  const { sx, sz, view } = plot;
  const property = pictured(model, shown);
  // The property in its colour map; under the soils, the ground's Vs in soft greys.
  const picture = property?.picture ?? model.shear_velocity_picture;
  const href = useColored(picture.png, property?.color ?? softGreys);
  const surfaceM = model.surface_curve_m;
  // The part of the drawing under the pointer, under the surface: the first shape holding it, else
  // its layer.
  const layer = drawing && cursorM ? layerAt(model.interface_curves_m, surfaceM, cursorM) : -1;
  const shape = drawing && cursorM && layer >= 0 ? shapeAt(model.shape_curves_m, cursorM) : -1;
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
            {href && (
              <image
                href={href}
                x={sx(picture.start_m)}
                y={sz(0)}
                width={(picture.end_m - picture.start_m) * view.xPxPerM}
                height={picture.depth_m * view.zPxPerM}
                preserveAspectRatio="none"
                className="picture"
              />
            )}
            {!property && drawing && <SoilFills model={model} drawing={drawing} plot={plot} />}
          </>
        }
        pieces={[...model.interface_pieces_m, ...model.shape_pieces_m].flat().map((pointsM) => ({ pointsM }))}
        surfaceM={surfaceM}
        waterTable={drawnWaterTable(model.water_table_curve_m, model.water_table_pieces)}
        receivers={model.receiver_positions_m.map((xM, i) => ({
          xM,
          depthM: standingDepthM(surfaceM, xM, model.receiver_depths_m[i]),
        }))}
        shots={model.shot_positions_m.map((xM, i) => ({ xM, depthM: standingDepthM(surfaceM, xM, model.shot_depths_m[i]) }))}
        bar={property?.bar ?? null}
        readout={
          cursorM ? (
            <>
              <span>{placeText(cursorM)}</span>
              {pointed && (
                <span>
                  {pointed.name}, {described(pointed.material, model.soil_names[pointed.name] ?? null)}
                </span>
              )}
            </>
          ) : (
            <span>{hint}</span>
          )
        }
        handlers={handlers}
      />
    </div>
  );
}

/** The layers and the shapes filled as sigpipe reads the drawing: each layer from its top down
 * (layerTopsM; the deeper painted over), then each shape, the last first (the first on top),
 * under the surface; a soil its soil's colour (sigpipe's legend), an elastic part its Vs in the
 * grid's soft greys, as its cells are. */
function SoilFills({ model, drawing, plot }: { model: LineModel; drawing: Drawing; plot: SectionView }) {
  const { shear_velocity_picture: picture } = model;
  const { view } = plot;
  const [startM, endM] = drawing.span_m;
  const bottomM = [
    [endM, drawing.depth_m],
    [startM, drawing.depth_m],
  ];
  const tops = layerTopsM(model.interface_curves_m, model.surface_curve_m, drawing.span_m);
  const fillOf = (part: { name: string; material: Drawing["layers"][number]["material"] }) => {
    const soil = model.soil_names[part.name];
    if (soil !== undefined) return model.soil_colors[soil];
    const { material } = part;
    return material.kind === "elastic"
      ? `rgb(${softGreys(pictureLevel(material.shear_velocity_m_per_s, picture.min_shear_velocity_m_per_s, picture.max_shear_velocity_m_per_s)).join(" ")})`
      : undefined;
  };
  return (
    <g className="soils">
      <defs>
        <clipPath id="modeling-under-surface">
          <polygon points={plotted([...tops[0], ...bottomM], view)} />
        </clipPath>
      </defs>
      <g clipPath="url(#modeling-under-surface)">
        {drawing.layers.map((layer, i) => (
          <polygon key={`layer ${i}`} points={plotted([...tops[i], ...bottomM], view)} fill={fillOf(layer)} />
        ))}
        {drawing.shapes
          .map((shape, i) => <polygon key={`shape ${i}`} points={plotted(model.shape_curves_m[i], view)} fill={fillOf(shape)} />)
          .reverse()}
      </g>
    </g>
  );
}

/** The soils as their layers and shapes are filled, and the water table's line. */
function SoilsLegend({ model }: { model: LineModel }) {
  return (
    <div className="viz-legend-inline soils-legend" aria-label="Soils">
      {Object.entries(model.soil_colors).map(([soil, color]) => (
        <span key={soil}>
          <i className="area" style={{ background: color }} />
          {soil}
        </span>
      ))}
      {model.water_table_curve_m && (
        <span>
          <i className="water-table" />
          Water table
        </span>
      )}
      {model.water_table_pieces.some((piece) => !piece.in_soils) && (
        <span>
          <i className="dashed water-table" />
          Water table under the soils
        </span>
      )}
    </div>
  );
}
