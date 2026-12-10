// Visualization's model: the made line's ground as its records were made over it, from the line's
// own files: the property picked (Vs, Vp, or its densities where known) painted over the section
// in cividis, or a soil drawing's soils, each region filled to its own curve as the grid is
// painted (the first on top): a soil region its soil's colour, another its Vs in soft greys, the
// grid's soft greys under all. Over either, the regions' curves, the surface and the water table,
// the receivers ▽ and the shots ★ where they stand, as the Computing page draws them; a drag pans,
// the wheel zooms. The soils' names and colours are sigpipe's, as the line's model gives them.

import { useEffect, useState } from "react";
import { softGreys } from "../../components/colormaps";
import { StrataIcon } from "../../components/icons";
import { Card, Failed, Loading, Segmented } from "../../components/kit";
import { useJson } from "../../components/viz/useJson";
import { lineUrls } from "../api";
import { colored, pictureLevel } from "../colors";
import { offered, pictured, type Shown } from "../madeLine";
import { curveFromM, described, type Point, standingDepthM, surfaceDepthM } from "../model";
import { SectionPlot } from "../SectionPlot";
import { holds, placeText, plotted, type SectionView, usePanned, useSectionView } from "../sectionView";
import type { LineModel } from "../../arrays";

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
      hint="The ground its records were made over, read from the line's own files"
      aside={<Segmented label="Shown" value={picked} options={choices} onChange={onShown} />}
      className="made-line-card"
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
  const { shapes } = model;
  const plot = useSectionView(shapes.span_m, shapes.depth_m);
  const { handlers, cursorM, cursor } = usePanned(plot);
  const { sx, sz, view } = plot;
  const property = pictured(model, shown);
  // The property in its colour map; under the soils, the ground's Vs in soft greys.
  const picture = property?.picture ?? model.shear_velocity_picture;
  const href = useColored(picture.png, property?.color ?? softGreys);
  const surfaceM = model.surface_curve_m;
  // The region under the pointer, under the surface: the first that holds it, as it is painted.
  const pointedIndex =
    cursorM && cursorM[1] >= surfaceDepthM(surfaceM, cursorM[0])
      ? shapes.regions.findIndex((region, i) => holds(region.kind === "layer", model.curves_m[i], cursorM))
      : -1;
  const pointed = shapes.regions[pointedIndex];
  return (
    <div className="made-line-plot">
      <SectionPlot
        plot={plot}
        spanM={shapes.span_m}
        depthM={shapes.depth_m}
        label="The made line's model"
        cursor={cursor}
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
            {!property && <SoilFills model={model} plot={plot} />}
          </>
        }
        regions={model.curves_m.map((curveM, i) => ({ curveM, closed: shapes.regions[i].kind !== "layer" }))}
        surfaceM={surfaceM}
        waterTableM={model.water_table_curve_m}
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
                  {pointed.name}, {described(pointed.material, model.soil_names[pointedIndex] ?? null)}
                </span>
              )}
            </>
          ) : (
            <span>Drag to pan, scroll to zoom.</span>
          )
        }
        handlers={handlers}
      />
    </div>
  );
}

/** Each region under the surface filled to its own curve as the grid is painted, the last first
 * (the first on top): a soil region its soil's colour (sigpipe's legend), another (elastic, of one
 * Vs) its Vs in the grid's soft greys, as its cells are (a layer from the section's top down to
 * its base, flat past its points; a body its outline). */
function SoilFills({ model, plot }: { model: LineModel; plot: SectionView }) {
  const { shapes, shear_velocity_picture: picture } = model;
  const { view } = plot;
  const [startM, endM] = shapes.span_m;
  const surfaceM: Point[] = curveFromM(model.surface_curve_m, startM, endM);
  const ground = plotted([...surfaceM, [endM, shapes.depth_m], [startM, shapes.depth_m]], view);
  return (
    <g className="soils">
      <defs>
        <clipPath id="modeling-under-surface">
          <polygon points={ground} />
        </clipPath>
      </defs>
      <g clipPath="url(#modeling-under-surface)">
        {shapes.regions
          .map((region, i) => {
            const curveM = model.curves_m[i];
            const areaM: Point[] =
              region.kind === "layer" ? [[startM, 0], [endM, 0], ...curveFromM(curveM, endM, startM)] : curveM;
            const soil = model.soil_names[i];
            const { material } = region;
            const fill =
              soil !== null
                ? model.soil_colors[soil]
                : material.kind === "elastic"
                  ? `rgb(${softGreys(pictureLevel(material.shear_velocity_m_per_s, picture.min_shear_velocity_m_per_s, picture.max_shear_velocity_m_per_s)).join(" ")})`
                  : undefined;
            return <polygon key={i} points={plotted(areaM, view)} fill={fill} />;
          })
          .reverse()}
      </g>
    </g>
  );
}

/** The soils as their regions are filled, and the water table's line. */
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
          <i className="dashed water-table" />
          Water table
        </span>
      )}
    </div>
  );
}
