// Visualization's model: the made line's ground as its records were made over it, from the line's
// own files: the property picked (Vs, Vp, or its densities where known) painted over the section
// in cividis, or a soil drawing's soils, each soil region its soil's colour, the others and the
// background the ground's Vs in greys (the first region on top, as the grid is painted). Over
// either, the regions'
// curves, the surface and the water table, the receivers ▽ and the shots ★ where they stand, as
// the Draw page draws them; a drag pans, the wheel zooms.

import { useEffect, useState } from "react";
import { StrataIcon } from "../../components/icons";
import { Card, Segmented } from "../../components/kit";
import { ErrorBox, Skeleton } from "../../components/viz/ui";
import { useJson } from "../../components/viz/useJson";
import { lineUrls } from "../api";
import { colored } from "../colors";
import { type LineModel, offered, pictured, type Shown, soilKey, soilLabel, soilsOf } from "../madeLine";
import { curveFromM, described, type Point, standingDepthM, surfaceDepthM } from "../model";
import { SectionPlot } from "../SectionPlot";
import { holds, placeText, plotted, type SectionView, usePanned, useSectionView } from "../sectionView";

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
  if (model.error) return <ErrorBox message={model.error} />;
  if (!model.data) return <Skeleton height={560} />;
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

/** `png` (a picture of grey levels; null: none) in cividis, as the Draw page paints its grid: the
 * last one painted while the next is. */
function useColored(png: string | null): string | null {
  const [painted, setPainted] = useState<string | null>(null);
  useEffect(() => {
    if (png === null) return;
    let current = true;
    void colored(png).then((href) => current && setPainted(href));
    return () => {
      current = false;
    };
  }, [png]);
  return painted;
}

function ModelSection({ model, shown }: { model: LineModel; shown: Shown }) {
  const { shapes } = model;
  const plot = useSectionView(shapes.span_m, shapes.depth_m);
  const { handlers, cursorM, cursor } = usePanned(plot);
  const { sx, sz, view } = plot;
  const property = pictured(model, shown);
  const painted = useColored(property ? property.picture.png : null);
  // Under the soils, the ground's Vs in greys: the regions of no soil, and the background.
  const picture = property?.picture ?? model.shear_velocity_picture;
  const href = property ? painted : picture.png;
  const surfaceM = model.surface_curve_m;
  // The region under the pointer, under the surface: the first that holds it, as it is painted.
  const pointed =
    cursorM && cursorM[1] >= surfaceDepthM(surfaceM, cursorM[0])
      ? shapes.regions.find((region, i) => holds(region.kind === "layer", model.curves_m[i], cursorM))
      : undefined;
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
                className={property ? "picture" : "picture greys"}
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
                  {pointed.name}, {described(pointed.material)}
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

/** Each region under the surface as the grid is painted, the last first (the first on top): a soil
 * region its soil's colour, another the ground's Vs in greys, as they are under them (a layer from
 * the section's top down to its base, flat past its points; a body its outline). */
function SoilFills({ model, plot }: { model: LineModel; plot: SectionView }) {
  const colors = soilsOf(model);
  const { shapes, shear_velocity_picture: picture } = model;
  const { sx, sz, view } = plot;
  const [startM, endM] = shapes.span_m;
  const surfaceM: Point[] = curveFromM(model.surface_curve_m, startM, endM);
  const ground = plotted([...surfaceM, [endM, shapes.depth_m], [startM, shapes.depth_m]], view);
  const [width, height] = [(picture.end_m - picture.start_m) * view.xPxPerM, picture.depth_m * view.zPxPerM];
  return (
    <g className="soils">
      <defs>
        <clipPath id="modeling-under-surface">
          <polygon points={ground} />
        </clipPath>
        <pattern id="modeling-greys" patternUnits="userSpaceOnUse" x={sx(picture.start_m)} y={sz(0)} width={width} height={height}>
          <image href={picture.png} width={width} height={height} preserveAspectRatio="none" className="picture greys" />
        </pattern>
      </defs>
      <g clipPath="url(#modeling-under-surface)">
        {shapes.regions
          .map((region, i) => {
            const curveM = model.curves_m[i];
            const areaM: Point[] =
              region.kind === "layer" ? [[startM, 0], [endM, 0], ...curveFromM(curveM, endM, startM)] : curveM;
            const { material } = region;
            return (
              <polygon
                key={i}
                points={plotted(areaM, view)}
                fill={material.kind === "soil" ? colors.get(soilKey(material.soil)) : "url(#modeling-greys)"}
                className={material.kind === "soil" ? "soil" : "no-soil"}
              />
            );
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
      {[...soilsOf(model)].map(([soil, color]) => (
        <span key={soil}>
          <i className="area" style={{ background: color }} />
          {soilLabel(soil)}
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
