// Visualization's meshes: the modeled profile's SPECFEM2D runs' meshes, one at a time: the run modeling
// the shot picked on the profile from above (the page's, every shot the run models selected there),
// named for its shots, stepped from run to run (the arrows, ← and →). Each drawn from the run's own
// mesh as the profile's modeling kept it (sigpipe's MeshedRun), along the profile, over the whole domain
// the run computes, as the Drawing page draws a shot's domain: your model's frame solid, its
// elements in it filled by their Vs in the ground's colours (as the Model tab paints Vs), those
// past it faded, its C-PML's elements hatched or, under Stacey's condition, the edges it absorbs on
// marked, its outer edge dashed, each named in the legend (DomainLegend); its elements' edges, its
// top, the shots it models ★ (its source ringed) and the profile's receivers ▽; why the mesh goes
// past your model said in an info box under it. A run of a ground the same all along models several shots
// at one depth from one side of its source (every one, or under free edges a shot and its mirror):
// laid at the first shot, every shot it models on it, said so. The box's tools pan and zoom as the
// Model tab's; the pointer reads the place and the element's Vs. A profile modeled before PAC kept its
// runs' meshes says so: modeled again, it holds them. The run's files (its mesh, a picture, Gmsh's)
// lie in the profile's folder.

import { useMemo } from "react";
import { MeshIcon } from "../../kit/icons";
import { Callout, Card, Empty, Failed, Loading, PlotBox, PlotHead, UnitHead, UnitSteps } from "../../kit/kit";
import { num } from "../../kit/numbers";
import { reading } from "../../kit/tips";
import { useJson, useShownUnit } from "../../kit/useJson";
import { COLOR_MAPS } from "../../plots/colormaps";
import { profileUrls } from "../api";
import { shearVelocityColor } from "../colors";
import { DomainLegend } from "../DomainLegend";
import { edgeChains, elementFinder, elementsPastFrame, elementsPath, filledPaths, linePaths, meshOutlineM, runTitle } from "../meshes";
import { SectionPlot } from "../SectionPlot";
import { paddedFrameM, placeReadout, plotted, useLooked, useSectionView } from "../sectionView";
import type { SchemaRunMesh as RunMesh } from "../../schema";
import { AXES } from "../../plots/plotDraw";

/** Which frame is your model, why the mesh goes past it and what its edges do; for a run of a
 * ground the same all along that models several shots (folded), that it is drawn at the first. */
function meshNote(mesh: RunMesh): string {
  const edges = {
    "c-pml": "C-PML layers absorb waves",
    stacey: "Stacey edges absorb waves",
    none: "free edges reflect waves back",
  }[mesh.absorbing_boundary];
  const shots = mesh.shot_positions_m.length;
  const shared =
    mesh.folded && shots > 1
      ? ` Your model is the same all along the profile, so one run models these ${shots} shots. The mesh is drawn at the first shot (ringed).`
      : "";
  return `The solid frame is your model. The mesh goes past it so the longest waves fit, and ${edges}.${shared}`;
}

export function MeshesPanel({
  profile,
  shots,
  shot,
  shotRuns,
  error,
  onShot,
}: {
  profile: string;
  /** The profile's shots, by their records' file names, in their order. */
  shots: string[];
  /** The shot picked, one of them: its run's mesh is shown. */
  shot: string;
  /** Each shot's run, by its record (GET …/meshes): null while they are listed. */
  shotRuns: Record<string, string> | null;
  /** Why they could not be listed. */
  error: string | null;
  onShot: (shot: string) => void;
}) {
  if (error) return <Failed title="The profile's meshes could not be listed">{error}</Failed>;
  if (!shotRuns) return <Loading what="Listing the profile's meshes…" height={360} />;
  // Each run once, by its first shot, in the shots' order: the arrows step from run to run.
  const firsts = shots.filter(
    (one, index) => one in shotRuns && shots.findIndex((other) => shotRuns[other] === shotRuns[one]) === index,
  );
  if (firsts.length === 0) return <Empty title="The profile has no meshes." />;
  const run = shotRuns[shot] as string | undefined;
  const first = firsts.find((one) => shotRuns[one] === run) ?? shot;
  return (
    <Card className="modeled-profile-card">
      <UnitHead
        icon={<MeshIcon size={17} />}
        title={run === undefined ? shot : runTitle(run)}
        arrows={<UnitSteps keys={firsts} shown={first} onSelect={onShot} named={(one) => runTitle(shotRuns[one])} />}
      />
      {run === undefined ? <Empty title={NO_MESH(shot)} /> : <RunMeshPlot profile={profile} run={run} />}
    </Card>
  );
}

// The shot picked whose run's mesh the profile does not hold (another's file put in its place).
const NO_MESH = (shot: string) => `The profile has no mesh for ${shot}.`;

function RunMeshPlot({ profile, run }: { profile: string; run: string }) {
  const mesh = useJson<RunMesh>(profileUrls.meshDrawn(profile, run));
  // While the next run's mesh loads, the last one's, faded: its plot keyed by its run (its own
  // zoom).
  const drawnRun = useShownUnit(run, mesh.loading);
  if (mesh.missing) return <Empty title="Its mesh was not kept">{mesh.error}</Empty>;
  if (mesh.error) return <Failed title="The run's mesh could not be read">{mesh.error}</Failed>;
  if (!mesh.shown) return <Loading what="Reading the run's mesh…" height={480} />;
  return (
    <PlotBox>
      <div className={mesh.loading ? "stale" : undefined}>
        <PlotHead title={`${runTitle(drawnRun)} · its mesh`} />
        <MeshSection key={drawnRun} mesh={mesh.shown} label={`${runTitle(drawnRun)}: its run's mesh`} />
        <Callout>{meshNote(mesh.shown)}</Callout>
      </div>
    </PlotBox>
  );
}

/** The least and the greatest of `values`. */
function range(values: number[]): [number, number] {
  let [least, greatest] = [Infinity, -Infinity];
  for (const value of values) [least, greatest] = [Math.min(least, value), Math.max(greatest, value)];
  return [least, greatest];
}

function MeshSection({ mesh, label }: { mesh: RunMesh; label: string }) {
  // The whole mesh, its outer edge clear of the box's, as the Drawing page's widest view.
  const shownM = paddedFrameM(mesh.span_m, mesh.depth_m);
  const plot = useSectionView(shownM.spanM, shownM.depthM);
  const { handlers, cursorM, cursor, zoomBox } = useLooked(plot);
  const { sx, sz, view } = plot;
  const positionsM = mesh.lines.positions_m;
  const velocitiesMPerS = mesh.shear_velocities_m_per_s;
  // Its elements filled by their Vs, from the least to the most of the run's, but its C-PML's
  // (grey, as the Drawing page's C-PML layers); its edges; its outer edge and those Stacey's
  // condition absorbs on (each joined end to end, its dashes in one rhythm); whether it computes
  // ground past your model's frame: kept in metres while the mesh stays, the view moving them.
  const drawn = useMemo(() => {
    const inLayers = new Set(mesh.absorbing_elements);
    const [lowMPerS, highMPerS] = range(velocitiesMPerS);
    return {
      lowMPerS,
      highMPerS,
      fills: filledPaths(positionsM, mesh.element_nodes, (element) =>
        inLayers.has(element) ? null : shearVelocityColor(velocitiesMPerS[element], lowMPerS, highMPerS),
      ),
      band: elementsPath(positionsM, mesh.element_nodes, mesh.absorbing_elements),
      lines: linePaths(mesh.lines),
      outlineM: meshOutlineM(mesh.surface_m, mesh.depth_m),
      absorbingM: edgeChains(mesh.absorbing_boundary_edges).map((chain) => chain.map((node) => positionsM[node])),
      past: elementsPastFrame(positionsM, mesh.element_nodes, inLayers, mesh.ground_span_m, mesh.ground_depth_m),
      inLayers,
      find: elementFinder(positionsM, mesh.element_nodes),
    };
  }, [mesh, positionsM, velocitiesMPerS]);
  const element = cursorM ? drawn.find(cursorM) : null;
  const inMetres = `matrix(${view.xPxPerM} 0 0 ${view.zPxPerM} ${sx(0)} ${sz(0)})`;
  const outline = plotted(drawn.outlineM, view);
  // Painted twice: in your model's frame, and past it faded (the section clips the first to it).
  const fills = (
    <g className="mesh-elements" transform={inMetres} shapeRendering="crispEdges">
      {drawn.fills.map(({ color, d }) => (
        <path key={color} d={d} fill={color} />
      ))}
    </g>
  );
  return (
    <div className="modeled-profile-plot">
      <SectionPlot
        plot={plot}
        spanM={mesh.ground_span_m}
        depthM={mesh.ground_depth_m}
        label={label}
        cursor={cursor}
        zoomBox={zoomBox}
        past={drawn.past && <g className="past-model">{fills}</g>}
        under={fills}
        beneath={
          <>
            <g className="domain">
              {drawn.band && <path d={drawn.band} transform={inMetres} className="band" />}
              <polyline points={outline} className="outline halo" />
              <polyline points={outline} className="outline" />
              {drawn.absorbingM.map((pointsM, i) => (
                <polyline key={i} points={plotted(pointsM, view)} className="absorbing-edges" />
              ))}
            </g>
            <g className="mesh-lines" transform={inMetres}>
              <path d={drawn.lines.absorbing} className="absorbing" />
              <path d={drawn.lines.plain} className="plain" />
            </g>
          </>
        }
        legend={<DomainLegend outline band={drawn.band !== ""} absorbingEdges={drawn.absorbingM.length > 0} pastModel={drawn.past} />}
        pieces={[]}
        surfaceM={mesh.surface_m}
        waterTable={null}
        receivers={mesh.receiver_positions_m.map(([xM, depthM]) => ({ xM, depthM }))}
        shots={mesh.shot_positions_m.map(([xM, depthM], i) => ({ xM, depthM, chosen: i === 0 }))}
        bar={{ low: drawn.lowMPerS, high: drawn.highMPerS, label: AXES.shearVelocity, color: COLOR_MAPS.shear_velocity }}
        readout={
          cursorM && [
            ...placeReadout(cursorM),
            ...(element === null
              ? []
              : [reading(AXES.shearVelocity, num(velocitiesMPerS[element], 4)), ...(drawn.inLayers.has(element) ? ["In the C-PML"] : [])]),
          ]
        }
        handlers={handlers}
      />
    </div>
  );
}
