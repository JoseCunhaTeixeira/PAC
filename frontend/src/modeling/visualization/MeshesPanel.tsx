// Visualization's meshes: the made line's SPECFEM2D runs' meshes, one at a time: the run making
// the shot picked on the line from above (the page's, every shot the run makes selected there),
// named for its shots, stepped from run to run (the arrows, ← and →). Each drawn from the run's own mesh as the line's making kept it (sigpipe's MeshedRun), along
// the line: its elements filled by their Vs in the ground's colours (as the Model tab paints Vs),
// their edges, its C-PML's elements veiled or, under Stacey's condition, the edges it absorbs on
// marked, its top, the shots it makes ★ (its source ringed) and the line's receivers ▽, over the
// whole domain the run computes (past the line and down to its absorbing layers), your model's
// frame dashed on it and why the domain goes deeper said in an info box under it. A run of a
// ground the same all along makes several shots at one depth from one side of its source (every
// one, or under free edges a shot and its mirror): laid at the first shot, every shot it makes on
// it, said so. The box's tools pan and zoom as the Model tab's; the pointer reads
// the place and the element's Vs. A line made before PAC kept its runs' meshes says so: made again,
// it holds them. The run's files (its mesh, a picture, Gmsh's) lie in the line's folder.

import { useMemo } from "react";
import { MeshIcon } from "../../kit/icons";
import { Callout, Card, Empty, Failed, Loading, PlotBox, PlotHead, UnitHead, UnitSteps } from "../../kit/kit";
import { num } from "../../kit/numbers";
import { reading } from "../../kit/tips";
import { useJson, useShownUnit } from "../../kit/useJson";
import { COLOR_MAPS } from "../../plots/colormaps";
import { lineUrls } from "../api";
import { shearVelocityColor } from "../colors";
import { elementFinder, elementsPath, filledPaths, linePaths, runTitle } from "../meshes";
import { SectionPlot } from "../SectionPlot";
import { placeReadout, useLooked, useSectionView } from "../sectionView";
import type { SchemaRunMesh as RunMesh } from "../../schema";
import { AXES } from "../../plots/plotDraw";

/** Why the mesh goes deeper than the model and what its edges do; for a run of a ground the same
 * all along that makes several shots (folded), that it is drawn at the first. */
function meshNote(mesh: RunMesh): string {
  const edges = {
    "c-pml": "with absorbing layers around it (shaded)",
    stacey: "with marked edges that absorb waves",
    none: "with free edges that reflect waves",
  }[mesh.absorbing_boundary];
  const shots = mesh.shot_positions_m.length;
  const shared = mesh.folded && shots > 1 ? ` The ground is the same all along, so one run makes these ${shots} shots. It is drawn at the first (ringed).` : "";
  return `The dashed frame is your model. The domain goes deeper so the longest waves fit, ${edges}.${shared}`;
}

export function MeshesPanel({
  line,
  shots,
  shot,
  shotRuns,
  error,
  onShot,
}: {
  line: string;
  /** The line's shots, by their records' file names, in their order. */
  shots: string[];
  /** The shot picked, one of them: its run's mesh is shown. */
  shot: string;
  /** Each shot's run, by its record (GET …/meshes): null while they are listed. */
  shotRuns: Record<string, string> | null;
  /** Why they could not be listed. */
  error: string | null;
  onShot: (shot: string) => void;
}) {
  if (error) return <Failed title="The line's meshes could not be listed">{error}</Failed>;
  if (!shotRuns) return <Loading what="Listing the line's meshes…" height={360} />;
  // Each run once, by its first shot, in the shots' order: the arrows step from run to run.
  const firsts = shots.filter(
    (one, index) => one in shotRuns && shots.findIndex((other) => shotRuns[other] === shotRuns[one]) === index,
  );
  if (firsts.length === 0) return <Empty title="The line has no meshes." />;
  const run = shotRuns[shot] as string | undefined;
  const first = firsts.find((one) => shotRuns[one] === run) ?? shot;
  return (
    <Card className="made-line-card">
      <UnitHead
        icon={<MeshIcon size={17} />}
        title={run === undefined ? shot : runTitle(run)}
        arrows={<UnitSteps keys={firsts} shown={first} onSelect={onShot} named={(one) => runTitle(shotRuns[one])} />}
      />
      {run === undefined ? <Empty title={NO_MESH(shot)} /> : <RunMeshPlot line={line} run={run} />}
    </Card>
  );
}

// The shot picked whose run's mesh the line does not hold (another's file put in its place).
const NO_MESH = (shot: string) => `The line has no mesh for ${shot}.`;

function RunMeshPlot({ line, run }: { line: string; run: string }) {
  const mesh = useJson<RunMesh>(lineUrls.meshDrawn(line, run));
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
  const plot = useSectionView(mesh.span_m, mesh.depth_m);
  const { handlers, cursorM, cursor, zoomBox } = useLooked(plot);
  const { sx, sz, view } = plot;
  const positionsM = mesh.lines.positions_m;
  const velocitiesMPerS = mesh.shear_velocities_m_per_s;
  // The elements filled by their Vs, from the least to the most of the run's; its C-PML's veiled;
  // its edges: kept in metres while the mesh stays, the view moving them whole.
  const drawn = useMemo(() => {
    const [lowMPerS, highMPerS] = range(velocitiesMPerS);
    return {
      lowMPerS,
      highMPerS,
      fills: filledPaths(positionsM, mesh.element_nodes, (element) =>
        shearVelocityColor(velocitiesMPerS[element], lowMPerS, highMPerS),
      ),
      veil: elementsPath(positionsM, mesh.element_nodes, mesh.absorbing_elements),
      lines: linePaths(mesh.lines),
      inLayers: new Set(mesh.absorbing_elements),
      find: elementFinder(positionsM, mesh.element_nodes),
    };
  }, [mesh, positionsM, velocitiesMPerS]);
  // The edges Stacey's condition absorbs on, marked as the Drawing page marks a domain's.
  const absorbingEdges = mesh.absorbing_boundary_edges
    .map(([a, b]) => `M${sx(positionsM[a][0])} ${sz(positionsM[a][1])}L${sx(positionsM[b][0])} ${sz(positionsM[b][1])}`)
    .join("");
  const element = cursorM ? drawn.find(cursorM) : null;
  const inMetres = `matrix(${view.xPxPerM} 0 0 ${view.zPxPerM} ${sx(0)} ${sz(0)})`;
  const [groundStartM, groundEndM] = mesh.ground_span_m;
  const groundFrame = {
    x: sx(groundStartM),
    y: sz(0),
    width: (groundEndM - groundStartM) * view.xPxPerM,
    height: mesh.ground_depth_m * view.zPxPerM,
  };
  return (
    <div className="made-line-plot">
      <SectionPlot
        plot={plot}
        spanM={mesh.span_m}
        depthM={mesh.depth_m}
        label={label}
        cursor={cursor}
        zoomBox={zoomBox}
        under={
          <g className="run-mesh" transform={inMetres}>
            <g className="mesh-elements" shapeRendering="crispEdges">
              {drawn.fills.map(({ color, d }) => (
                <path key={color} d={d} fill={color} />
              ))}
            </g>
            {drawn.veil && <path d={drawn.veil} className="veil" />}
          </g>
        }
        beneath={
          <>
            <g className="mesh-lines" transform={inMetres}>
              <path d={drawn.lines.absorbing} className="absorbing" />
              <path d={drawn.lines.plain} className="plain" />
            </g>
            {absorbingEdges && <path d={absorbingEdges} className="absorbing-boundary" />}
            {/* Your model's frame, as the Model tab draws the line's ground. */}
            <g className="ground-frame">
              <rect {...groundFrame} className="halo" />
              <rect {...groundFrame} />
            </g>
          </>
        }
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
