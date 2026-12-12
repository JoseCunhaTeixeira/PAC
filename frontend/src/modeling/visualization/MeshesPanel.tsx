// Visualization's meshes: the made line's SPECFEM2D runs' meshes, one at a time, each named for
// the shots its run makes, chosen or stepped to (the arrows, ← and →) as the Shots tab steps its
// shots. Each drawn from the run's own mesh as the line's making kept it (sigpipe's MeshedRun), along
// the line: its elements filled by their Vs in the ground's colours (as the Model tab paints Vs),
// their edges, its C-PML's elements veiled or, under Stacey's condition, the edges it absorbs on
// marked, its top, the shots it makes ★ (its source ringed) and the line's receivers ▽, over the
// whole domain the run computes (past the line and down to its absorbing layers), your model's
// frame dashed on it and why the domain goes deeper said in an info box under it. A run of a ground the same all
// along makes every shot at one depth from one side of its source: laid at the first shot, every
// shot it makes on it, said so. The box's tools pan and zoom as the Model tab's; the pointer reads
// the place and the element's Vs. A line made before PAC kept its runs' meshes says so: made again,
// it holds them. The run's files (its mesh, a picture, Gmsh's) lie in the line's folder.

import { useMemo } from "react";
import { MeshIcon } from "../../kit/icons";
import { Callout, Card, Empty, Failed, Loading, PlotBox, PlotHead, SelectField, Stat, type Step, StepArrows } from "../../kit/kit";
import { num } from "../../kit/numbers";
import { useArrowKeys } from "../../kit/useArrowKeys";
import { useJson, useShownUnit } from "../../kit/useJson";
import { COLOR_MAPS } from "../../plots/colormaps";
import { lineUrls } from "../api";
import { shearVelocityColor } from "../colors";
import { elementFinder, elementsPath, filledPaths, linePaths } from "../meshes";
import { SectionPlot } from "../SectionPlot";
import { placeText, useLooked, useSectionView } from "../sectionView";
import type { SchemaRunMesh as RunMesh } from "../../schema";

/** A run's name (write_line's) said: the shot it makes, every shot (a ground the same all along),
 * or the shots at one depth. */
function runTitle(name: string): string {
  const shot = /^shot(\d+)$/.exec(name);
  if (shot) return `Shot ${Number(shot[1])}`;
  if (name === "all_shots") return "Every shot";
  const down = /^shots_(.+)_m_down$/.exec(name);
  return down ? `The shots ${down[1]} m down` : name;
}

/** Why the mesh goes deeper than the model and what its edges do; for a run of a ground the same
 * all along that makes several shots (folded), that it is drawn at the first. */
function meshNote(mesh: RunMesh): string {
  const edges = {
    "c-pml": "and adds absorbing layers (shaded)",
    stacey: "and its marked edges absorb them",
    none: "and its edges are free: waves reflect",
  }[mesh.absorbing_boundary];
  const shots = mesh.shot_positions_m.length;
  const shared = mesh.folded && shots > 1 ? ` The ground is the same all along: one run makes these ${shots} shots, drawn at the first (ringed).` : "";
  return `The dashed frame is your model. SPECFEM2D computes deeper, so the longest waves fit, ${edges}.${shared}`;
}

export function MeshesPanel({
  line,
  run,
  onRun,
}: {
  line: string;
  /** The run whose mesh is shown, by its files' name: the address's (null, or one not the line's:
   * its first). */
  run: string | null;
  onRun: (run: string) => void;
}) {
  const meshes = useJson<string[]>(lineUrls.meshes(line));
  const runs = meshes.data ?? [];
  const index = run ? Math.max(0, runs.indexOf(run)) : 0;
  const step = (offset: number): Step | null => {
    const next = runs[index + offset];
    return next ? { key: next, name: runTitle(next) } : null;
  };
  useArrowKeys((direction) => {
    const next = step(direction);
    if (next) onRun(next.key);
  });
  if (meshes.error) return <Failed title="The line's meshes could not be listed">{meshes.error}</Failed>;
  if (!meshes.data) return <Loading what="Listing the line's meshes…" height={360} />;
  if (runs.length === 0) return <Empty title="The line holds no mesh." />;
  const shown = runs[index];
  return (
    <Card className="made-line-card">
      {/* As the Shots tab counts its shots, the mesh shown chosen beside, or stepped to. */}
      <div className="records-head">
        <Stat label="Meshes" value={runs.length} />
        <SelectField
          label="Mesh"
          title="The SPECFEM2D run whose mesh is shown"
          value={shown}
          onChange={onRun}
          icon={<MeshIcon size={15} />}
        >
          {runs.map((one) => (
            <option key={one} value={one}>
              {runTitle(one)}
            </option>
          ))}
        </SelectField>
        <StepArrows before={step(-1)} after={step(1)} onSelect={onRun} />
      </div>
      <RunMeshPlot line={line} run={shown} />
    </Card>
  );
}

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
  const { handlers, cursorM, cursor, zoomBox, hint } = useLooked(plot);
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
  // The edges Stacey's condition absorbs on, marked as the Computing page marks a domain's.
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
        waterTableM={null}
        receivers={mesh.receiver_positions_m.map(([xM, depthM]) => ({ xM, depthM }))}
        shots={mesh.shot_positions_m.map(([xM, depthM], i) => ({ xM, depthM, chosen: i === 0 }))}
        bar={{ low: drawn.lowMPerS, high: drawn.highMPerS, label: "Vs (m/s)", color: COLOR_MAPS.shear_velocity }}
        readout={
          cursorM ? (
            <>
              <span>{placeText(cursorM)}</span>
              {element !== null && (
                <span>
                  Vs {num(velocitiesMPerS[element], 4)} m/s{drawn.inLayers.has(element) ? ", in the C-PML" : ""}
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
