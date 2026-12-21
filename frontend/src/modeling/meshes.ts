// A SPECFEM2D run's mesh as the sections draw it (the Drawing page's domain, the Meshes tab's
// plots), in m (x along the profile and depth): its edges as paths or joined end to end, its elements
// filled a path a colour, its outer edge, whether it reaches past the model's frame, and the
// element under a point.

import type { SchemaMeshLines as MeshLines } from "../schema";

// MeshLines' nodes are placed to the millimetre: one this near a frame's edge lies on it.
const NODE_PRECISION_M = 0.001;

/** `edges` (each two indices into `positionsM`: x and depth, m) as an SVG path's lines. */
export function edgesPath(positionsM: number[][], edges: number[][]): string {
  const parts: string[] = [];
  for (const [a, b] of edges) parts.push(`M${positionsM[a][0]} ${positionsM[a][1]}L${positionsM[b][0]} ${positionsM[b][1]}`);
  return parts.join("");
}

/** `lines`' edges as two paths: those only its C-PML's elements hold, and the others. */
export function linePaths(lines: MeshLines): { plain: string; absorbing: string } {
  return { plain: edgesPath(lines.positions_m, lines.plain_edges), absorbing: edgesPath(lines.positions_m, lines.absorbing_edges) };
}

/** `elements` (indices into `elementNodes`, four nodes each into `positionsM`) as one SVG path's
 * closed outlines. */
export function elementsPath(positionsM: number[][], elementNodes: number[][], elements: Iterable<number>): string {
  const parts: string[] = [];
  for (const element of elements) {
    const corners = elementNodes[element].map((node) => `${positionsM[node][0]} ${positionsM[node][1]}`);
    parts.push(`M${corners.join("L")}Z`);
  }
  return parts.join("");
}

/** Every element filled by its colour (`colorOf` its index; null: left unfilled): a path a colour,
 * in the order each colour first comes. */
export function filledPaths(
  positionsM: number[][],
  elementNodes: number[][],
  colorOf: (element: number) => string | null,
): { color: string; d: string }[] {
  const byColor = new Map<string, number[]>();
  elementNodes.forEach((_, element) => {
    const color = colorOf(element);
    if (color === null) return;
    const elements = byColor.get(color);
    if (elements) elements.push(element);
    else byColor.set(color, [element]);
  });
  return [...byColor].map(([color, elements]) => ({ color, d: elementsPath(positionsM, elementNodes, elements) }));
}

/** `edges` (each two node indices) joined end to end, each in one chain once: a chain its nodes in
 * order, from an end of a line they draw (a node one edge holds, or more than two), else round a
 * loop, closed where it began. A dashed line drawn along a chain keeps its dashes' rhythm. */
export function edgeChains(edges: number[][]): number[][] {
  const neighbours = new Map<number, { node: number; edge: number }[]>();
  edges.forEach(([a, b], edge) => {
    for (const [from, to] of [
      [a, b],
      [b, a],
    ]) {
      const held = neighbours.get(from);
      if (held) held.push({ node: to, edge });
      else neighbours.set(from, [{ node: to, edge }]);
    }
  });
  const used = new Set<number>();
  const unused = (node: number) => neighbours.get(node)?.find(({ edge }) => !used.has(edge));
  const chains: number[][] = [];
  const ends = [...neighbours].filter(([, held]) => held.length !== 2).map(([node]) => node);
  for (const start of [...ends, ...neighbours.keys()]) {
    for (let next = unused(start); next; next = unused(start)) {
      const chain = [start];
      for (let step: typeof next | undefined = next; step; step = unused(chain[chain.length - 1])) {
        used.add(step.edge);
        chain.push(step.node);
      }
      chains.push(chain);
    }
  }
  return chains;
}

/** A mesh's outer edge (x and depth, m): down from its surface's ends (`surfaceM`, x increasing)
 * to its bottom, `depthM` down, closed, as the Drawing page outlines a shot's domain. */
export function meshOutlineM(surfaceM: number[][], depthM: number): number[][] {
  const [leftM, rightM] = [surfaceM[0][0], surfaceM[surfaceM.length - 1][0]];
  return [[leftM, depthM], ...surfaceM, [rightM, depthM], [leftM, depthM]];
}

/** Whether the elements (four nodes each into `positionsM`: x and depth, m) but those `leftOut`
 * reach past the frame `spanM` along the profile and `depthM` down (m), beside it or under it. */
export function elementsPastFrame(
  positionsM: number[][],
  elementNodes: number[][],
  leftOut: ReadonlySet<number>,
  spanM: readonly [number, number],
  depthM: number,
): boolean {
  const [startM, endM] = spanM;
  return elementNodes.some(
    (nodes, element) =>
      !leftOut.has(element) &&
      nodes.some((node) => {
        const [xM, nodeDepthM] = positionsM[node];
        return xM < startM - NODE_PRECISION_M || xM > endM + NODE_PRECISION_M || nodeDepthM > depthM + NODE_PRECISION_M;
      }),
  );
}

/** A finder of the element holding a point (x, depth; m), its index, among `elementNodes` (four
 * nodes each into `positionsM`): null where none holds it. A point on an edge two elements share
 * is the first's. */
export function elementFinder(positionsM: number[][], elementNodes: number[][]): (pointM: readonly [number, number]) => number | null {
  // Each element's box (left, top, right, bottom), looked at before its outline.
  const boxes = elementNodes.map((nodes) => {
    const xs = nodes.map((node) => positionsM[node][0]);
    const zs = nodes.map((node) => positionsM[node][1]);
    return [Math.min(...xs), Math.min(...zs), Math.max(...xs), Math.max(...zs)];
  });
  return ([xM, zM]) => {
    for (let element = 0; element < elementNodes.length; element++) {
      const [left, top, right, bottom] = boxes[element];
      if (xM < left || xM > right || zM < top || zM > bottom) continue;
      if (holds(elementNodes[element].map((node) => positionsM[node]), xM, zM)) return element;
    }
    return null;
  };
}

/** Whether the convex polygon `corners` holds (x, z), on its outline too: the point lies on the
 * same side of every edge it is not on, the corners turning either way. */
function holds(corners: number[][], xM: number, zM: number): boolean {
  let side = 0;
  for (let i = 0; i < corners.length; i++) {
    const [ax, az] = corners[i];
    const [bx, bz] = corners[(i + 1) % corners.length];
    const turn = Math.sign((bx - ax) * (zM - az) - (bz - az) * (xM - ax));
    if (turn === 0) continue;
    if (side === 0) side = turn;
    else if (turn !== side) return false;
  }
  return true;
}

/** A run's name (sigpipe's run_name) said: the shot it models, every shot, the shots at one depth,
 * or some of them (`shots1_4`). */
export function runTitle(name: string): string {
  const shot = /^shot(\d+)$/.exec(name);
  if (shot) return `Shot ${Number(shot[1])}`;
  if (name === "all_shots") return "Every shot";
  const down = /^shots_(.+)_m_down$/.exec(name);
  if (down) return `The shots ${down[1]} m down`;
  const some = /^shots(\d+(?:_\d+)+)$/.exec(name);
  if (!some) return name;
  const numbers = some[1].split("_").map(Number);
  return `Shots ${numbers.slice(0, -1).join(", ")} and ${numbers[numbers.length - 1]}`;
}
