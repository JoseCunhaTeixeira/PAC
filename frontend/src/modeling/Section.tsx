// The section: the painted grid in the model's frame (nothing painted outside it), the interfaces
// and the shapes in the pieces one sees of them (sigpipe's), the surface and the water table, the
// selected curve's or shape's handles, the receivers and shots where they stand (on the surface or
// under it), and the chosen shot's domain (its outline, its C-PML's inner edge) and mesh as lines;
// zoomed with the wheel or a box, panned with the hand or a drag on the ground, drawn on with the
// tools.

import { type PointerEvent as ReactPointerEvent, type ReactNode, useEffect, useMemo, useState } from "react";
import { COLOR_MAPS } from "../plots/colormaps";
import {
  addCurvePoint,
  addInterface,
  addOutlinePoint,
  addReceiver,
  addShape,
  addShot,
  draggedDepthM,
  moveCurveBy,
  moveCurvePoint,
  moveOutlinePoint,
  moveReceiver,
  moveShapeBy,
  moveShot,
  newCurve,
  newShape,
  removeCurvePoint,
  removeOutlinePoint,
  removeReceiver,
  removeShot,
  reshape,
  setCurve,
  snapped,
} from "./edit";
import {
  type CurveAt,
  type CurveName,
  described,
  drawnCurve,
  drawnDomain,
  layerAt,
  type Point,
  receiverDepthsM,
  receiverPositionsM,
  shapeAt,
  type ShapeKind,
  shotDepthsM,
  soilName,
  standingDepthM,
} from "./model";
import { SectionPlot } from "./SectionPlot";
import {
  MARGIN_BOTTOM_PX,
  MARGIN_LEFT_PX,
  MARGIN_RIGHT_PX,
  MARGIN_TOP_PX,
  placeText,
  plotted,
  RECEIVER_ROW_PX,
  takenSpanM,
  useSectionView,
  type View,
} from "./sectionView";
import type {
  SchemaAnyShape as Shape,
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaMeshLines as MeshLines,
  SchemaPreview as Preview,
  SchemaShotDomain as ShotDomain,
  SchemaSoilChoice as SoilChoice,
} from "../schema";
import { samePosition } from "../kit/numbers";

export type Tool = "pan" | "zoom" | "select" | "point" | "interface" | ShapeKind | CurveName | "receivers" | "shots";

export type Selection =
  | { kind: "layer"; index: number }
  | { kind: "interface"; index: number; point?: number }
  | { kind: "shape"; index: number; point?: number }
  | { kind: "surface"; point?: number }
  | { kind: "water_table"; point?: number }
  | { kind: "receiver"; index: number }
  | { kind: "shot"; index: number }
  | null;

interface Props {
  drawing: DrawingAndLine;
  /** The soil types, by sigpipe's names (null: not answered yet). */
  soils: readonly SoilChoice[] | null;
  preview: Preview | null;
  picture: string | null;
  /** The chosen shot's domain (null: none known). */
  domain: ShotDomain | null;
  /** The chosen shot's mesh, where shown and answered. */
  mesh: MeshLines | null;
  /** Over the section, at its top: how its mesh is coming (being made, refused and why). */
  meshStatus?: ReactNode;
  tool: Tool;
  snap: boolean;
  smooth: boolean;
  selection: Selection;
  fitted: number;
  onSelect(selection: Selection): void;
  onEdit(next: DrawingAndLine, step: "new" | "same"): void;
  onTool(tool: Tool): void;
}

// How near a handle, a marker or a curve is to be picked: a receiver's ▽ above its tip (the
// plot's RECEIVER_ROW_PX), a shot's ★ about its middle, where each stands.
const NEAR_PX = 8;
// A drag begins past this.
const DRAG_PX = 3;
// The tools that draw by clicking points, ended with Enter (a double click too).
const BY_POINTS: Tool[] = ["interface", "outline", "surface", "water_table"];

type Drag =
  | { kind: "pan"; fromPx: Point; view: View }
  | { kind: "box"; fromPx: Point; toPx: Point }
  | { kind: "curvePoint"; at: CurveAt; point: number; fromM: Point; moved: boolean }
  | { kind: "curve"; at: CurveAt; fromM: Point; start: DrawingAndLine; moved: boolean }
  | { kind: "outlinePoint"; index: number; point: number; fromM: Point; moved: boolean }
  | { kind: "shape"; index: number; fromM: Point; start: DrawingAndLine; moved: boolean }
  | { kind: "reshape"; index: number; fromM: Point; moved: boolean }
  | { kind: "receiver" | "shot"; index: number; fromM: Point; placeM: Point; moved: boolean }
  | { kind: "drawn"; tool: "circle" | "ellipse" | "rectangle"; fromM: Point; toM: Point };

const clamp = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);

interface Handle {
  atM: Point;
  role: "point" | "center" | "shape";
  point?: number;
}

const pointHandles = (pointsM: Point[]): Handle[] => pointsM.map((atM, point) => ({ atM, role: "point", point }));

function shapeHandles(shape: Shape): Handle[] {
  switch (shape.kind) {
    case "outline":
      return pointHandles(shape.points_m);
    case "circle":
      return [
        { atM: shape.center_m, role: "center" },
        { atM: [shape.center_m[0] + shape.radius_m, shape.center_m[1]], role: "shape" },
      ];
    case "ellipse":
    case "rectangle": {
      const [aM, bM] = shape.kind === "ellipse" ? shape.radii_m : [shape.size_m[0] / 2, shape.size_m[1] / 2];
      const turnRadians = (shape.angle_degrees * Math.PI) / 180;
      const [centerXM, centerDepthM] = shape.center_m;
      const cornerM: Point = [
        centerXM + aM * Math.cos(turnRadians) - bM * Math.sin(turnRadians),
        centerDepthM + aM * Math.sin(turnRadians) + bM * Math.cos(turnRadians),
      ];
      return [
        { atM: shape.center_m, role: "center" },
        { atM: cornerM, role: "shape" },
      ];
    }
  }
}

/** The curve `selection` names (the surface, the water table, an interface), its points edited. */
function curveSelected(selection: Selection): CurveAt | null {
  if (selection?.kind === "interface") return { kind: "interface", index: selection.index };
  if (selection?.kind === "surface" || selection?.kind === "water_table") return { kind: selection.kind };
  return null;
}

/** `edges` (each two indices into `positionsM`: x and depth, m) as an SVG path's lines, in m. */
function edgesPath(positionsM: number[][], edges: number[][]): string {
  const parts: string[] = [];
  for (const [a, b] of edges) parts.push(`M${positionsM[a][0]} ${positionsM[a][1]}L${positionsM[b][0]} ${positionsM[b][1]}`);
  return parts.join("");
}

export function Section(props: Props) {
  const { drawing, preview, picture, domain, mesh, tool, snap, selection } = props;
  const drawn = drawing.drawing;
  // The receivers and the shots, each its depth below the surface (its z here), and where each
  // stands: its depth below the section's top.
  const { receivers, shots } = drawing.line;
  const receiverXsM = useMemo(() => receiverPositionsM(receivers), [receivers]);
  const receiverZsM = useMemo(() => receiverDepthsM(receivers), [receivers]);
  const shotXsM = useMemo(() => shots.positions_m ?? preview?.shot_positions_m ?? [], [shots, preview]);
  const shotZsM = useMemo(() => shotDepthsM(shots, shotXsM), [shots, shotXsM]);
  // The first view takes in every receiver and shot.
  const takenM = takenSpanM(drawn.span_m, [...receiverXsM, ...shotXsM]);
  const plot = useSectionView(drawn.span_m, drawn.depth_m, { fitted: props.fitted, takenM });
  const { svg, view, setView, sx, sz, worldM, width, height, trueScale } = plot;
  const [drag, setDrag] = useState<Drag | null>(null);
  // The points drawn so far with the tool in hand: dropped with it.
  const [draft, setDraft] = useState<{ tool: Tool; pointsM: Point[] }>({ tool, pointsM: [] });
  const draftM = draft.tool === tool ? draft.pointsM : [];
  const setDraftM = (pointsM: Point[]) => setDraft({ tool, pointsM });
  const [cursorM, setCursorM] = useState<Point | null>(null);
  const [startM, endM] = drawn.span_m;

  // The curves as the server answers them for this drawing (null until it does).
  const answered = preview && preview.interface_curves_m.length === drawn.interfaces.length && preview.shape_curves_m.length === drawn.shapes.length;
  const interfaceCurvesM = answered ? preview.interface_curves_m : null;
  const shapeCurvesM = answered ? preview.shape_curves_m : null;
  // The surface and the water table as drawn (null: none; the surface is then the section's top).
  const surfaceM = drawnCurve(drawn.surface, preview?.surface_curve_m ?? null);
  const waterTableM = drawnCurve(drawn.water_table, preview?.water_table_curve_m ?? null);
  const receiverStandingDepthsM = useMemo(
    () => receiverXsM.map((xM, i) => standingDepthM(surfaceM, xM, receiverZsM[i])),
    [receiverXsM, receiverZsM, surfaceM],
  );
  const shotStandingDepthsM = useMemo(
    () => shotXsM.map((xM, i) => standingDepthM(surfaceM, xM, shotZsM[i])),
    [shotXsM, shotZsM, surfaceM],
  );
  const selectedShape = selection?.kind === "shape" ? drawn.shapes[selection.index] : undefined;
  const chosenCurveAt = curveSelected(selection);
  const chosenCurve =
    chosenCurveAt === null
      ? null
      : chosenCurveAt.kind === "interface"
        ? (drawn.interfaces[chosenCurveAt.index] ?? null)
        : (drawn[chosenCurveAt.kind] ?? null);
  // The point of the shape or curve selected that is in hand.
  const chosenPoint = selection && "point" in selection ? selection.point : undefined;
  const shownHandles = selectedShape ? shapeHandles(selectedShape) : chosenCurve ? pointHandles(chosenCurve.points_m) : [];

  // What holds a point: the first shape holding it, else its layer (-1: above the surface, or the
  // server not answered yet).
  const shapeUnder = (pointM: Point) => (shapeCurvesM ? shapeAt(shapeCurvesM, pointM) : -1);
  const layerUnder = (pointM: Point) =>
    interfaceCurvesM && drawn.background == null ? layerAt(interfaceCurvesM, surfaceM, pointM) : -1;
  // The receiver or the shot (`kind`) whose mark is the nearest (px, py) within reach (-1: none),
  // and how far (px): a ▽ above its tip, a ★ about its middle.
  const markerAt = (kind: "receiver" | "shot", px: number, py: number) => {
    const [xsM, standingDepthsM, rowPx] =
      kind === "receiver" ? [receiverXsM, receiverStandingDepthsM, RECEIVER_ROW_PX] : [shotXsM, shotStandingDepthsM, 0];
    let [found, leastPx] = [-1, Infinity];
    xsM.forEach((xM, i) => {
      const [acrossPx, downPx] = [px - sx(xM), py - (sz(standingDepthsM[i]) - rowPx)];
      const farPx = Math.hypot(acrossPx, downPx);
      if (Math.abs(acrossPx) <= NEAR_PX && Math.abs(downPx) <= NEAR_PX + 4 && farPx < leastPx) [found, leastPx] = [i, farPx];
    });
    return { index: found, farPx: leastPx };
  };
  // Where receiver or shot `index` stands: its x and its depth below the surface (m).
  const placeOf = (kind: "receiver" | "shot", index: number): Point =>
    kind === "receiver" ? [receiverXsM[index], receiverZsM[index]] : [shotXsM[index], shotZsM[index]];
  const handleAt = (px: number, py: number) =>
    shownHandles.find(({ atM }) => Math.hypot(sx(atM[0]) - px, sz(atM[1]) - py) <= NEAR_PX);
  // How far (px) the curve `curveM` passes from (px, py).
  const distanceToCurve = (curveM: number[][], px: number, py: number) => {
    let leastPx = Infinity;
    for (let i = 1; i < curveM.length; i++) {
      const [ax, ay, bx, by] = [sx(curveM[i - 1][0]), sz(curveM[i - 1][1]), sx(curveM[i][0]), sz(curveM[i][1])];
      const [dx, dy] = [bx - ax, by - ay];
      const along = dx || dy ? clamp(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0, 1) : 0;
      leastPx = Math.min(leastPx, Math.hypot(ax + along * dx - px, ay + along * dy - py));
    }
    return leastPx;
  };
  // The curve within reach of (px, py), the nearest: the water table, the surface, an interface
  // where one sees it.
  const curveAt = (px: number, py: number): CurveAt | null => {
    const near: [CurveAt, number][] = [
      ...(waterTableM ? [[{ kind: "water_table" }, distanceToCurve(waterTableM, px, py)] as [CurveAt, number]] : []),
      ...(surfaceM ? [[{ kind: "surface" }, distanceToCurve(surfaceM, px, py)] as [CurveAt, number]] : []),
      ...(answered ? preview.interface_pieces_m : []).map(
        (piecesM, index): [CurveAt, number] => [
          { kind: "interface", index },
          Math.min(...piecesM.map((pieceM) => distanceToCurve(pieceM, px, py))),
        ],
      ),
    ];
    const [found, farPx] = near.reduce((nearest, one) => (one[1] < nearest[1] ? one : nearest), [null as CurveAt | null, Infinity]);
    return farPx <= NEAR_PX ? found : null;
  };
  const selectionOf = (at: CurveAt): Selection => (at.kind === "interface" ? { kind: "interface", index: at.index } : { kind: at.kind });
  const sameCurve = (a: CurveAt | null, b: CurveAt) =>
    a !== null && a.kind === b.kind && (a.kind !== "interface" || (b.kind === "interface" && a.index === b.index));

  const edit = (next: DrawingAndLine, step: "new" | "same") => props.onEdit(next, step);
  const place = (pointM: Point) => snapped(pointM, drawn, snap);
  // A shot clicked: the chosen one, its domain and its mesh drawn.
  const choose = (shot: number) => {
    if (shot !== drawing.shot) edit({ ...drawing, shot }, "new");
  };

  const finish = (pointsM: Point[]) => {
    const keptM = pointsM.filter(
      (pointM, i) => i === 0 || !samePosition(pointM[0], pointsM[i - 1][0]) || !samePosition(pointM[1], pointsM[i - 1][1]),
    );
    setDraftM([]);
    if (keptM.length < (tool === "outline" ? 3 : 1)) return;
    if (tool === "surface" || tool === "water_table") {
      // A curve drawn takes the place of the one drawn before.
      edit(setCurve(drawing, tool, newCurve(keptM, drawn, props.smooth)), "new");
      props.onSelect({ kind: tool });
    } else if (tool === "interface") {
      const made = addInterface(drawing, newCurve(keptM, drawn, props.smooth));
      edit(made.drawing, "new");
      props.onSelect({ kind: "interface", index: made.index });
    } else {
      const made = addShape(drawing, newShape("outline", keptM, drawn, props.smooth));
      edit(made.drawing, "new");
      props.onSelect({ kind: "shape", index: made.index });
    }
    props.onTool("select");
  };

  useEffect(() => {
    if (!draftM.length) return;
    const key = (event: KeyboardEvent) => {
      if (event.key === "Enter") finish(draftM);
      else if (event.key === "Escape") setDraftM([]);
      else if (event.key === "Backspace") setDraftM(draftM.slice(0, -1));
      else return;
      event.preventDefault();
      event.stopPropagation();
    };
    window.addEventListener("keydown", key, true);
    return () => window.removeEventListener("keydown", key, true);
  });

  const pan = (event: ReactPointerEvent<SVGSVGElement>) =>
    begin(event, { kind: "pan", fromPx: [event.clientX, event.clientY], view });

  const down = (event: ReactPointerEvent<SVGSVGElement>) => {
    if (event.button === 1 || (event.button === 0 && (tool === "pan" || (event.shiftKey && !BY_POINTS.includes(tool))))) {
      pan(event);
      return;
    }
    if (event.button !== 0 && event.button !== 2) return;
    const box = svg.current!.getBoundingClientRect();
    const [px, py] = [event.clientX - box.left, event.clientY - box.top];
    const atM = worldM(px, py);
    const removing = event.button === 2 || event.altKey;

    if (tool === "zoom") {
      if (event.button === 0) begin(event, { kind: "box", fromPx: [px, py], toPx: [px, py] });
      return;
    }
    if (BY_POINTS.includes(tool)) {
      if (event.button !== 0) return;
      const placedM = place(atM);
      if (tool === "outline" && draftM.length >= 3 && Math.hypot(sx(draftM[0][0]) - px, sz(draftM[0][1]) - py) <= NEAR_PX)
        finish(draftM);
      else if (event.detail >= 2) finish([...draftM, placedM]);
      else setDraftM([...draftM, placedM]);
      return;
    }
    if (tool === "circle" || tool === "ellipse" || tool === "rectangle") {
      const placedM = place(atM);
      begin(event, { kind: "drawn", tool, fromM: placedM, toM: placedM });
      return;
    }
    if (tool === "receivers" || tool === "shots") {
      const kind = tool === "receivers" ? "receiver" : "shot";
      const { index } = markerAt(kind, px, py);
      if (index >= 0 && removing) {
        edit(
          kind === "receiver" ? removeReceiver(drawing, index) : removeShot(drawing, index, shotXsM, shotZsM),
          "new",
        );
        props.onSelect(null);
      } else if (index >= 0) {
        props.onSelect({ kind, index });
        if (kind === "shot") choose(index);
        begin(event, { kind, index, fromM: atM, placeM: placeOf(kind, index), moved: false });
      } else if (!removing) {
        const xM = place(atM)[0];
        const next = kind === "receiver" ? addReceiver(drawing, xM) : addShot(drawing, xM, shotXsM, shotZsM);
        edit(next, "new");
        const placedXsM =
          kind === "receiver" ? receiverPositionsM(next.line.receivers) : (next.line.shots.positions_m ?? []);
        props.onSelect({ kind, index: placedXsM.findIndex((placedM) => samePosition(placedM, xM)) });
      }
      return;
    }
    // select and point: a handle of the selected shape or curve, a marker, a curve, a shape, a
    // layer, or the ground.
    const handle = handleAt(px, py);
    if (handle && selection?.kind === "shape") {
      const index = selection.index;
      if (handle.role === "point" && removing) {
        edit(removeOutlinePoint(drawing, index, handle.point!), "new");
        props.onSelect({ kind: "shape", index });
      } else if (handle.role === "point") {
        props.onSelect({ kind: "shape", index, point: handle.point });
        begin(event, { kind: "outlinePoint", index, point: handle.point!, fromM: atM, moved: false });
      } else if (handle.role === "shape") {
        begin(event, { kind: "reshape", index, fromM: atM, moved: false });
      } else {
        begin(event, { kind: "shape", index, fromM: atM, start: drawing, moved: false });
      }
      return;
    }
    if (handle && chosenCurveAt) {
      if (removing) {
        edit(removeCurvePoint(drawing, chosenCurveAt, handle.point!), "new");
        props.onSelect(selectionOf(chosenCurveAt));
      } else {
        props.onSelect({ ...selectionOf(chosenCurveAt), point: handle.point } as Selection);
        begin(event, { kind: "curvePoint", at: chosenCurveAt, point: handle.point!, fromM: atM, moved: false });
      }
      return;
    }
    if (tool === "point" && chosenCurveAt && chosenCurve && !removing) {
      const placedM = place(atM);
      const next = addCurvePoint(drawing, chosenCurveAt, placedM);
      edit(next, "new");
      const nextCurve =
        chosenCurveAt.kind === "interface" ? next.drawing.interfaces[chosenCurveAt.index] : next.drawing[chosenCurveAt.kind];
      const placed = nextCurve?.points_m.findIndex(([xM]) => samePosition(xM, placedM[0])) ?? -1;
      if (placed >= 0) {
        props.onSelect({ ...selectionOf(chosenCurveAt), point: placed } as Selection);
        begin(event, { kind: "curvePoint", at: chosenCurveAt, point: placed, fromM: atM, moved: true });
      }
      return;
    }
    if (tool === "point" && selectedShape?.kind === "outline" && !removing) {
      const index = selection!.kind === "shape" ? selection!.index : 0;
      const next = addOutlinePoint(drawing, index, place(atM));
      edit(next, "new");
      const added = next.drawing.shapes[index] as typeof selectedShape;
      const point = added.points_m.findIndex((pointM, i) => pointM !== selectedShape.points_m[i]);
      const placed = point === -1 ? added.points_m.length - 1 : point;
      props.onSelect({ kind: "shape", index, point: placed });
      begin(event, { kind: "outlinePoint", index, point: placed, fromM: atM, moved: true });
      return;
    }
    // A receiver or a shot, the nearer where both are in reach: a shot clicked chosen too.
    const [receiver, shot] = [markerAt("receiver", px, py), markerAt("shot", px, py)];
    const [marked, marker] =
      shot.farPx <= receiver.farPx ? (["shot", shot] as const) : (["receiver", receiver] as const);
    if (marker.index >= 0) {
      props.onSelect({ kind: marked, index: marker.index });
      if (marked === "shot") choose(marker.index);
      begin(event, {
        kind: marked,
        index: marker.index,
        fromM: atM,
        placeM: placeOf(marked, marker.index),
        moved: false,
      });
      return;
    }
    // A curve: the selected one is moved whole by a drag, another selected (the drag panning).
    const curve = curveAt(px, py);
    if (curve) {
      props.onSelect(selectionOf(curve));
      if (sameCurve(chosenCurveAt, curve)) begin(event, { kind: "curve", at: curve, fromM: atM, start: drawing, moved: false });
      else pan(event);
      return;
    }
    // A shape: the selected one is moved by a drag, another selected (the drag panning); else a
    // layer marked, its row shown, the drag panning, as on empty ground.
    const shapeIndex = shapeUnder(atM);
    if (shapeIndex >= 0 && selection?.kind === "shape" && selection.index === shapeIndex) {
      props.onSelect({ kind: "shape", index: shapeIndex });
      begin(event, { kind: "shape", index: shapeIndex, fromM: atM, start: drawing, moved: false });
      return;
    }
    const layer = shapeIndex >= 0 ? -1 : layerUnder(atM);
    props.onSelect(shapeIndex >= 0 ? { kind: "shape", index: shapeIndex } : layer >= 0 ? { kind: "layer", index: layer } : null);
    pan(event);
  };

  const begin = (event: ReactPointerEvent<SVGSVGElement>, started: Drag) => {
    svg.current!.setPointerCapture(event.pointerId);
    setDrag(started);
  };

  const move = (event: ReactPointerEvent<SVGSVGElement>) => {
    const box = svg.current!.getBoundingClientRect();
    const [px, py] = [event.clientX - box.left, event.clientY - box.top];
    const atM = worldM(px, py);
    setCursorM(atM);
    if (!drag) return;
    if (drag.kind === "pan") {
      const [dxPx, dyPx] = [event.clientX - drag.fromPx[0], event.clientY - drag.fromPx[1]];
      setView({
        ...drag.view,
        x0M: drag.view.x0M - dxPx / drag.view.xPxPerM,
        z0M: drag.view.z0M - dyPx / drag.view.zPxPerM,
      });
      return;
    }
    if (drag.kind === "box") {
      setDrag({ ...drag, toPx: [px, py] });
      return;
    }
    if (drag.kind === "drawn") {
      setDrag({ ...drag, toM: place(atM) });
      return;
    }
    const far = Math.hypot((atM[0] - drag.fromM[0]) * view.xPxPerM, (atM[1] - drag.fromM[1]) * view.zPxPerM) > DRAG_PX;
    if (!drag.moved && !far) return;
    const now = drawing;
    const byM = place([atM[0] - drag.fromM[0], atM[1] - drag.fromM[1]]);
    let next: DrawingAndLine;
    switch (drag.kind) {
      case "curvePoint":
        next = moveCurvePoint(now, drag.at, drag.point, place(atM));
        break;
      case "curve":
        next = moveCurveBy(drag.start, drag.at, byM);
        break;
      case "outlinePoint":
        next = moveOutlinePoint(now, drag.index, drag.point, place(atM));
        break;
      case "shape":
        next = moveShapeBy(drag.start, drag.index, byM);
        break;
      case "reshape":
        next = reshape(now, drag.index, place(atM));
        break;
      case "receiver":
      case "shot": {
        // Moved as the pointer moves: down to its depth, never above the surface (held on it
        // within reach of it).
        const [fromXM, fromDepthM] = drag.placeM;
        const xM = place([fromXM + atM[0] - drag.fromM[0], 0])[0];
        const depthM = draggedDepthM(fromDepthM, atM[1] - drag.fromM[1], NEAR_PX / view.zPxPerM, now.drawing, snap);
        next =
          drag.kind === "receiver"
            ? moveReceiver(now, drag.index, xM, depthM)
            : moveShot(now, drag.index, xM, depthM, shotXsM, shotZsM);
        break;
      }
    }
    // A step begins with the drag's first change.
    if (next === now) return;
    edit(next, drag.moved ? "same" : "new");
    if (!drag.moved) setDrag({ ...drag, moved: true });
  };

  const up = () => {
    if (drag?.kind === "drawn") {
      const [fromM, toM] = [drag.fromM, drag.toM];
      const tiny = Math.hypot((toM[0] - fromM[0]) * view.xPxPerM, (toM[1] - fromM[1]) * view.zPxPerM) <= DRAG_PX;
      const reachM = (endM - startM) / 20;
      const pointsM: Point[] = tiny
        ? drag.tool === "circle"
          ? [fromM, [fromM[0] + reachM, fromM[1]]]
          : [
              [fromM[0] - reachM, fromM[1] - reachM / 2],
              [fromM[0] + reachM, fromM[1] + reachM / 2],
            ]
        : [fromM, toM];
      const made = addShape(drawing, newShape(drag.tool, pointsM, drawn));
      edit(made.drawing, "new");
      props.onSelect({ kind: "shape", index: made.index });
      props.onTool("select");
    }
    if (drag?.kind === "box") zoomTo(drag.fromPx, drag.toPx);
    setDrag(null);
  };

  // The zoom's box (px, either corner first) filling the plot; at true scale, its middle at the
  // plot's, as much across as down. A box too small to see is no zoom.
  const zoomTo = (fromPx: Point, toPx: Point) => {
    const [leftPx, rightPx] = [Math.min(fromPx[0], toPx[0]), Math.max(fromPx[0], toPx[0])];
    const [topPx, bottomPx] = [Math.min(fromPx[1], toPx[1]), Math.max(fromPx[1], toPx[1])];
    if (rightPx - leftPx <= DRAG_PX || bottomPx - topPx <= DRAG_PX) return;
    const [plotWidthPx, plotHeightPx] = [width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX, height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX];
    const [[leftM, topM], [rightM, bottomM]] = [worldM(leftPx, topPx), worldM(rightPx, bottomPx)];
    let [xPxPerM, zPxPerM] = [plotWidthPx / (rightM - leftM), plotHeightPx / (bottomM - topM)];
    if (trueScale) xPxPerM = zPxPerM = Math.min(xPxPerM, zPxPerM);
    const [middleXM, middleZM] = [(leftM + rightM) / 2, (topM + bottomM) / 2];
    setView({ xPxPerM, zPxPerM, x0M: middleXM - plotWidthPx / 2 / xPxPerM, z0M: middleZM - plotHeightPx / 2 / zPxPerM });
  };

  // The domain as lines, as the view draws them, kept while the view and the server's answers stay.
  const edges = drawing.line.specfem2d.absorbing_boundary;
  const drawnShotDomain = useMemo(() => {
    const shotDomain = domain && drawnDomain(domain, surfaceM, edges);
    return (
      shotDomain && {
        outline: plotted(shotDomain.outlineM, view),
        inner: shotDomain.innerM && plotted(shotDomain.innerM, view),
        absorbing: shotDomain.absorbingM && plotted(shotDomain.absorbingM, view),
      }
    );
  }, [domain, surfaceM, edges, view]);
  // The mesh's lines in metres, once an answer: the view moves them whole.
  const meshPaths = useMemo(
    () => mesh && { plain: edgesPath(mesh.positions_m, mesh.plain_edges), absorbing: edgesPath(mesh.positions_m, mesh.absorbing_edges) },
    [mesh],
  );
  // The pieces one sees of the interfaces and the shapes, the selected one chosen.
  const pieces = useMemo(
    () =>
      answered
        ? [
            ...preview.interface_pieces_m.flatMap((piecesM, i) =>
              piecesM.map((pointsM) => ({ pointsM, chosen: selection?.kind === "interface" && selection.index === i })),
            ),
            ...preview.shape_pieces_m.flatMap((piecesM, i) =>
              piecesM.map((pointsM) => ({ pointsM, chosen: selection?.kind === "shape" && selection.index === i })),
            ),
          ]
        : [],
    [answered, preview, selection],
  );

  const shapeHere = cursorM ? shapeUnder(cursorM) : -1;
  const layerHere = cursorM && shapeHere < 0 ? layerUnder(cursorM) : -1;
  const partHere = shapeHere >= 0 ? drawn.shapes[shapeHere] : layerHere >= 0 ? drawn.layers[layerHere] : null;
  const grid = preview?.shear_velocity_picture;
  const drawnDraft = drag?.kind === "drawn" ? drag : null;
  const cursorStyle =
    drag?.kind === "pan"
      ? "grabbing"
      : tool === "pan"
        ? "grab"
        : tool === "zoom"
          ? "zoom-in"
          : tool === "select"
            ? "default"
            : tool === "point"
              ? "copy"
              : "crosshair";
  const surfacePoints = surfaceM && plotted(surfaceM, view);

  return (
    <SectionPlot
      plot={plot}
      spanM={drawn.span_m}
      depthM={drawn.depth_m}
      label="The section: draw on it with the tools"
      cursor={cursorStyle}
      overlay={props.meshStatus}
      under={
        grid && (
          <>
            {preview.empty !== null &&
              (surfacePoints ? (
                <polygon
                  points={`${surfacePoints} ${sx(endM)},${sz(drawn.depth_m)} ${sx(startM)},${sz(drawn.depth_m)}`}
                  fill="url(#modeling-empty)"
                />
              ) : (
                <rect
                  x={sx(startM)}
                  y={sz(0)}
                  width={(endM - startM) * view.xPxPerM}
                  height={drawn.depth_m * view.zPxPerM}
                  fill="url(#modeling-empty)"
                />
              ))}
            {picture && (
              <image
                href={picture}
                x={sx(grid.start_m)}
                y={sz(0)}
                width={(grid.end_m - grid.start_m) * view.xPxPerM}
                height={grid.depth_m * view.zPxPerM}
                preserveAspectRatio="none"
                className="picture"
              />
            )}
          </>
        )
      }
      beneath={
        <>
          {meshPaths && (
            <g
              className="mesh-lines"
              role="img"
              aria-label={`Shot ${drawing.shot + 1}'s mesh`}
              transform={`matrix(${view.xPxPerM} 0 0 ${view.zPxPerM} ${sx(0)} ${sz(0)})`}
            >
              <path d={meshPaths.absorbing} className="absorbing" />
              <path d={meshPaths.plain} className="plain" />
            </g>
          )}
          {drawnShotDomain && (
            <g className="domain" role="img" aria-label={`Shot ${drawing.shot + 1}'s domain, as SPECFEM2D meshes it`}>
              <polygon points={drawnShotDomain.outline} className="outline halo" />
              <polygon points={drawnShotDomain.outline} className="outline" />
              {drawnShotDomain.inner && <polyline points={drawnShotDomain.inner} className="inner" />}
              {drawnShotDomain.absorbing && <polyline points={drawnShotDomain.absorbing} className="absorbing-edges" />}
            </g>
          )}
        </>
      }
      above={
        <>
          {shownHandles.map((handle, i) => {
            const chosen = handle.role === "point" && chosenPoint === handle.point;
            const [hx, hz] = [sx(handle.atM[0]), sz(handle.atM[1])];
            return handle.role === "point" ? (
              <circle key={i} cx={hx} cy={hz} r={chosen ? 6 : 5} className={chosen ? "handle chosen" : "handle"} />
            ) : (
              <rect
                key={i}
                x={hx - 5}
                y={hz - 5}
                width={10}
                height={10}
                className={handle.role === "center" ? "handle center" : "handle"}
              />
            );
          })}
          {draftM.length > 0 && (
            <g className="draft">
              <polyline
                points={[...draftM, ...(cursorM ? [place(cursorM)] : [])]
                  .map(([xM, depthM]) => `${sx(xM)},${sz(depthM)}`)
                  .join(" ")}
              />
              {draftM.map(([xM, depthM], i) => (
                <circle key={i} cx={sx(xM)} cy={sz(depthM)} r={4} />
              ))}
            </g>
          )}
          {drawnDraft && <ShapeDraft drag={drawnDraft} sx={sx} sz={sz} />}
          {drag?.kind === "box" && (
            <rect
              x={Math.min(drag.fromPx[0], drag.toPx[0])}
              y={Math.min(drag.fromPx[1], drag.toPx[1])}
              width={Math.abs(drag.toPx[0] - drag.fromPx[0])}
              height={Math.abs(drag.toPx[1] - drag.fromPx[1])}
              className="zoom-box"
            />
          )}
        </>
      }
      pieces={pieces}
      surfaceM={surfaceM}
      waterTableM={waterTableM}
      chosenCurve={selection?.kind === "surface" || selection?.kind === "water_table" ? selection.kind : null}
      receivers={receiverXsM.map((xM, i) => ({
        xM,
        depthM: receiverStandingDepthsM[i],
        chosen: selection?.kind === "receiver" && selection.index === i,
      }))}
      shots={shotXsM.map((xM, i) => ({
        xM,
        depthM: shotStandingDepthsM[i],
        chosen: (selection?.kind === "shot" && selection.index === i) || i === drawing.shot,
      }))}
      bar={
        grid && grid.min_shear_velocity_m_per_s !== null && grid.max_shear_velocity_m_per_s !== null
          ? { low: grid.min_shear_velocity_m_per_s, high: grid.max_shear_velocity_m_per_s, label: "Vs (m/s)", color: COLOR_MAPS.shear_velocity }
          : null
      }
      readout={
        cursorM ? (
          <>
            <span>{placeText(cursorM)}</span>
            {partHere && (
              <span>
                {partHere.name},{" "}
                {described(partHere.material, partHere.material.kind === "soil" ? soilName(partHere.material, props.soils) : null)}
              </span>
            )}
          </>
        ) : (
          <span>{hint(tool, draftM.length)}</span>
        )
      }
      handlers={{
        onPointerDown: down,
        onPointerMove: move,
        onPointerUp: up,
        onPointerCancel: up,
        onPointerLeave: () => setCursorM(null),
      }}
    />
  );
}

function hint(tool: Tool, drafted: number): string {
  switch (tool) {
    case "pan":
      return "Drag to move the view; the wheel zooms.";
    case "zoom":
      return "Drag a box to zoom into it; the wheel zooms too.";
    case "select":
      return "Click a part to select it, drag it to move it.";
    case "point":
      return "Click by the selected curve to add a point.";
    case "interface":
    case "surface":
    case "water_table":
      return drafted ? "Click to add points; Enter ends it, Esc drops it." : "Click along it, left to right.";
    case "outline":
      return drafted ? "Click to add points; Enter or the first point closes it." : "Click around the shape's outline.";
    case "circle":
      return "Drag from the centre to the edge.";
    case "ellipse":
    case "rectangle":
      return "Drag across the shape, corner to corner.";
    case "receivers":
      return "Click on the line to place a receiver, drag one to move it.";
    case "shots":
      return "Click on the line to place a shot, drag one to move it.";
  }
}

function ShapeDraft({
  drag,
  sx,
  sz,
}: {
  drag: Extract<Drag, { kind: "drawn" }>;
  sx: (xM: number) => number;
  sz: (depthM: number) => number;
}) {
  const [fromM, toM] = [drag.fromM, drag.toM];
  if (drag.tool === "circle") {
    // A circle in metres: drawn as the view stretches it.
    const radiusM = Math.hypot(toM[0] - fromM[0], toM[1] - fromM[1]);
    const [cx, cz] = [sx(fromM[0]), sz(fromM[1])];
    return (
      <ellipse
        cx={cx}
        cy={cz}
        rx={sx(fromM[0] + radiusM) - cx}
        ry={sz(fromM[1] + radiusM) - cz}
        className="draft-shape"
      />
    );
  }
  const [x0, x1] = [Math.min(sx(fromM[0]), sx(toM[0])), Math.max(sx(fromM[0]), sx(toM[0]))];
  const [z0, z1] = [Math.min(sz(fromM[1]), sz(toM[1])), Math.max(sz(fromM[1]), sz(toM[1]))];
  return drag.tool === "ellipse" ? (
    <ellipse cx={(x0 + x1) / 2} cy={(z0 + z1) / 2} rx={(x1 - x0) / 2} ry={(z1 - z0) / 2} className="draft-shape" />
  ) : (
    <rect x={x0} y={z0} width={x1 - x0} height={z1 - z0} className="draft-shape" />
  );
}
