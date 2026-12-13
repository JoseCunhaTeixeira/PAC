// The section: the painted grid in the model's frame, a soil drawing's parts filled over it
// (PartFills: a soil its type's colour, an elastic part its Vs; the soils' legend under it), and
// past the frame only the ground the chosen shot's run carries there, faded (PastModel); the
// interfaces and the shapes in the pieces one sees of them (sigpipe's), the surface and the water
// table, the selected interface's or shape's handles, the receivers and shots where they stand (on
// the surface or under it), and the chosen shot's domain (its outline, its C-PML's layers hatched
// or Stacey's absorbing sides, each named in the legend) and mesh; zoomed with the wheel or a box,
// panned with the hand or a drag on the ground, drawn on with the tools.

import { type PointerEvent as ReactPointerEvent, type ReactNode, useEffect, useMemo, useState } from "react";
import { MOVING_CURSOR, TOOL_CURSORS } from "../kit/plotBox";
import { COLOR_MAPS } from "../plots/colormaps";
import { paintValues, shearVelocityColor } from "./colors";
import { GridCells } from "./GridCells";
import {
  addInterfacePoint,
  addInterface,
  addOutlinePoint,
  addReceiver,
  addShape,
  addShot,
  moveInterfaceBy,
  moveInterfacePoint,
  moveOutlinePoint,
  moveReceiver,
  moveShapeBy,
  moveShot,
  newInterface,
  newShape,
  removeInterfacePoint,
  removeOutlinePoint,
  removeReceiver,
  removeShot,
  reshape,
  setInterface,
  snapped,
} from "./edit";
import {
  type InterfaceAt,
  type InterfaceName,
  described,
  drawnInterface,
  drawnDomain,
  drawnWaterTable,
  hasSoil,
  layerAt,
  pastModelM,
  type Point,
  receiverPositionsM,
  shapeAt,
  soilColor,
  type ShapeKind,
  soilName,
  surfaceDepthM,
} from "./model";
import { linePaths } from "./meshes";
import { SectionPlot } from "./SectionPlot";
import { PartFills, SoilsLegend } from "./PartFills";
import { PastModel } from "./PastModel";
import {
  ABSORBING_LAYERS,
  DRAG_PX,
  EMPTY_GROUND,
  placeReadout,
  plotted,
  RECEIVER_ROW_PX,
  takenSpanM,
  widestM,
  useSectionView,
  type View,
} from "./sectionView";
import type {
  SchemaAnyShape as Shape,
  SchemaDrawing as Drawing,
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaMeshLines as MeshLines,
  SchemaPreview as Preview,
  SchemaShotDomain as ShotDomain,
  SchemaSoilChoice as SoilChoice,
} from "../schema";
import { samePosition } from "../kit/numbers";
import { AXES } from "../plots/plotDraw";

export type Tool = "pan" | "zoom" | "select" | "point" | "interface" | ShapeKind | InterfaceName | "receivers" | "shots";

/** A layer or a shape of a drawing. */
type Part = Drawing["layers"][number] | Drawing["shapes"][number];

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
  /** The chosen shot's domain (null: none known). */
  domain: ShotDomain | null;
  /** The chosen shot's mesh, where shown and answered. */
  mesh: MeshLines | null;
  /** Over the section, at its top: how its mesh is coming (being made, refused and why). */
  meshStatus?: ReactNode;
  tool: Tool;
  /** What is placed lands on the grid's lines (sectionGrid's). */
  snap: boolean;
  smooth: boolean;
  selection: Selection;
  fitted: number;
  onSelect(selection: Selection): void;
  onEdit(next: DrawingAndLine, step: "new" | "same"): void;
  onTool(tool: Tool): void;
}

// How near a handle, a marker or an interface is to be picked: a receiver's ▽ above its tip (the
// plot's RECEIVER_ROW_PX), a shot's ★ about its middle, where each stands.
const NEAR_PX = 8;
// The tools that draw by clicking points, ended with Enter (a double click too).
const BY_POINTS: Tool[] = ["interface", "outline", "surface", "water_table"];

type Drag =
  | { kind: "pan"; fromPx: Point; view: View }
  | { kind: "box"; fromPx: Point; toPx: Point }
  | { kind: "interfacePoint"; at: InterfaceAt; point: number; fromM: Point; moved: boolean }
  | { kind: "interface"; at: InterfaceAt; fromM: Point; start: DrawingAndLine; moved: boolean }
  | { kind: "outlinePoint"; index: number; point: number; fromM: Point; moved: boolean }
  | { kind: "shape"; index: number; fromM: Point; start: DrawingAndLine; moved: boolean }
  | { kind: "reshape"; index: number; fromM: Point; moved: boolean }
  | { kind: "receiver" | "shot"; index: number; fromM: Point; fromXM: number; moved: boolean }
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

/** The interface `selection` names (the surface, the water table, one between two layers), its points
 * edited. */
function interfaceSelected(selection: Selection): InterfaceAt | null {
  if (selection?.kind === "interface") return { kind: "interface", index: selection.index };
  if (selection?.kind === "surface" || selection?.kind === "water_table") return { kind: selection.kind };
  return null;
}

/** What `selection` shows whole, dashed where one does not see it: the interface selected, or a
 * layer's top and base (the interfaces over and under it, of `interfaceCount`); the shape
 * selected (null: none). */
function shownWhole(selection: Selection, interfaceCount: number): { interfaces: number[]; shape: number | null } {
  if (selection?.kind === "interface") return { interfaces: [selection.index], shape: null };
  if (selection?.kind === "layer") {
    const bounds = [selection.index - 1, selection.index];
    return { interfaces: bounds.filter((index) => index >= 0 && index < interfaceCount), shape: null };
  }
  return { interfaces: [], shape: selection?.kind === "shape" ? selection.index : null };
}

export function Section(props: Props) {
  const { drawing, preview, domain, mesh, tool, snap, selection } = props;
  const drawn = drawing.drawing;
  // The receivers and the shots, on the surface (PAC places them nowhere else): where each stands
  // along the line, and its depth below the section's top there.
  const { receivers, shots } = drawing.line;
  const receiverXsM = useMemo(() => receiverPositionsM(receivers), [receivers]);
  const shotXsM = useMemo(() => shots.positions_m ?? preview?.shot_positions_m ?? [], [shots, preview]);
  // The first view takes in every receiver and shot; zoomed out, the chosen shot's domain too, its
  // PML around the model.
  const takenM = takenSpanM(drawn.span_m, [...receiverXsM, ...shotXsM]);
  const widest = widestM(takenM, drawn.depth_m, domain);
  const plot = useSectionView(drawn.span_m, drawn.depth_m, { fitted: props.fitted, takenM, widest });
  const { svg, view, setView, sx, sz, worldM } = plot;
  const [drag, setDrag] = useState<Drag | null>(null);
  // The points drawn so far with the tool in hand: dropped with it.
  const [draft, setDraft] = useState<{ tool: Tool; pointsM: Point[] }>({ tool, pointsM: [] });
  const draftM = draft.tool === tool ? draft.pointsM : [];
  const setDraftM = (pointsM: Point[]) => setDraft({ tool, pointsM });
  const [cursorM, setCursorM] = useState<Point | null>(null);
  const [startM, endM] = drawn.span_m;

  // The interfaces as the server answers them for this drawing (null until it does).
  const answered = preview && preview.drawn_interfaces_m.length === drawn.interfaces.length && preview.drawn_shapes_m.length === drawn.shapes.length;
  const drawnInterfacesM = answered ? preview.drawn_interfaces_m : null;
  const drawnShapesM = answered ? preview.drawn_shapes_m : null;
  // A soil drawing's parts filled, each soil its type's colour, once the server has named them for
  // this drawing.
  const soilsShown = answered && hasSoil(drawn);
  // The surface and the water table as drawn (null: none; the surface is then the section's top).
  const surfaceM = drawnInterface(drawn.surface, preview?.drawn_surface_m ?? null);
  const waterTableM = drawnInterface(drawn.water_table, preview?.drawn_water_table_m ?? null);
  const receiverStandingDepthsM = useMemo(
    () => receiverXsM.map((xM) => surfaceDepthM(surfaceM, xM)),
    [receiverXsM, surfaceM],
  );
  const shotStandingDepthsM = useMemo(() => shotXsM.map((xM) => surfaceDepthM(surfaceM, xM)), [shotXsM, surfaceM]);
  const whole = useMemo(() => shownWhole(selection, drawn.interfaces.length), [selection, drawn.interfaces.length]);
  const selectedShape = selection?.kind === "shape" ? drawn.shapes[selection.index] : undefined;
  const chosenInterfaceAt = interfaceSelected(selection);
  const chosenInterface =
    chosenInterfaceAt === null
      ? null
      : chosenInterfaceAt.kind === "interface"
        ? (drawn.interfaces[chosenInterfaceAt.index] ?? null)
        : (drawn[chosenInterfaceAt.kind] ?? null);
  // The point of the shape or interface selected that is in hand.
  const chosenPoint = selection && "point" in selection ? selection.point : undefined;
  const shownHandles = selectedShape ? shapeHandles(selectedShape) : chosenInterface ? pointHandles(chosenInterface.points_m) : [];

  // What holds a point: the first shape holding it, else its layer (-1: above the surface, or the
  // server not answered yet).
  const shapeUnder = (pointM: Point) => (drawnShapesM ? shapeAt(drawnShapesM, pointM) : -1);
  const layerUnder = (pointM: Point) =>
    drawnInterfacesM && drawn.background == null ? layerAt(drawnInterfacesM, surfaceM, pointM) : -1;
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
  // Where receiver or shot `index` stands along the line (m).
  const xOf = (kind: "receiver" | "shot", index: number) => (kind === "receiver" ? receiverXsM : shotXsM)[index];
  const handleAt = (px: number, py: number) =>
    shownHandles.find(({ atM }) => Math.hypot(sx(atM[0]) - px, sz(atM[1]) - py) <= NEAR_PX);
  // How far (px) the interface `interfaceM` passes from (px, py).
  const distanceToInterface = (interfaceM: number[][], px: number, py: number) => {
    let leastPx = Infinity;
    for (let i = 1; i < interfaceM.length; i++) {
      const [ax, ay, bx, by] = [sx(interfaceM[i - 1][0]), sz(interfaceM[i - 1][1]), sx(interfaceM[i][0]), sz(interfaceM[i][1])];
      const [dx, dy] = [bx - ax, by - ay];
      const along = dx || dy ? clamp(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0, 1) : 0;
      leastPx = Math.min(leastPx, Math.hypot(ax + along * dx - px, ay + along * dy - py));
    }
    return leastPx;
  };
  // The interface within reach of (px, py), the nearest: the water table, the surface, one between
  // two layers where one sees it, or anywhere along it where the selection shows it whole.
  const interfaceAt = (px: number, py: number): InterfaceAt | null => {
    const near: [InterfaceAt, number][] = [
      ...(waterTableM ? [[{ kind: "water_table" }, distanceToInterface(waterTableM, px, py)] as [InterfaceAt, number]] : []),
      ...(surfaceM ? [[{ kind: "surface" }, distanceToInterface(surfaceM, px, py)] as [InterfaceAt, number]] : []),
      ...(answered ? preview.interface_pieces_m : []).map((piecesM, index): [InterfaceAt, number] => [
        { kind: "interface", index },
        drawnInterfacesM && whole.interfaces.includes(index)
          ? distanceToInterface(drawnInterfacesM[index], px, py)
          : Math.min(...piecesM.map((pieceM) => distanceToInterface(pieceM, px, py))),
      ]),
    ];
    const [found, farPx] = near.reduce((nearest, one) => (one[1] < nearest[1] ? one : nearest), [null as InterfaceAt | null, Infinity]);
    return farPx <= NEAR_PX ? found : null;
  };
  const selectionOf = (at: InterfaceAt): Selection => (at.kind === "interface" ? { kind: "interface", index: at.index } : { kind: at.kind });
  const sameInterface = (a: InterfaceAt | null, b: InterfaceAt) =>
    a !== null && a.kind === b.kind && (a.kind !== "interface" || (b.kind === "interface" && a.index === b.index));

  const edit = (next: DrawingAndLine, step: "new" | "same") => props.onEdit(next, step);
  // Snapped, what is placed lands on the grid's lines the section draws (finer zoomed in).
  const gridM = snap ? plot.grid.stepsM : null;
  const place = (pointM: Point) => snapped(pointM, drawn, gridM);
  // A shot clicked: the chosen one, its domain and its mesh drawn; a view, no step to undo.
  const choose = (shot: number) => {
    if (shot !== drawing.shot) edit({ ...drawing, shot }, "same");
  };

  const finish = (pointsM: Point[]) => {
    const keptM = pointsM.filter(
      (pointM, i) => i === 0 || !samePosition(pointM[0], pointsM[i - 1][0]) || !samePosition(pointM[1], pointsM[i - 1][1]),
    );
    setDraftM([]);
    if (keptM.length < (tool === "outline" ? 3 : 1)) return;
    if (tool === "surface" || tool === "water_table") {
      // An interface drawn takes the place of the one drawn before.
      edit(setInterface(drawing, tool, newInterface(keptM, drawn, props.smooth)), "new");
      props.onSelect({ kind: tool });
    } else if (tool === "interface") {
      const made = addInterface(drawing, newInterface(keptM, drawn, props.smooth));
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
          kind === "receiver" ? removeReceiver(drawing, index) : removeShot(drawing, index, shotXsM),
          "new",
        );
        props.onSelect(null);
      } else if (index >= 0) {
        props.onSelect({ kind, index });
        if (kind === "shot") choose(index);
        begin(event, { kind, index, fromM: atM, fromXM: xOf(kind, index), moved: false });
      } else if (!removing) {
        const xM = place(atM)[0];
        const next = kind === "receiver" ? addReceiver(drawing, xM) : addShot(drawing, xM, shotXsM);
        edit(next, "new");
        const placedXsM =
          kind === "receiver" ? receiverPositionsM(next.line.receivers) : (next.line.shots.positions_m ?? []);
        props.onSelect({ kind, index: placedXsM.findIndex((placedM) => samePosition(placedM, xM)) });
      }
      return;
    }
    // select and point: a handle of the selected shape or interface, a marker, an interface, a shape, a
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
    if (handle && chosenInterfaceAt) {
      if (removing) {
        edit(removeInterfacePoint(drawing, chosenInterfaceAt, handle.point!), "new");
        props.onSelect(selectionOf(chosenInterfaceAt));
      } else {
        props.onSelect({ ...selectionOf(chosenInterfaceAt), point: handle.point } as Selection);
        begin(event, { kind: "interfacePoint", at: chosenInterfaceAt, point: handle.point!, fromM: atM, moved: false });
      }
      return;
    }
    if (tool === "point" && chosenInterfaceAt && chosenInterface && !removing) {
      const placedM = place(atM);
      const next = addInterfacePoint(drawing, chosenInterfaceAt, placedM);
      edit(next, "new");
      const nextInterface =
        chosenInterfaceAt.kind === "interface" ? next.drawing.interfaces[chosenInterfaceAt.index] : next.drawing[chosenInterfaceAt.kind];
      const placed = nextInterface?.points_m.findIndex(([xM]) => samePosition(xM, placedM[0])) ?? -1;
      if (placed >= 0) {
        props.onSelect({ ...selectionOf(chosenInterfaceAt), point: placed } as Selection);
        begin(event, { kind: "interfacePoint", at: chosenInterfaceAt, point: placed, fromM: atM, moved: true });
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
        fromXM: xOf(marked, marker.index),
        moved: false,
      });
      return;
    }
    // An interface: the selected one is moved whole by a drag, another selected (the drag panning).
    const near = interfaceAt(px, py);
    if (near) {
      props.onSelect(selectionOf(near));
      if (sameInterface(chosenInterfaceAt, near)) begin(event, { kind: "interface", at: near, fromM: atM, start: drawing, moved: false });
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
      case "interfacePoint":
        next = moveInterfacePoint(now, drag.at, drag.point, place(atM));
        break;
      case "interface":
        next = moveInterfaceBy(drag.start, drag.at, byM);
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
        // Moved along the surface as the pointer moves across it (PAC places them on it only).
        const xM = place([drag.fromXM + atM[0] - drag.fromM[0], 0])[0];
        next = drag.kind === "receiver" ? moveReceiver(now, drag.index, xM) : moveShot(now, drag.index, xM, shotXsM);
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
    if (drag?.kind === "box") plot.zoomTo(drag.fromPx, drag.toPx);
    setDrag(null);
  };

  // The domain as the view draws it, its sides down past the plot's bottom (the svg's), kept while
  // the view and the server's answers stay; where its run carries the ground past the model.
  const edges = drawing.line.specfem2d.absorbing_boundary;
  const belowM = worldM(0, plot.height)[1];
  const pastM = useMemo(() => (domain ? pastModelM(domain, drawn.span_m) : []), [domain, drawn.span_m]);
  const drawnShotDomain = useMemo(() => {
    const shotDomain = domain && drawnDomain(domain, surfaceM, edges, belowM);
    return (
      shotDomain && {
        outline: plotted(shotDomain.outlineM, view),
        bands: shotDomain.bandsM.map((bandM) => plotted(bandM, view)),
        absorbing: shotDomain.absorbingM?.map((lineM) => plotted(lineM, view)) ?? [],
        past: pastM.length > 0,
      }
    );
  }, [domain, surfaceM, edges, belowM, view, pastM]);
  // The mesh's lines in metres, once an answer: the view moves them whole.
  const meshPaths = useMemo(() => mesh && linePaths(mesh), [mesh]);
  // The pieces one sees of the interfaces and the shapes, those the selection shows whole chosen;
  // its lines whole, an outline closed.
  const pieces = useMemo(
    () =>
      answered
        ? [
            ...preview.interface_pieces_m.flatMap((piecesM, i) =>
              piecesM.map((pointsM) => ({ pointsM, chosen: whole.interfaces.includes(i) })),
            ),
            ...preview.shape_pieces_m.flatMap((piecesM, i) => piecesM.map((pointsM) => ({ pointsM, chosen: whole.shape === i }))),
          ]
        : [],
    [answered, preview, whole],
  );
  const wholesM = useMemo(
    () =>
      answered
        ? [
            ...whole.interfaces.map((index) => preview.drawn_interfaces_m[index]),
            ...(whole.shape === null ? [] : [[...preview.drawn_shapes_m[whole.shape], preview.drawn_shapes_m[whole.shape][0]]]),
          ]
        : [],
    [answered, preview, whole],
  );
  // The water table in the server's pieces, in the soils or under them.
  const waterTable = useMemo(
    () => drawnWaterTable(waterTableM, preview?.water_table_pieces ?? []),
    [waterTableM, preview?.water_table_pieces],
  );

  const shapeHere = cursorM ? shapeUnder(cursorM) : -1;
  const layerHere = cursorM && shapeHere < 0 ? layerUnder(cursorM) : -1;
  const partHere = shapeHere >= 0 ? drawn.shapes[shapeHere] : layerHere >= 0 ? drawn.layers[layerHere] : null;
  const grid = preview?.shear_velocity_picture;
  // The grid's Vs painted on its cells, once an answer.
  const paintGrid = useMemo(
    () =>
      grid
        ? (pixels: Uint8ClampedArray) =>
            paintValues(
              grid.shear_velocities_m_per_s,
              grid.min_shear_velocity_m_per_s,
              grid.max_shear_velocity_m_per_s,
              COLOR_MAPS.shear_velocity,
              pixels,
            )
        : null,
    [grid],
  );
  // A part's colour where the soils are shown: a soil its type's, an elastic part its Vs.
  const partFill = ({ name, material }: Part) =>
    soilColor(preview, name) ??
    (material.kind === "elastic" && grid
      ? shearVelocityColor(material.shear_velocity_m_per_s, grid.min_shear_velocity_m_per_s, grid.max_shear_velocity_m_per_s)
      : undefined);
  const drawnDraft = drag?.kind === "drawn" ? drag : null;
  // The view's tools by every plot's cursors (kit/plotBox's); the drawing's, its own.
  const cursorStyle =
    drag?.kind === "pan"
      ? MOVING_CURSOR
      : tool === "pan" || tool === "zoom" || tool === "select"
        ? TOOL_CURSORS[tool]
        : tool === "point"
          ? "copy"
          : "crosshair";
  const surfacePoints = surfaceM && plotted(surfaceM, view);

  const toolHint = hint(tool, draftM.length);
  return (
    <SectionPlot
      plot={plot}
      graticule={snap}
      spanM={drawn.span_m}
      depthM={drawn.depth_m}
      label="The section"
      cursor={cursorStyle}
      zoomBox={drag?.kind === "box" ? drag : null}
      overlay={props.meshStatus}
      past={
        grid &&
        pastM.length > 0 && (
          <PastModel
            spansM={pastM}
            drawing={drawn}
            grid={grid}
            surfaceM={surfaceM}
            empty={preview.empty !== null}
            parts={
              soilsShown && drawnInterfacesM && drawnShapesM ? { interfacesM: drawnInterfacesM, shapesM: drawnShapesM, fillOf: partFill } : null
            }
            view={view}
            sx={sx}
            sz={sz}
          />
        )
      }
      under={
        grid && (
          <>
            {preview.empty !== null &&
              (surfacePoints ? (
                <polygon
                  points={`${surfacePoints} ${sx(endM)},${sz(drawn.depth_m)} ${sx(startM)},${sz(drawn.depth_m)}`}
                  fill={EMPTY_GROUND}
                />
              ) : (
                <rect
                  x={sx(startM)}
                  y={sz(0)}
                  width={(endM - startM) * view.xPxPerM}
                  height={drawn.depth_m * view.zPxPerM}
                  fill={EMPTY_GROUND}
                />
              ))}
            <GridCells
              x={sx(grid.start_m)}
              y={sz(0)}
              width={(grid.end_m - grid.start_m) * view.xPxPerM}
              height={grid.depth_m * view.zPxPerM}
              columns={grid.shear_velocities_m_per_s[0]?.length ?? 0}
              rows={grid.shear_velocities_m_per_s.length}
              paint={paintGrid}
              className="picture"
            />
            {soilsShown && (
              <PartFills
                drawing={drawn}
                section={preview}
                view={view}
                fillOf={partFill}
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
              <polyline points={drawnShotDomain.outline} className="outline halo" />
              <polyline points={drawnShotDomain.outline} className="outline" />
              {drawnShotDomain.bands.map((points, side) => (
                <polygon key={side} points={points} className="band" fill={ABSORBING_LAYERS} />
              ))}
              {drawnShotDomain.absorbing.map((points, side) => (
                <polyline key={side} points={points} className="absorbing-edges" />
              ))}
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
        </>
      }
      pieces={pieces}
      wholesM={wholesM}
      surfaceM={surfaceM}
      waterTable={waterTable}
      chosenInterface={selection?.kind === "surface" || selection?.kind === "water_table" ? selection.kind : null}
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
          ? { low: grid.min_shear_velocity_m_per_s, high: grid.max_shear_velocity_m_per_s, label: AXES.shearVelocity, color: COLOR_MAPS.shear_velocity }
          : null
      }
      legend={
        <>
          {soilsShown && <SoilsLegend section={preview} />}
          {drawnShotDomain && <DomainLegend drawn={drawnShotDomain} />}
          {toolHint && <span className="hint">{toolHint}</span>}
        </>
      }
      readout={
        cursorM && [
          ...placeReadout(cursorM),
          ...(partHere
            ? [
                partHere.name,
                ...described(partHere.material, partHere.material.kind === "soil" ? soilName(partHere.material, props.soils) : null),
              ]
            : []),
        ]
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

/** How to draw with `tool` (`drafted` points so far), under the section at its legend's place:
 * nothing for the view's tools and the selection's (a click selects, a drag moves, as anywhere). */
function hint(tool: Tool, drafted: number): string {
  switch (tool) {
    case "pan":
    case "zoom":
    case "select":
      return "";
    case "point":
      return "Click near the selected interface to add a point.";
    case "interface":
    case "surface":
    case "water_table":
      return drafted ? "Click to add points. Enter ends, Esc cancels." : "Click along it, left to right.";
    case "outline":
      return drafted ? "Click to add points. Enter or the first point closes." : "Click around the shape's outline.";
    case "circle":
      return "Drag from the center to the edge.";
    case "ellipse":
    case "rectangle":
      return "Drag across the shape, corner to corner.";
    case "receivers":
      return "Click the surface to place a receiver. Drag to move.";
    case "shots":
      return "Click the surface to place a shot. Drag to move.";
  }
}

// What the legend names of the chosen shot's domain, by its class on the section: its lines, its
// C-PML's bands and the ground its run carries past the model.
const DOMAIN_MARKS = [
  { kind: "outline", name: "Mesh outer edge" },
  { kind: "band", name: "C-PML absorbing layers" },
  { kind: "absorbing-edges", name: "Stacey absorbing sides" },
  { kind: "past-model", name: "Edge column extended outwards" },
] as const;

/** What the chosen shot's domain as `drawn` shows (its outline always; its C-PML's bands,
 * Stacey's absorbing sides and the ground its run carries past the model where drawn), each named
 * beside a stretch of it drawn as on the section. */
function DomainLegend({ drawn }: { drawn: { bands: string[]; absorbing: string[]; past: boolean } }) {
  const shown = { outline: true, band: drawn.bands.length > 0, "absorbing-edges": drawn.absorbing.length > 0, "past-model": drawn.past };
  return DOMAIN_MARKS.filter(({ kind }) => shown[kind]).map(({ kind, name }) => (
    <span key={kind}>
      <svg className="domain-mark" aria-hidden="true">
        {kind === "band" ? (
          <rect width="100%" height="100%" className={kind} fill={ABSORBING_LAYERS} />
        ) : kind === "past-model" ? (
          <rect width="100%" height="100%" className={kind} />
        ) : (
          <line x1="0" y1="50%" x2="100%" y2="50%" className={kind} />
        )}
      </svg>
      {name}
    </span>
  ));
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
