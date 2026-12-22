// The section: the painted grid in the model's frame, the property its view shows (the
// preview's: Vs, Vp or the density), or a soil drawing's parts filled over its Vs (PartFills: a
// soil its type's colour, an elastic part its Vs; the soils' legend under it), the value under the
// pointer read; past the frame only the ground the chosen shot's run computes there, faded, in
// the view's colours (PastModel); the
// interfaces and the shapes in the pieces one sees of them (sigpipe's), the surface and the water
// table, the selected interface's or shape's handles, the receivers and shots where they stand (on
// the surface or under it), and the chosen shot's domain whole (its outline, its C-PML's layers
// grey or Stacey's absorbing edges, each named in the legend) and its mesh over it; zoomed with the
// wheel or a box, panned with the hand or a drag on the ground, drawn on with the tools. On a touch
// screen a finger taps to add, place or select, drags what it presses, holds to remove, and
// scrolls the page from elsewhere; two pinch the view; the draft's keys are buttons.

import { type PointerEvent as ReactPointerEvent, type ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { SLOP_PX } from "../kit/fingers";
import { useTouchScreen } from "../kit/media";
import { MOVING_CURSOR, TOOL_CURSORS } from "../kit/plotBox";
import { paintValues } from "./colors";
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
  domainMarksShown,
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
import { DomainLegend } from "./DomainLegend";
import { SectionPlot } from "./SectionPlot";
import { PartFills, SoilsLegend } from "./PartFills";
import { PastModel } from "./PastModel";
import { elasticColor, pictured, picturedProperty, type Shown, shownReadout } from "./shown";
import {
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
  SchemaDrawingAndProfile as DrawingAndProfile,
  SchemaMeshLines as MeshLines,
  SchemaPreview as Preview,
  SchemaShotDomain as ShotDomain,
  SchemaSoilChoice as SoilChoice,
} from "../schema";
import { samePosition } from "../kit/numbers";

export type Tool = "zoom" | "select" | "point" | "interface" | ShapeKind | InterfaceName | "receivers" | "shots";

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
  drawing: DrawingAndProfile;
  /** The soil types, by sigpipe's names (null: not answered yet). */
  soils: readonly SoilChoice[] | null;
  /** The server's answer for the drawing in a view (its latest; null: none yet). */
  preview: Preview | null;
  /** The view chosen: its soils filled at once, as the drawing is edited; its picture the
   * preview's, until it answers for the view. */
  view: Shown;
  /** The chosen shot's domain (null: none known). */
  domain: ShotDomain | null;
  /** The chosen shot's mesh, where shown and answered. */
  mesh: MeshLines | null;
  /** Over the section, at its top: how its mesh is coming (being made, refused and why). */
  meshStatus?: ReactNode;
  /** The shots (from 0) a current Check fails in: drawn red. */
  failingShots?: ReadonlySet<number>;
  tool: Tool;
  /** What is placed lands on the grid's lines (sectionGrid's). */
  snap: boolean;
  smooth: boolean;
  selection: Selection;
  fitted: number;
  onSelect(selection: Selection): void;
  onEdit(next: DrawingAndProfile, step: "new" | "same"): void;
  onTool(tool: Tool): void;
}

// How near a handle, a marker or an interface is to be picked: a receiver's ▽ above its tip (the
// plot's RECEIVER_ROW_PX), a shot's ★ about its middle, where each stands; by a finger (a touch
// screen's), the nearest within its own reach, half a finger's 40 px pad.
const NEAR_PX = 8;
const FINGER_NEAR_PX = 20;
// The tools that draw by clicking points, ended with Enter (a double click too).
const BY_POINTS: Tool[] = ["interface", "outline", "surface", "water_table"];
// The tools that draw wherever a finger lands: the page never scrolls under them.
const DRAWN_ANYWHERE: Tool[] = ["zoom", "circle", "ellipse", "rectangle"];

type Drag =
  | { kind: "pan"; fromPx: Point; view: View }
  | { kind: "box"; fromPx: Point; toPx: Point }
  | { kind: "interfacePoint"; at: InterfaceAt; point: number; fromM: Point; moved: boolean }
  | { kind: "interface"; at: InterfaceAt; fromM: Point; start: DrawingAndProfile; moved: boolean }
  | { kind: "outlinePoint"; index: number; point: number; fromM: Point; moved: boolean }
  | { kind: "shape"; index: number; fromM: Point; start: DrawingAndProfile; moved: boolean }
  | { kind: "reshape"; index: number; fromM: Point; moved: boolean }
  | { kind: "receiver" | "shot"; index: number; fromM: Point; fromXM: number; moved: boolean }
  | { kind: "drawn"; tool: "circle" | "ellipse" | "rectangle"; fromM: Point; toM: Point };

// What a press does (Section's pressAt): grab what a drag then moves (selected as it is taken), or
// tap: add, place or select, then (a mouse's) drag what it added or the view.
type Press = { grab: () => Drag } | { tap: (double: boolean) => Drag | "pan" | null };

// What presses: a finger on a touch screen, else the mouse (a touch laptop's finger as main's mouse).
type By = "mouse" | "finger";
// How far a pointer moves before it drags what it pressed: a finger farther (its touch's slop).
const reachPx = (by: By) => (by === "finger" ? SLOP_PX : DRAG_PX);
const nearPx = (by: By) => (by === "finger" ? FINGER_NEAR_PX : NEAR_PX);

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
  // along the profile, and its depth below the section's top there.
  const { receivers, shots } = drawing.profile;
  const receiverXsM = useMemo(() => receiverPositionsM(receivers), [receivers]);
  const shotXsM = useMemo(() => shots.positions_m ?? preview?.shot_positions_m ?? [], [shots, preview]);
  // The first view takes in every receiver and shot; zoomed out, the chosen shot's whole domain
  // too, its absorbing layers around the model and its bottom.
  const takenM = takenSpanM(drawn.span_m, [...receiverXsM, ...shotXsM]);
  const widest = widestM(takenM, drawn.depth_m, domain);
  // A finger presses as the mouse does, what it grabs held from the page's scroll; the others scroll
  // it, but where the tool draws anywhere. Held still, it removes as a right click.
  const plot = useSectionView(drawn.span_m, drawn.depth_m, {
    fitted: props.fitted,
    takenM,
    widest,
    touch: {
      grabs: ([px, py]) => "grab" in (pressAt(px, py, "finger") ?? {}),
      everywhere: DRAWN_ANYWHERE.includes(tool),
      onHold: ([px, py]) => {
        tapped.current = null;
        if (removeAt(px, py, "finger")) setDrag(null);
      },
    },
  });
  const { svg, view, setView, sx, sz, worldM } = plot;
  const [drag, setDrag] = useState<Drag | null>(null);
  // The points drawn so far with the tool in hand: dropped with it.
  const [draft, setDraft] = useState<{ tool: Tool; pointsM: Point[] }>({ tool, pointsM: [] });
  const draftM = draft.tool === tool ? draft.pointsM : [];
  const setDraftM = (pointsM: Point[]) => setDraft({ tool, pointsM });
  const [cursorM, setCursorM] = useState<Point | null>(null);
  // A finger's tap, from its press (px of the svg) until it lifts there: a move past its slop, the
  // browser's scroll, a second finger or a hold drops it.
  const tapped = useRef<{ pointerId: number; atPx: Point } | null>(null);
  const touchScreen = useTouchScreen();
  const [startM, endM] = drawn.span_m;

  // The interfaces as the server answers them for this drawing (null until it does).
  const answered = preview && preview.drawn_interfaces_m.length === drawn.interfaces.length && preview.drawn_shapes_m.length === drawn.shapes.length;
  const drawnInterfacesM = answered ? preview.drawn_interfaces_m : null;
  const drawnShapesM = answered ? preview.drawn_shapes_m : null;
  // A soil drawing's parts filled, each soil its type's colour, once the server has named them for
  // this drawing, in its soils' view (their picture's too, until the view asked comes in its place).
  const soilsShown = answered && hasSoil(drawn) && (props.view === "soils" || preview.shown === "soils");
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
  const markerAt = (kind: "receiver" | "shot", px: number, py: number, by: By) => {
    const [xsM, standingDepthsM, rowPx] =
      kind === "receiver" ? [receiverXsM, receiverStandingDepthsM, RECEIVER_ROW_PX] : [shotXsM, shotStandingDepthsM, 0];
    let [found, leastPx] = [-1, Infinity];
    xsM.forEach((xM, i) => {
      const [acrossPx, downPx] = [px - sx(xM), py - (sz(standingDepthsM[i]) - rowPx)];
      const farPx = Math.hypot(acrossPx, downPx);
      if (Math.abs(acrossPx) <= nearPx(by) && Math.abs(downPx) <= nearPx(by) + 4 && farPx < leastPx) [found, leastPx] = [i, farPx];
    });
    return { index: found, farPx: leastPx };
  };
  // Where receiver or shot `index` stands along the profile (m).
  const xOf = (kind: "receiver" | "shot", index: number) => (kind === "receiver" ? receiverXsM : shotXsM)[index];
  // The handle pressed: the mouse's first within its reach (main's), a finger's the nearest within its own.
  const handleAt = (px: number, py: number, by: By) => {
    const farPx = ({ atM }: Handle) => Math.hypot(sx(atM[0]) - px, sz(atM[1]) - py);
    if (by === "mouse") return shownHandles.find((handle) => farPx(handle) <= NEAR_PX);
    const nearest = shownHandles.reduce<Handle | undefined>((best, handle) => (best && farPx(best) <= farPx(handle) ? best : handle), undefined);
    return nearest && farPx(nearest) <= FINGER_NEAR_PX ? nearest : undefined;
  };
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
  const interfaceAt = (px: number, py: number, by: By): InterfaceAt | null => {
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
    return farPx <= nearPx(by) ? found : null;
  };
  const selectionOf = (at: InterfaceAt): Selection => (at.kind === "interface" ? { kind: "interface", index: at.index } : { kind: at.kind });
  const sameInterface = (a: InterfaceAt | null, b: InterfaceAt) =>
    a !== null && a.kind === b.kind && (a.kind !== "interface" || (b.kind === "interface" && a.index === b.index));

  const edit = (next: DrawingAndProfile, step: "new" | "same") => props.onEdit(next, step);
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

  // The draft's keys, before the page's; a field's own (its text, its Enter) left to it.
  useEffect(() => {
    if (!draftM.length) return;
    const key = (event: KeyboardEvent) => {
      if ((event.target as HTMLElement).closest("input, textarea, select, [contenteditable]")) return;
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
  // On a touch screen, the draft's keys as buttons, over the axis under the section.
  const draftSteps = touchScreen && draftM.length > 0 && (
    <div className="draft-steps" role="group" aria-label="The points drawn">
      <button type="button" className="secondary" onClick={() => finish(draftM)}>
        Done
      </button>
      <button type="button" className="secondary" onClick={() => setDraftM(draftM.slice(0, -1))}>
        Undo point
      </button>
      <button type="button" className="secondary" onClick={() => setDraftM([])}>
        Cancel
      </button>
    </div>
  );

  const pan = (event: ReactPointerEvent<SVGSVGElement>) =>
    begin(event, { kind: "pan", fromPx: [event.clientX, event.clientY], view });

  // What a right click or an Alt click removes at (px, py), and whether it did: a receiver or a
  // shot (their tools), a point of the selected shape's outline or of the chosen interface (the
  // pointer, Add points).
  const removeAt = (px: number, py: number, by: By): boolean => {
    if (tool === "receivers" || tool === "shots") {
      const kind = tool === "receivers" ? "receiver" : "shot";
      const { index } = markerAt(kind, px, py, by);
      if (index < 0) return false;
      edit(kind === "receiver" ? removeReceiver(drawing, index) : removeShot(drawing, index, shotXsM), "new");
      props.onSelect(null);
      return true;
    }
    if (tool !== "select" && tool !== "point") return false;
    const handle = handleAt(px, py, by);
    if (!handle) return false;
    if (selection?.kind === "shape") {
      if (handle.role !== "point") return false;
      edit(removeOutlinePoint(drawing, selection.index, handle.point!), "new");
      props.onSelect({ kind: "shape", index: selection.index });
      return true;
    }
    if (!chosenInterfaceAt) return false;
    edit(removeInterfacePoint(drawing, chosenInterfaceAt, handle.point!), "new");
    props.onSelect(selectionOf(chosenInterfaceAt));
    return true;
  };

  // Where a pointer event is on the svg (px).
  const svgPx = (event: ReactPointerEvent<SVGSVGElement>): Point => {
    const box = svg.current!.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  };

  // A receiver or a shot taken by a press: selected, a shot chosen too; dragged along the surface.
  const grabMarker = (kind: "receiver" | "shot", index: number, atM: Point): Drag => {
    props.onSelect({ kind, index });
    if (kind === "shot") choose(index);
    return { kind, index, fromM: atM, fromXM: xOf(kind, index), moved: false };
  };

  // What a press at (px, py) does, the tool's way (null: nothing); `removing`, an Alt press, adds
  // nothing. Asked again where a finger lands: what it would grab.
  const pressAt = (px: number, py: number, by: By, removing = false): Press | null => {
    const atM = worldM(px, py);
    if (tool === "zoom") return { grab: () => ({ kind: "box", fromPx: [px, py], toPx: [px, py] }) };
    if (BY_POINTS.includes(tool))
      return {
        tap: (double) => {
          const placedM = place(atM);
          if (tool === "outline" && draftM.length >= 3 && Math.hypot(sx(draftM[0][0]) - px, sz(draftM[0][1]) - py) <= nearPx(by))
            finish(draftM);
          else if (double) finish([...draftM, placedM]);
          else setDraftM([...draftM, placedM]);
          return null;
        },
      };
    if (tool === "circle" || tool === "ellipse" || tool === "rectangle") {
      const placedM = place(atM);
      return { grab: () => ({ kind: "drawn", tool, fromM: placedM, toM: placedM }) };
    }
    if (tool === "receivers" || tool === "shots") {
      const kind = tool === "receivers" ? "receiver" : "shot";
      const { index } = markerAt(kind, px, py, by);
      if (index >= 0) return { grab: () => grabMarker(kind, index, atM) };
      if (removing) return null;
      return {
        tap: () => {
          const xM = place(atM)[0];
          const next = kind === "receiver" ? addReceiver(drawing, xM) : addShot(drawing, xM, shotXsM);
          edit(next, "new");
          const placedXsM =
            kind === "receiver" ? receiverPositionsM(next.profile.receivers) : (next.profile.shots.positions_m ?? []);
          props.onSelect({ kind, index: placedXsM.findIndex((placedM) => samePosition(placedM, xM)) });
          return null;
        },
      };
    }
    // select and point: a handle of the selected shape or interface, a marker, an interface, a shape, a
    // layer, or the ground.
    const handle = handleAt(px, py, by);
    if (handle && selection?.kind === "shape") {
      const index = selection.index;
      return {
        grab: () => {
          if (handle.role === "point") {
            props.onSelect({ kind: "shape", index, point: handle.point });
            return { kind: "outlinePoint", index, point: handle.point!, fromM: atM, moved: false };
          }
          return handle.role === "shape"
            ? { kind: "reshape", index, fromM: atM, moved: false }
            : { kind: "shape", index, fromM: atM, start: drawing, moved: false };
        },
      };
    }
    if (handle && chosenInterfaceAt)
      return {
        grab: () => {
          props.onSelect({ ...selectionOf(chosenInterfaceAt), point: handle.point } as Selection);
          return { kind: "interfacePoint", at: chosenInterfaceAt, point: handle.point!, fromM: atM, moved: false };
        },
      };
    if (tool === "point" && chosenInterfaceAt && chosenInterface && !removing)
      return {
        tap: () => {
          const placedM = place(atM);
          const next = addInterfacePoint(drawing, chosenInterfaceAt, placedM);
          edit(next, "new");
          const nextInterface =
            chosenInterfaceAt.kind === "interface" ? next.drawing.interfaces[chosenInterfaceAt.index] : next.drawing[chosenInterfaceAt.kind];
          const placed = nextInterface?.points_m.findIndex(([xM]) => samePosition(xM, placedM[0])) ?? -1;
          if (placed < 0) return null;
          props.onSelect({ ...selectionOf(chosenInterfaceAt), point: placed } as Selection);
          return { kind: "interfacePoint", at: chosenInterfaceAt, point: placed, fromM: atM, moved: true };
        },
      };
    if (tool === "point" && selectedShape?.kind === "outline" && !removing)
      return {
        tap: () => {
          const index = selection!.kind === "shape" ? selection!.index : 0;
          const next = addOutlinePoint(drawing, index, place(atM));
          edit(next, "new");
          const added = next.drawing.shapes[index] as typeof selectedShape;
          const point = added.points_m.findIndex((pointM, i) => pointM !== selectedShape.points_m[i]);
          const placed = point === -1 ? added.points_m.length - 1 : point;
          props.onSelect({ kind: "shape", index, point: placed });
          return { kind: "outlinePoint", index, point: placed, fromM: atM, moved: true };
        },
      };
    // A receiver or a shot, the nearer where both are in reach: a shot pressed chosen too.
    const [receiver, shot] = [markerAt("receiver", px, py, by), markerAt("shot", px, py, by)];
    const [marked, marker] =
      shot.farPx <= receiver.farPx ? (["shot", shot] as const) : (["receiver", receiver] as const);
    if (marker.index >= 0) return { grab: () => grabMarker(marked, marker.index, atM) };
    // An interface: the selected one is moved whole by a drag, another selected (a mouse's drag
    // panning).
    const near = interfaceAt(px, py, by);
    if (near && sameInterface(chosenInterfaceAt, near))
      return {
        grab: () => {
          props.onSelect(selectionOf(near));
          return { kind: "interface", at: near, fromM: atM, start: drawing, moved: false };
        },
      };
    if (near)
      return {
        tap: () => {
          props.onSelect(selectionOf(near));
          return "pan";
        },
      };
    // A shape: the selected one is moved by a drag, another selected (a mouse's drag panning); else a
    // layer marked, its row shown, as on empty ground.
    const shapeIndex = shapeUnder(atM);
    if (shapeIndex >= 0 && selection?.kind === "shape" && selection.index === shapeIndex)
      return {
        grab: () => {
          props.onSelect({ kind: "shape", index: shapeIndex });
          return { kind: "shape", index: shapeIndex, fromM: atM, start: drawing, moved: false };
        },
      };
    const layer = shapeIndex >= 0 ? -1 : layerUnder(atM);
    return {
      tap: () => {
        props.onSelect(shapeIndex >= 0 ? { kind: "shape", index: shapeIndex } : layer >= 0 ? { kind: "layer", index: layer } : null);
        return "pan";
      },
    };
  };

  const pressedBy = (event: ReactPointerEvent): By => (touchScreen && event.pointerType === "touch" ? "finger" : "mouse");

  const down = (event: ReactPointerEvent<SVGSVGElement>) => {
    // A finger grabs at once, taps as it lifts; a second one (a pinch) drops what the first began.
    if (pressedBy(event) === "finger") {
      tapped.current = null;
      if (!event.isPrimary) {
        setDrag(null);
        return;
      }
      const [px, py] = svgPx(event);
      setCursorM(worldM(px, py));
      const press = pressAt(px, py, "finger");
      if (press && "grab" in press) begin(event, press.grab());
      else if (press) tapped.current = { pointerId: event.pointerId, atPx: [px, py] };
      return;
    }
    if (event.button === 1 || (event.button === 0 && event.shiftKey && !BY_POINTS.includes(tool))) {
      pan(event);
      return;
    }
    if (event.button !== 0 && event.button !== 2) return;
    const [px, py] = svgPx(event);
    if (event.button === 2) {
      removeAt(px, py, "mouse");
      return;
    }
    // An Alt click removes as a right click does, and adds nothing.
    const removing = event.altKey;
    if (removing && removeAt(px, py, "mouse")) return;
    const press = pressAt(px, py, "mouse", removing);
    if (!press) return;
    if ("grab" in press) {
      begin(event, press.grab());
      return;
    }
    const then = press.tap(event.detail >= 2);
    if (then === "pan") pan(event);
    else if (then) begin(event, then);
  };

  const begin = (event: ReactPointerEvent<SVGSVGElement>, started: Drag) => {
    svg.current!.setPointerCapture(event.pointerId);
    setDrag(started);
  };

  const move = (event: ReactPointerEvent<SVGSVGElement>) => {
    const [px, py] = svgPx(event);
    const atM = worldM(px, py);
    setCursorM(atM);
    const tap = tapped.current;
    if (tap?.pointerId === event.pointerId && Math.hypot(px - tap.atPx[0], py - tap.atPx[1]) > SLOP_PX) tapped.current = null;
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
    const far = Math.hypot((atM[0] - drag.fromM[0]) * view.xPxPerM, (atM[1] - drag.fromM[1]) * view.zPxPerM) > reachPx(pressedBy(event));
    if (!drag.moved && !far) return;
    const now = drawing;
    const byM = place([atM[0] - drag.fromM[0], atM[1] - drag.fromM[1]]);
    let next: DrawingAndProfile;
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

  const up = (event: ReactPointerEvent<SVGSVGElement>) => {
    // A finger's tap: what a press there does, as it lifts (a grab it would make left be).
    const tap = tapped.current;
    if (tap?.pointerId === event.pointerId) {
      tapped.current = null;
      const press = pressAt(...tap.atPx, "finger");
      if (press && "tap" in press) press.tap(false);
      return;
    }
    if (drag?.kind === "drawn") {
      const [fromM, toM] = [drag.fromM, drag.toM];
      const tiny = Math.hypot((toM[0] - fromM[0]) * view.xPxPerM, (toM[1] - fromM[1]) * view.zPxPerM) <= reachPx(pressedBy(event));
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

  // The domain as the view draws it, kept while the view and the server's answers stay; where its
  // run computes the ground past the model.
  const edges = drawing.profile.specfem2d.absorbing_boundary;
  const pastM = useMemo(() => domain && pastModelM(domain, drawn.span_m, drawn.depth_m), [domain, drawn.span_m, drawn.depth_m]);
  const drawnShotDomain = useMemo(() => {
    const shotDomain = domain && drawnDomain(domain, surfaceM, edges);
    return (
      shotDomain && {
        outline: plotted(shotDomain.outlineM, view),
        bands: shotDomain.bandsM.map((bandM) => plotted(bandM, view)),
        absorbing: shotDomain.absorbingM && plotted(shotDomain.absorbingM, view),
        past: pastM !== null && (pastM.sidesM.length > 0 || pastM.belowM !== null),
      }
    );
  }, [domain, surfaceM, edges, view, pastM]);
  // What the legend names of the domain: what the view holds of it (the fitted view, the model
  // alone, none of it).
  const shownMarks = domain
    ? domainMarksShown(domain, edges, pastM, drawn.depth_m, plot.shownM)
    : { outline: false, band: false, absorbingEdges: false, past: false };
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
  // The property the preview pictures, the soils' view its Vs (none in the soils' cells), painted
  // on its cells once an answer.
  const property = picturedProperty(preview);
  const shown = useMemo(() => preview && pictured(preview, property), [preview, property]);
  const [least, greatest] = [shown?.bar?.low ?? null, shown?.bar?.high ?? null];
  const paintGrid = useMemo(
    () => (shown ? (pixels: Uint8ClampedArray) => paintValues(shown.values, least, greatest, shown.color, pixels) : null),
    [shown, least, greatest],
  );
  // A part's colour: in the soils' view, a soil its type's; an elastic part its value of the
  // property shown (a soil's, which varies within it, is the picture's).
  const partFill = ({ name, material }: Part) =>
    (soilsShown ? soilColor(preview, name) : null) ?? (material.kind === "elastic" && shown ? elasticColor(material, property, shown) : undefined);
  const drawnDraft = drag?.kind === "drawn" ? drag : null;
  // The view's tools by every plot's cursors (kit/plotBox's); the drawing's, its own.
  const cursorStyle =
    drag?.kind === "pan"
      ? MOVING_CURSOR
      : tool === "zoom" || tool === "select"
        ? TOOL_CURSORS[tool]
        : tool === "point"
          ? "copy"
          : "crosshair";
  const surfacePoints = surfaceM && plotted(surfaceM, view);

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
      foot={draftSteps}
      past={
        preview &&
        shown &&
        drawnShotDomain?.past &&
        pastM && (
          <PastModel
            pastM={pastM}
            drawing={drawn}
            shown={shown}
            surfaceM={surfaceM}
            empty={preview.empty !== null}
            fillOf={partFill}
            parts={soilsShown && drawnInterfacesM && drawnShapesM ? { interfacesM: drawnInterfacesM, shapesM: drawnShapesM } : null}
            view={view}
            sx={sx}
            sz={sz}
          />
        )
      }
      under={
        preview &&
        shown && (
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
              x={sx(shown.picture.start_m)}
              y={sz(0)}
              width={(shown.picture.end_m - shown.picture.start_m) * view.xPxPerM}
              height={shown.picture.depth_m * view.zPxPerM}
              columns={shown.values[0]?.length ?? 0}
              rows={shown.values.length}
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
          {/* The domain under its mesh: the mesh's lines over the C-PML's hatch. */}
          {drawnShotDomain && (
            <g className="domain" role="img" aria-label={`Shot ${drawing.shot + 1}'s domain, as SPECFEM2D meshes it`}>
              {drawnShotDomain.bands.map((points, side) => (
                <polygon key={side} points={points} className="band" />
              ))}
              <polyline points={drawnShotDomain.outline} className="outline halo" />
              <polyline points={drawnShotDomain.outline} className="outline" />
              {drawnShotDomain.absorbing && <polyline points={drawnShotDomain.absorbing} className="absorbing-edges" />}
            </g>
          )}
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
        failing: props.failingShots?.has(i),
      }))}
      bar={shown?.bar ?? null}
      legend={
        <>
          {soilsShown && <SoilsLegend section={preview} />}
          {drawnShotDomain && (
            <DomainLegend {...shownMarks} pastModel={shownMarks.past} />
          )}
        </>
      }
      readout={
        cursorM && [
          ...placeReadout(cursorM),
          ...(partHere
            ? [
                partHere.name,
                ...(partHere.material.kind === "soil" ? described(partHere.material, soilName(partHere.material, props.soils)) : []),
              ]
            : []),
          ...shownReadout(shown, cursorM),
        ]
      }
      handlers={{
        onPointerDown: down,
        onPointerMove: move,
        onPointerUp: up,
        // A drag the browser took back (a scroll) makes nothing (a shape, a zoom); its moves stay.
        onPointerCancel: () => {
          tapped.current = null;
          setDrag(null);
        },
        // A finger's reading kept as it lifts, until a tap elsewhere (the browser's mouse leaving).
        onPointerLeave: (event) => {
          if (pressedBy(event) === "mouse") setCursorM(null);
        },
        onMouseLeave: () => setCursorM(null),
      }}
    />
  );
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
