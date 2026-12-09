// The section: the painted grid, each region's curve as the server samples it, the surface (the
// cells above it empty) and the water table, the selected region's or curve's handles, the
// receivers and shots where they stand (on the surface or under it), and the chosen shot's domain
// (where SPECFEM2D meshes it: its outline, its absorbing layers, its half-space); zoomed with the
// wheel, panned by a drag on empty ground, drawn on with the tools.

import { type CSSProperties, type PointerEvent as ReactPointerEvent, useEffect, useMemo, useRef, useState } from "react";
import { cividis } from "../components/colormaps";
import { useContainerWidth } from "../components/useContainerWidth";
import { niceTicks, tickDecimals } from "../components/useZoom";
import { vizPalette } from "../components/viz/palette";
import { num } from "../components/viz/format";
import { canvasPalette, useTheme } from "../theme";
import {
  addCurvePoint,
  addPoint,
  addReceiver,
  addRegion,
  addShot,
  draggedDepthM,
  moveBy,
  moveCurvePoint,
  movePoint,
  moveReceiver,
  moveShot,
  newCurve,
  newRegion,
  removeCurvePoint,
  removePoint,
  removeReceiver,
  removeShot,
  reshape,
  setCurve,
  snapped,
} from "./edit";
import {
  baseDepthM,
  type CurveName,
  type Drawing,
  described,
  drawnCurve,
  drawnDomain,
  type Point,
  type Preview,
  type Region,
  receiverDepthsM,
  receiverPositionsM,
  shotDepthsM,
  type ShotDomain,
  standingDepthM,
  surfaceDepthM,
} from "./model";

export type Tool =
  "select" | "point" | "layer" | "body" | "circle" | "ellipse" | "rectangle" | CurveName | "receivers" | "shots";

export type Selection =
  | { kind: "region"; index: number; point?: number }
  | { kind: "surface"; point?: number }
  | { kind: "water_table"; point?: number }
  | { kind: "receiver"; index: number }
  | { kind: "shot"; index: number }
  | null;

interface Props {
  drawing: Drawing;
  preview: Preview | null;
  picture: string | null;
  /** The chosen shot's domain (null: none known). */
  domain: ShotDomain | null;
  tool: Tool;
  snap: boolean;
  smooth: boolean;
  selection: Selection;
  fitted: number;
  onSelect(selection: Selection): void;
  onEdit(next: Drawing, step: "new" | "same"): void;
  onTool(tool: Tool): void;
}

// The plot's margins, as PAC's sections: the elevations on the left, the positions under, the
// receivers and shots on top, the colour bar on the right.
const MARGIN_LEFT_PX = 62, MARGIN_TOP_PX = 40, MARGIN_RIGHT_PX = 104, MARGIN_BOTTOM_PX = 46;
// The colour bar's width and its distance from the plot.
const BAR_WIDTH_PX = 14, BAR_GAP_PX = 14;
// How near a handle, a marker or a curve is to be picked.
const NEAR_PX = 8;
// A drag begins past this.
const DRAG_PX = 3;
// A receiver's ▽ is taken up this far above its tip, where it stands; a shot's ★ about its
// middle, where it stands.
const RECEIVER_ROW_PX = 9;
// The section's size until its frame is measured.
const BASE_WIDTH_PX = 900, BASE_HEIGHT_PX = 520;
// The ticks' spacing at least, across and down.
const TICK_ACROSS_PX = 80, TICK_DOWN_PX = 44;
// The tools that draw by clicking points, ended with Enter (a double click too).
const BY_POINTS: Tool[] = ["layer", "body", "surface", "water_table"];

/** What the plot shows: the world (m along the line and down) at its top left, and its scale
 * (px a metre) across and down. */
interface View {
  x0M: number;
  z0M: number;
  xPxPerM: number;
  zPxPerM: number;
}

type Drag =
  | { kind: "pan"; fromPx: Point; view: View }
  | { kind: "point"; index: number; point: number; fromM: Point; moved: boolean }
  | { kind: "curvePoint"; name: CurveName; point: number; fromM: Point; moved: boolean }
  | { kind: "region"; index: number; fromM: Point; start: Drawing; moved: boolean }
  | { kind: "reshape"; index: number; fromM: Point; moved: boolean }
  | { kind: "receiver" | "shot"; index: number; fromM: Point; placeM: Point; moved: boolean }
  | { kind: "shape"; tool: "circle" | "ellipse" | "rectangle"; fromM: Point; toM: Point };

/** The view filling the plot with the section, or at true scale (as much across as down) as
 * large as it fits. */
function fit(drawing: Drawing, width: number, height: number, trueScale: boolean): View {
  const [startM, endM] = drawing.shapes.span_m;
  const xPxPerM = Math.max(width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX, 60) / (endM - startM);
  const zPxPerM = Math.max(height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX, 60) / drawing.shapes.depth_m;
  const pxPerM = Math.min(xPxPerM, zPxPerM);
  return trueScale
    ? { x0M: startM, z0M: 0, xPxPerM: pxPerM, zPxPerM: pxPerM }
    : { x0M: startM, z0M: 0, xPxPerM, zPxPerM };
}

const clamp = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);

/** An axis's ticks from `from` to `to`, `count` of them about (PAC's niceTicks), each written
 * with the decimals that keep them apart (`labels`). */
function axis(from: number, to: number, count: number) {
  const values = niceTicks(from, to, Math.max(count, 1)).map((value) => (value === 0 ? 0 : value));
  const decimals = tickDecimals(values.length > 1 ? values[1] - values[0] : 1);
  return { values, label: (value: number) => (value === 0 ? 0 : value).toFixed(decimals) };
}

/** Whether `region`, drawn as `curveM`, holds the point `pointM` (as the server paints: a layer
 * down to its base, an outline even-odd). */
function holds(region: Region, curveM: Point[], pointM: Point): boolean {
  if (region.kind === "layer") return pointM[1] >= 0 && pointM[1] < baseDepthM(curveM, pointM[0]);
  let inside = false;
  for (let i = 0, j = curveM.length - 1; i < curveM.length; j = i++) {
    const [xiM, ziM] = curveM[i];
    const [xjM, zjM] = curveM[j];
    if (ziM > pointM[1] !== zjM > pointM[1] && pointM[0] < xiM + ((pointM[1] - ziM) * (xjM - xiM)) / (zjM - ziM))
      inside = !inside;
  }
  return inside;
}

interface Handle {
  atM: Point;
  role: "point" | "center" | "shape";
  point?: number;
}

const pointHandles = (pointsM: Point[]): Handle[] => pointsM.map((atM, point) => ({ atM, role: "point", point }));

function handles(region: Region): Handle[] {
  switch (region.kind) {
    case "layer":
    case "body":
      return pointHandles(region.points_m);
    case "circle":
      return [
        { atM: region.center_m, role: "center" },
        { atM: [region.center_m[0] + region.radius_m, region.center_m[1]], role: "shape" },
      ];
    case "ellipse":
    case "rectangle": {
      const [aM, bM] = region.kind === "ellipse" ? region.radii_m : [region.size_m[0] / 2, region.size_m[1] / 2];
      const turnRadians = (region.angle_degrees * Math.PI) / 180;
      const [centerXM, centerDepthM] = region.center_m;
      const cornerM: Point = [
        centerXM + aM * Math.cos(turnRadians) - bM * Math.sin(turnRadians),
        centerDepthM + aM * Math.sin(turnRadians) + bM * Math.cos(turnRadians),
      ];
      return [
        { atM: region.center_m, role: "center" },
        { atM: cornerM, role: "shape" },
      ];
    }
  }
}

export function Section(props: Props) {
  const { drawing, preview, picture, domain, tool, snap, selection } = props;
  const svg = useRef<SVGSVGElement>(null);
  const [frame, measuredWidth, measuredHeight] = useContainerWidth<HTMLDivElement>();
  const width = measuredWidth || BASE_WIDTH_PX;
  const height = measuredHeight || BASE_HEIGHT_PX;
  const [trueScale, setTrueScale] = useState(false);
  const [view, setView] = useState<View>(() => fit(drawing, width, height, false));
  const [drag, setDrag] = useState<Drag | null>(null);
  // The points drawn so far with the tool in hand: dropped with it.
  const [draft, setDraft] = useState<{ tool: Tool; pointsM: Point[] }>({ tool, pointsM: [] });
  const draftM = draft.tool === tool ? draft.pointsM : [];
  const setDraftM = (pointsM: Point[]) => setDraft({ tool, pointsM });
  const [cursorM, setCursorM] = useState<Point | null>(null);
  // The plot's colours, PAC's: its axes', and the symbols' ink and muted grey.
  const theme = useTheme();
  const { axis: axisColor } = canvasPalette(theme);
  const { ink, muted } = vizPalette(theme);

  const [startM, endM] = drawing.shapes.span_m;
  const depthM = drawing.shapes.depth_m;
  // The section's frame fitted to the plot: at first, when the frame, the plot's size or the
  // scale changes, and when asked (`fitted` counts the asks).
  const fitting = [startM, endM, depthM, width, height, trueScale, props.fitted].join(" ");
  const [fitted, setFitted] = useState(fitting);
  if (fitted !== fitting) {
    setFitted(fitting);
    setView(fit(drawing, width, height, trueScale));
  }

  const sx = (xM: number) => MARGIN_LEFT_PX + (xM - view.x0M) * view.xPxPerM;
  const sz = (depthM: number) => MARGIN_TOP_PX + (depthM - view.z0M) * view.zPxPerM;
  const worldM = (px: number, py: number): Point => [
    view.x0M + (px - MARGIN_LEFT_PX) / view.xPxPerM,
    view.z0M + (py - MARGIN_TOP_PX) / view.zPxPerM,
  ];

  // The wheel zooms around the cursor (a listener of its own: React's wheel ones are passive).
  useEffect(() => {
    const element = svg.current!;
    const zoom = (event: WheelEvent) => {
      event.preventDefault();
      const box = element.getBoundingClientRect();
      const [px, py] = [event.clientX - box.left, event.clientY - box.top];
      const factor = Math.exp(-event.deltaY * 0.0015);
      setView((now) => {
        const [xM, zM] = [now.x0M + (px - MARGIN_LEFT_PX) / now.xPxPerM, now.z0M + (py - MARGIN_TOP_PX) / now.zPxPerM];
        const [xPxPerM, zPxPerM] = [now.xPxPerM * factor, now.zPxPerM * factor];
        return { xPxPerM, zPxPerM, x0M: xM - (px - MARGIN_LEFT_PX) / xPxPerM, z0M: zM - (py - MARGIN_TOP_PX) / zPxPerM };
      });
    };
    element.addEventListener("wheel", zoom, { passive: false });
    return () => element.removeEventListener("wheel", zoom);
  }, []);

  const regions = drawing.shapes.regions;
  const curvesM = preview && preview.curves_m.length === regions.length ? preview.curves_m : null;
  // The surface and the water table as drawn (null: none; the surface is then the section's top).
  const surfaceM = drawnCurve(drawing.shapes.surface, preview?.surface_curve_m ?? null);
  const waterTableM = drawnCurve(drawing.shapes.water_table, preview?.water_table_curve_m ?? null);
  // The receivers and the shots, each its depth below the surface (its z here), and where each
  // stands: its depth below the section's top.
  const { receivers, shots } = drawing.line;
  const receiverXsM = useMemo(() => receiverPositionsM(receivers), [receivers]);
  const receiverZsM = useMemo(() => receiverDepthsM(receivers), [receivers]);
  const shotXsM = useMemo(() => shots.positions_m ?? preview?.shot_positions_m ?? [], [shots, preview]);
  const shotZsM = useMemo(() => shotDepthsM(shots, shotXsM), [shots, shotXsM]);
  const receiverStandingDepthsM = useMemo(
    () => receiverXsM.map((xM, i) => standingDepthM(surfaceM, xM, receiverZsM[i])),
    [receiverXsM, receiverZsM, surfaceM],
  );
  const shotStandingDepthsM = useMemo(
    () => shotXsM.map((xM, i) => standingDepthM(surfaceM, xM, shotZsM[i])),
    [shotXsM, shotZsM, surfaceM],
  );
  const selected = selection?.kind === "region" ? regions[selection.index] : undefined;
  const chosenCurve = selection?.kind === "surface" || selection?.kind === "water_table" ? selection.kind : null;
  const chosenShape = chosenCurve === null ? null : drawing.shapes[chosenCurve];
  // The point of the region or curve selected that is in hand.
  const chosenPoint = selection && "point" in selection ? selection.point : undefined;
  const shownHandles = selected ? handles(selected) : chosenShape ? pointHandles(chosenShape.points_m) : [];

  // Nothing is held above the surface.
  const regionAt = (pointM: Point) =>
    curvesM && pointM[1] >= surfaceDepthM(surfaceM, pointM[0])
      ? regions.findIndex((region, i) => holds(region, curvesM[i], pointM))
      : -1;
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
  const distanceToCurve = (curveM: Point[], px: number, py: number) => {
    let leastPx = Infinity;
    for (let i = 1; i < curveM.length; i++) {
      const [ax, ay, bx, by] = [sx(curveM[i - 1][0]), sz(curveM[i - 1][1]), sx(curveM[i][0]), sz(curveM[i][1])];
      const [dx, dy] = [bx - ax, by - ay];
      const along = dx || dy ? clamp(((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy), 0, 1) : 0;
      leastPx = Math.min(leastPx, Math.hypot(ax + along * dx - px, ay + along * dy - py));
    }
    return leastPx;
  };
  // The curve within reach of (px, py), the nearer of the two.
  const curveAt = (px: number, py: number): CurveName | null => {
    const [waterTablePx, surfacePx] = [
      waterTableM ? distanceToCurve(waterTableM, px, py) : Infinity,
      surfaceM ? distanceToCurve(surfaceM, px, py) : Infinity,
    ];
    return Math.min(waterTablePx, surfacePx) > NEAR_PX ? null : waterTablePx < surfacePx ? "water_table" : "surface";
  };

  const edit = (next: Drawing, step: "new" | "same") => props.onEdit(next, step);
  const place = (pointM: Point) => snapped(pointM, drawing.shapes, snap);

  const finish = (pointsM: Point[]) => {
    const keptM = pointsM.filter(
      (pointM, i) => i === 0 || pointM[0] !== pointsM[i - 1][0] || pointM[1] !== pointsM[i - 1][1],
    );
    setDraftM([]);
    if (keptM.length < (tool === "body" ? 3 : 1)) return;
    if (tool === "surface" || tool === "water_table") {
      // A curve drawn takes the place of the one drawn before.
      edit(setCurve(drawing, tool, newCurve(keptM, drawing.shapes, props.smooth)), "new");
      props.onSelect({ kind: tool });
    } else {
      const made = addRegion(
        drawing,
        newRegion(tool === "layer" ? "layer" : "body", keptM, drawing.shapes, props.smooth),
      );
      edit(made.drawing, "new");
      props.onSelect({ kind: "region", index: made.index });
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

  const down = (event: ReactPointerEvent<SVGSVGElement>) => {
    if (event.button === 1 || (event.button === 0 && event.shiftKey && !BY_POINTS.includes(tool))) {
      begin(event, { kind: "pan", fromPx: [event.clientX, event.clientY], view });
      return;
    }
    if (event.button !== 0 && event.button !== 2) return;
    const box = svg.current!.getBoundingClientRect();
    const [px, py] = [event.clientX - box.left, event.clientY - box.top];
    const atM = worldM(px, py);
    const removing = event.button === 2 || event.altKey;

    if (BY_POINTS.includes(tool)) {
      if (event.button !== 0) return;
      const placedM = place(atM);
      if (tool === "body" && draftM.length >= 3 && Math.hypot(sx(draftM[0][0]) - px, sz(draftM[0][1]) - py) <= NEAR_PX)
        finish(draftM);
      else if (event.detail >= 2) finish([...draftM, placedM]);
      else setDraftM([...draftM, placedM]);
      return;
    }
    if (tool === "circle" || tool === "ellipse" || tool === "rectangle") {
      const placedM = place(atM);
      begin(event, { kind: "shape", tool, fromM: placedM, toM: placedM });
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
        begin(event, { kind, index, fromM: atM, placeM: placeOf(kind, index), moved: false });
      } else if (!removing) {
        const xM = place(atM)[0];
        const next = kind === "receiver" ? addReceiver(drawing, xM) : addShot(drawing, xM, shotXsM, shotZsM);
        edit(next, "new");
        const placedXsM =
          kind === "receiver" ? receiverPositionsM(next.line.receivers) : (next.line.shots.positions_m ?? []);
        props.onSelect({ kind, index: placedXsM.indexOf(xM) });
      }
      return;
    }
    // select and point: a handle of the selected region or curve, a marker, a curve, a region, or
    // the ground.
    const handle = handleAt(px, py);
    if (handle && selection?.kind === "region") {
      const index = selection.index;
      if (handle.role === "point" && removing) {
        edit(removePoint(drawing, index, handle.point!), "new");
        props.onSelect({ kind: "region", index });
      } else if (handle.role === "point") {
        props.onSelect({ kind: "region", index, point: handle.point });
        begin(event, { kind: "point", index, point: handle.point!, fromM: atM, moved: false });
      } else if (handle.role === "shape") {
        begin(event, { kind: "reshape", index, fromM: atM, moved: false });
      } else {
        begin(event, { kind: "region", index, fromM: atM, start: drawing, moved: false });
      }
      return;
    }
    if (handle && chosenCurve) {
      if (removing) {
        edit(removeCurvePoint(drawing, chosenCurve, handle.point!), "new");
        props.onSelect({ kind: chosenCurve });
      } else {
        props.onSelect({ kind: chosenCurve, point: handle.point });
        begin(event, { kind: "curvePoint", name: chosenCurve, point: handle.point!, fromM: atM, moved: false });
      }
      return;
    }
    if (tool === "point" && chosenCurve && chosenShape && !removing) {
      const placedM = place(atM);
      const next = addCurvePoint(drawing, chosenCurve, placedM);
      edit(next, "new");
      const placed = next.shapes[chosenCurve]!.points_m.findIndex(([xM]) => xM === placedM[0]);
      props.onSelect({ kind: chosenCurve, point: placed });
      begin(event, { kind: "curvePoint", name: chosenCurve, point: placed, fromM: atM, moved: true });
      return;
    }
    if (tool === "point" && selected && (selected.kind === "layer" || selected.kind === "body") && !removing) {
      const index = selection!.kind === "region" ? selection!.index : 0;
      const next = addPoint(drawing, index, place(atM));
      edit(next, "new");
      const added = next.shapes.regions[index] as typeof selected;
      const point = added.points_m.findIndex((pointM, i) => pointM !== selected.points_m[i]);
      const placed = point === -1 ? added.points_m.length - 1 : point;
      props.onSelect({ kind: "region", index, point: placed });
      begin(event, { kind: "point", index, point: placed, fromM: atM, moved: true });
      return;
    }
    // A receiver or a shot, the nearer where both are in reach.
    const [receiver, shot] = [markerAt("receiver", px, py), markerAt("shot", px, py)];
    const [marked, marker] =
      shot.farPx <= receiver.farPx ? (["shot", shot] as const) : (["receiver", receiver] as const);
    if (marker.index >= 0) {
      props.onSelect({ kind: marked, index: marker.index });
      begin(event, {
        kind: marked,
        index: marker.index,
        fromM: atM,
        placeM: placeOf(marked, marker.index),
        moved: false,
      });
      return;
    }
    // A curve: selected (a drag pans, as on a region not selected).
    const curve = curveAt(px, py);
    if (curve) {
      props.onSelect({ kind: curve });
      begin(event, { kind: "pan", fromPx: [event.clientX, event.clientY], view });
      return;
    }
    // A region: the selected one is moved by a drag, another selected (the drag panning, as on
    // empty ground: the deepest layer covers the whole section).
    const index = regionAt(atM);
    if (index >= 0 && selection?.kind === "region" && selection.index === index) {
      props.onSelect({ kind: "region", index });
      begin(event, { kind: "region", index, fromM: atM, start: drawing, moved: false });
      return;
    }
    props.onSelect(index >= 0 ? { kind: "region", index } : null);
    begin(event, { kind: "pan", fromPx: [event.clientX, event.clientY], view });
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
    if (drag.kind === "shape") {
      setDrag({ ...drag, toM: place(atM) });
      return;
    }
    const far = Math.hypot((atM[0] - drag.fromM[0]) * view.xPxPerM, (atM[1] - drag.fromM[1]) * view.zPxPerM) > DRAG_PX;
    if (!drag.moved && !far) return;
    const now = drawing;
    let next: Drawing;
    switch (drag.kind) {
      case "point":
        next = movePoint(now, drag.index, drag.point, place(atM));
        break;
      case "curvePoint":
        next = moveCurvePoint(now, drag.name, drag.point, place(atM));
        break;
      case "region": {
        const [dxM, dzM] = [atM[0] - drag.fromM[0], atM[1] - drag.fromM[1]];
        next = moveBy(drag.start, drag.index, place([dxM, dzM]));
        break;
      }
      case "reshape":
        next = reshape(now, drag.index, place(atM));
        break;
      case "receiver":
      case "shot": {
        // Moved as the pointer moves: down to its depth, never above the surface (held on it
        // within reach of it).
        const [fromXM, fromDepthM] = drag.placeM;
        const xM = place([fromXM + atM[0] - drag.fromM[0], 0])[0];
        const depthM = draggedDepthM(fromDepthM, atM[1] - drag.fromM[1], NEAR_PX / view.zPxPerM, now.shapes, snap);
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
    if (drag?.kind === "shape") {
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
      const made = addRegion(drawing, newRegion(drag.tool, pointsM, drawing.shapes));
      edit(made.drawing, "new");
      props.onSelect({ kind: "region", index: made.index });
      props.onTool("select");
    }
    setDrag(null);
  };

  // What the plot draws, kept while the view and the server's answers stay.
  const drawn = useMemo(() => {
    const path = (pointsM: Point[]) =>
      pointsM
        .map(
          ([xM, depthM]) =>
            `${(MARGIN_LEFT_PX + (xM - view.x0M) * view.xPxPerM).toFixed(1)},${(MARGIN_TOP_PX + (depthM - view.z0M) * view.zPxPerM).toFixed(1)}`,
        )
        .join(" ");
    const shotDomain = domain && drawnDomain(domain, surfaceM);
    return {
      regions: curvesM?.map((curveM) => path(curveM)) ?? [],
      surface: surfaceM && path(surfaceM),
      waterTable: waterTableM && path(waterTableM),
      domain: shotDomain && {
        outline: path(shotDomain.outlineM),
        bands: shotDomain.bandsM && path(shotDomain.bandsM),
        edges: shotDomain.edgesM && path(shotDomain.edgesM),
        halfSpace: path(shotDomain.halfSpaceM),
      },
    };
  }, [curvesM, surfaceM, waterTableM, domain, view]);

  const plotWidthPx = Math.max(width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX, 0);
  const plotHeightPx = Math.max(height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX, 0);
  const leftM = view.x0M;
  const rightM = view.x0M + plotWidthPx / view.xPxPerM;
  const topM = view.z0M;
  const bottomM = view.z0M + plotHeightPx / view.zPxPerM;
  // The positions' ticks along the line, and the depths' (elevations under the section's top).
  const positionTicks = axis(leftM, rightM, plotWidthPx / TICK_ACROSS_PX);
  const depthTicks = axis(Math.max(topM, 0), bottomM, plotHeightPx / TICK_DOWN_PX);
  const exaggeration = view.zPxPerM / view.xPxPerM;
  const exaggerated = Math.abs(exaggeration - 1) > 0.05;
  const under = cursorM ? regionAt(cursorM) : -1;
  const grid = preview?.grid;
  // The water table's ▽ stands on it at the left of the plot: 16 px in from the plot's or the
  // section's edge.
  const markPx = Math.max(sx(startM), MARGIN_LEFT_PX) + 16;
  const markDepthM = waterTableM ? baseDepthM(waterTableM, view.x0M + (markPx - MARGIN_LEFT_PX) / view.xPxPerM) : 0;

  const shapeDraft = drag?.kind === "shape" ? drag : null;
  const cursorStyle =
    drag?.kind === "pan" ? "grabbing" : tool === "select" ? "default" : tool === "point" ? "copy" : "crosshair";

  // The plot's colours as the page's CSS reads them (modeling.css).
  const colors = { "--axis": axisColor, "--viz-ink": ink, "--viz-muted": muted } as CSSProperties;
  return (
    <div className="section" style={colors}>
      <div className="section-plot" ref={frame}>
        <svg
          ref={svg}
          width={width}
          height={height}
          role="application"
          aria-label="The section: draw on it with the tools"
          style={{ cursor: cursorStyle }}
          onPointerDown={down}
          onPointerMove={move}
          onPointerUp={up}
          onPointerCancel={up}
          onPointerLeave={() => setCursorM(null)}
          onContextMenu={(event) => event.preventDefault()}
        >
          <defs>
            <pattern id="modeling-empty" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <rect width="8" height="8" className="empty-ground" />
              <line x1="0" y1="0" x2="0" y2="8" className="empty-hatch" />
            </pattern>
            <pattern id="modeling-absorbing" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
              <rect width="7" height="7" className="absorbing-ground" />
              <line x1="0" y1="0" x2="0" y2="7" className="absorbing-hatch" />
            </pattern>
            <clipPath id="modeling-plot">
              <rect
                x={MARGIN_LEFT_PX}
                y={0}
                width={Math.max(width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX, 0)}
                height={height - MARGIN_BOTTOM_PX}
              />
            </clipPath>
            <clipPath id="modeling-across">
              <rect
                x={MARGIN_LEFT_PX - 30}
                y={0}
                width={Math.max(width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX + 60, 0)}
                height={height}
              />
            </clipPath>
            <clipPath id="modeling-ground">
              <rect
                x={MARGIN_LEFT_PX}
                y={MARGIN_TOP_PX}
                width={Math.max(width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX, 0)}
                height={Math.max(height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX, 0)}
              />
            </clipPath>
          </defs>

          <g clipPath="url(#modeling-ground)">
            {grid && (
              <>
                {preview.empty !== null &&
                  (drawn.surface ? (
                    <polygon
                      points={`${drawn.surface} ${sx(endM)},${sz(grid.depth_m)} ${sx(startM)},${sz(grid.depth_m)}`}
                      fill="url(#modeling-empty)"
                    />
                  ) : (
                    <rect
                      x={sx(grid.start_m)}
                      y={sz(0)}
                      width={(grid.end_m - grid.start_m) * view.xPxPerM}
                      height={grid.depth_m * view.zPxPerM}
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
            )}
            {positionTicks.values.map((xM) => (
              <line
                key={`gx${xM}`}
                x1={sx(xM)}
                x2={sx(xM)}
                y1={sz(Math.max(topM, 0))}
                y2={sz(bottomM)}
                className="graticule"
              />
            ))}
            {depthTicks.values.map((depthM) => (
              <line
                key={`gz${depthM}`}
                x1={MARGIN_LEFT_PX}
                x2={width - MARGIN_RIGHT_PX}
                y1={sz(depthM)}
                y2={sz(depthM)}
                className="graticule"
              />
            ))}
            <rect
              x={sx(startM)}
              y={sz(0)}
              width={(endM - startM) * view.xPxPerM}
              height={depthM * view.zPxPerM}
              className="frame"
            />
            {drawn.domain && (
              <g className="domain" role="img" aria-label={`Shot ${drawing.shot + 1}'s domain, as SPECFEM2D meshes it`}>
                <polygon points={drawn.domain.halfSpace} className="half-space" />
                {drawn.domain.bands && (
                  <polygon points={drawn.domain.bands} className="absorbing" fill="url(#modeling-absorbing)" />
                )}
                <polygon points={drawn.domain.outline} className="outline halo" />
                <polygon points={drawn.domain.outline} className="outline" />
                {drawn.domain.edges && <polyline points={drawn.domain.edges} className="absorbing-edges" />}
              </g>
            )}
            {drawn.regions.map((points, i) => {
              const region = regions[i];
              const closed = region.kind !== "layer";
              const chosen = selection?.kind === "region" && selection.index === i;
              const Shape = closed ? "polygon" : "polyline";
              return (
                <g key={i} className={chosen ? "curve chosen" : "curve"}>
                  <Shape points={points} className="halo" />
                  <Shape points={points} className="ink" />
                </g>
              );
            })}
            {drawn.waterTable && (
              <g className={chosenCurve === "water_table" ? "curve water-table chosen" : "curve water-table"}>
                <polyline points={drawn.waterTable} className="halo" />
                <polyline points={drawn.waterTable} className="ink" />
              </g>
            )}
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
            {shapeDraft && <ShapeDraft drag={shapeDraft} sx={sx} sz={sz} />}
          </g>

          <g clipPath="url(#modeling-plot)">
            {drawn.surface ? (
              <g className={chosenCurve === "surface" ? "curve surface-curve chosen" : "curve surface-curve"}>
                <polyline points={drawn.surface} className="halo" />
                <polyline points={drawn.surface} className="ink" />
              </g>
            ) : (
              <line x1={MARGIN_LEFT_PX} x2={width - MARGIN_RIGHT_PX} y1={sz(0)} y2={sz(0)} className="surface" />
            )}
            {waterTableM && (
              <path
                d={`M${markPx - 6},${sz(markDepthM) - 11} h12 l-6,10 z`}
                className={chosenCurve === "water_table" ? "water-mark chosen" : "water-mark"}
              />
            )}
            {receiverXsM.map((xM, i) => {
              const chosen = selection?.kind === "receiver" && selection.index === i;
              const [cx, cy] = [sx(xM), sz(receiverStandingDepthsM[i])];
              const half = chosen ? 6.5 : 4.5;
              return (
                <path
                  key={`r${i}`}
                  d={`M${cx - half},${cy - RECEIVER_ROW_PX - half + 1} L${cx + half},${cy - RECEIVER_ROW_PX - half + 1} L${cx},${cy - 1} Z`}
                  className={chosen ? "receiver chosen" : "receiver"}
                />
              );
            })}
            {shotXsM.map((xM, i) => {
              const chosen = selection?.kind === "shot" && selection.index === i;
              return <Star key={`s${i}`} cx={sx(xM)} cy={sz(shotStandingDepthsM[i])} chosen={chosen} />;
            })}
          </g>
          <rect
            x={MARGIN_LEFT_PX + 0.5}
            y={MARGIN_TOP_PX + 0.5}
            width={Math.max(width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX - 1, 0)}
            height={Math.max(height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX - 1, 0)}
            className="plot-frame"
          />
          <g clipPath="url(#modeling-across)">
            {positionTicks.values.map((xM) => (
              <g key={`tx${xM}`}>
                <line
                  x1={sx(xM)}
                  x2={sx(xM)}
                  y1={height - MARGIN_BOTTOM_PX}
                  y2={height - MARGIN_BOTTOM_PX + 4}
                  className="tick-mark"
                />
                <text x={sx(xM)} y={height - MARGIN_BOTTOM_PX + 18} className="tick" textAnchor="middle">
                  {positionTicks.label(xM)}
                </text>
              </g>
            ))}
          </g>
          {depthTicks.values.map((depthM) => (
            <g key={`tz${depthM}`}>
              <line x1={MARGIN_LEFT_PX - 4} x2={MARGIN_LEFT_PX} y1={sz(depthM)} y2={sz(depthM)} className="tick-mark" />
              <text x={MARGIN_LEFT_PX - 7} y={sz(depthM) + 4} className="tick" textAnchor="end">
                {depthTicks.label(-depthM)}
              </text>
            </g>
          ))}
          <text
            x={MARGIN_LEFT_PX + (width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX) / 2}
            y={height - 8}
            className="axis"
            textAnchor="middle"
          >
            Position (m)
          </text>
          <text
            transform={`translate(16 ${MARGIN_TOP_PX + (height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX) / 2}) rotate(-90)`}
            className="axis"
            textAnchor="middle"
          >
            Elevation (m)
          </text>
          {grid && grid.min_shear_velocity_m_per_s !== null && grid.max_shear_velocity_m_per_s !== null && (
            <ColourBar
              x={width - MARGIN_RIGHT_PX + BAR_GAP_PX}
              top={MARGIN_TOP_PX}
              bottom={height - MARGIN_BOTTOM_PX}
              lowMPerS={grid.min_shear_velocity_m_per_s}
              highMPerS={grid.max_shear_velocity_m_per_s}
              right={width}
            />
          )}
        </svg>
      </div>
      <div className="foot">
        <div className="readout" aria-live="off">
          {cursorM ? (
            <>
              <span>
                Position {num(cursorM[0], 4)} m; elevation {num(-cursorM[1], 4)} m
              </span>
              {under >= 0 && (
                <span>
                  {regions[under].name}, {described(regions[under].material)}
                </span>
              )}
            </>
          ) : (
            <span>{hint(tool, draftM.length)}</span>
          )}
        </div>
        <div className="scale">
          <span>{exaggerated ? `Vertical exaggeration ${exaggeration.toFixed(1)}×` : "True scale"}</span>
          {(exaggerated || trueScale) && (
            <button type="button" className="ghost" onClick={() => setTrueScale(!trueScale)}>
              {trueScale ? "Fill the view" : "Show at true scale"}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

function hint(tool: Tool, drafted: number): string {
  switch (tool) {
    case "select":
      return "Click a region to select it, then drag it to move it. Drag elsewhere to pan, scroll to zoom.";
    case "point":
      return "Click near the selected layer, outline or curve to add a point. Right-click a point to remove it.";
    case "layer":
      return drafted
        ? "Click to add points; Enter or double-click ends the layer, Esc drops it."
        : "Click along the interface, left to right.";
    case "body":
      return drafted
        ? "Click to add points; click the first one or press Enter to close the outline."
        : "Click around the body's outline.";
    case "surface":
      return drafted
        ? "Click to add points; Enter or double-click ends the surface, Esc drops it."
        : "Click along the ground's top, left to right. The surface drawn is replaced.";
    case "water_table":
      return drafted
        ? "Click to add points; Enter or double-click ends the water table, Esc drops it."
        : "Click along the water table, left to right. The one drawn is replaced.";
    case "circle":
      return "Drag from the centre to the edge.";
    case "ellipse":
    case "rectangle":
      return "Drag across the shape, corner to corner.";
    case "receivers":
      return "Click on the line to place a receiver, drag one to move it (down: underground), right-click to remove it.";
    case "shots":
      return "Click on the line to place a shot, drag one to move it (down: underground), right-click to remove it.";
  }
}

/** The Vs key, as PAC's colour bar: cividis from the least Vs (bottom) to the most (top), four
 * ticks, "Vs (m/s)" turned beside it. */
function ColourBar(props: {
  x: number;
  top: number;
  bottom: number;
  lowMPerS: number;
  highMPerS: number;
  right: number;
}) {
  const { x, top, bottom, lowMPerS, highMPerS, right } = props;
  const at = (shearVelocityMPerS: number) =>
    bottom - ((shearVelocityMPerS - lowMPerS) / (highMPerS - lowMPerS || 1)) * (bottom - top);
  const key = highMPerS > lowMPerS ? axis(lowMPerS, highMPerS, 4) : { values: [lowMPerS], label: num };
  return (
    <g className="colour-bar">
      <defs>
        <linearGradient id="modeling-vs-key" x1="0" y1="1" x2="0" y2="0">
          {Array.from({ length: 11 }, (_, i) => (
            <stop key={i} offset={i / 10} stopColor={`rgb(${cividis(i / 10).join(" ")})`} />
          ))}
        </linearGradient>
      </defs>
      <rect x={x} y={top} width={BAR_WIDTH_PX} height={Math.max(bottom - top, 0)} fill="url(#modeling-vs-key)" className="key" />
      {key.values.map((vsMPerS) => (
        <g key={vsMPerS}>
          <line x1={x + BAR_WIDTH_PX} x2={x + BAR_WIDTH_PX + 4} y1={at(vsMPerS)} y2={at(vsMPerS)} className="tick-mark" />
          <text x={x + BAR_WIDTH_PX + 7} y={at(vsMPerS) + 4} className="tick">
            {key.label(vsMPerS)}
          </text>
        </g>
      ))}
      <text
        transform={`translate(${right - 12} ${(top + bottom) / 2}) rotate(-90)`}
        className="axis"
        textAnchor="middle"
      >
        Vs (m/s)
      </text>
    </g>
  );
}

function Star({ cx, cy, chosen }: { cx: number; cy: number; chosen: boolean }) {
  const points = Array.from({ length: 10 }, (_, i) => {
    const r = (i % 2 ? 3.2 : 7) * (chosen ? 1.3 : 1);
    const turn = (Math.PI * i) / 5 - Math.PI / 2;
    return `${(cx + r * Math.cos(turn)).toFixed(1)},${(cy + r * Math.sin(turn)).toFixed(1)}`;
  }).join(" ");
  return <polygon points={points} className={chosen ? "shot chosen" : "shot"} />;
}

function ShapeDraft({
  drag,
  sx,
  sz,
}: {
  drag: Extract<Drag, { kind: "shape" }>;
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
