// The section: the painted grid, each region's curve as the server samples it, the surface (the
// cells above it empty) and the water table, the selected region's or curve's handles, the
// receivers and shots where they stand (on the surface or under it), and the chosen shot's domain
// (where SPECFEM2D meshes it: its outline, its absorbing layers, its half-space); zoomed with the
// wheel, panned by a drag on empty ground, drawn on with the tools.

import { type PointerEvent as ReactPointerEvent, useEffect, useMemo, useState } from "react";
import { COLOR_MAPS } from "../plots/colormaps";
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
  type CurveName,
  described,
  drawnCurve,
  drawnDomain,
  type Point,
  receiverDepthsM,
  receiverPositionsM,
  shotDepthsM,
  soilName,
  standingDepthM,
  surfaceDepthM,
} from "./model";
import { SectionPlot } from "./SectionPlot";
import { holds, placeText, plotted, RECEIVER_ROW_PX, useSectionView, type View } from "./sectionView";
import type {
  SchemaAnyRegion as Region,
  SchemaDrawingAndLine as DrawingAndLine,
  SchemaPreview as Preview,
  SchemaShotDomain as ShotDomain,
  SchemaSoilChoice as SoilChoice,
} from "../schema";
import { samePosition } from "../kit/numbers";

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
  drawing: DrawingAndLine;
  /** The soil types, by sigpipe's names (null: not answered yet). */
  soils: readonly SoilChoice[] | null;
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
  onEdit(next: DrawingAndLine, step: "new" | "same"): void;
  onTool(tool: Tool): void;
}

// How near a handle, a marker or a curve is to be picked: a receiver's ▽ above its tip (the
// plot's RECEIVER_ROW_PX), a shot's ★ about its middle, where each stands.
const NEAR_PX = 8;
// A drag begins past this.
const DRAG_PX = 3;
// The tools that draw by clicking points, ended with Enter (a double click too).
const BY_POINTS: Tool[] = ["layer", "body", "surface", "water_table"];

type Drag =
  | { kind: "pan"; fromPx: Point; view: View }
  | { kind: "point"; index: number; point: number; fromM: Point; moved: boolean }
  | { kind: "curvePoint"; name: CurveName; point: number; fromM: Point; moved: boolean }
  | { kind: "region"; index: number; fromM: Point; start: DrawingAndLine; moved: boolean }
  | { kind: "reshape"; index: number; fromM: Point; moved: boolean }
  | { kind: "receiver" | "shot"; index: number; fromM: Point; placeM: Point; moved: boolean }
  | { kind: "shape"; tool: "circle" | "ellipse" | "rectangle"; fromM: Point; toM: Point };

const clamp = (value: number, low: number, high: number) => Math.min(Math.max(value, low), high);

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
  const plot = useSectionView(drawing.drawing.span_m, drawing.drawing.depth_m, { fitted: props.fitted });
  const { svg, view, setView, sx, sz, worldM } = plot;
  const [drag, setDrag] = useState<Drag | null>(null);
  // The points drawn so far with the tool in hand: dropped with it.
  const [draft, setDraft] = useState<{ tool: Tool; pointsM: Point[] }>({ tool, pointsM: [] });
  const draftM = draft.tool === tool ? draft.pointsM : [];
  const setDraftM = (pointsM: Point[]) => setDraft({ tool, pointsM });
  const [cursorM, setCursorM] = useState<Point | null>(null);
  const [startM, endM] = drawing.drawing.span_m;

  const regions = drawing.drawing.regions;
  const curvesM = preview && preview.curves_m.length === regions.length ? preview.curves_m : null;
  // The surface and the water table as drawn (null: none; the surface is then the section's top).
  const surfaceM = drawnCurve(drawing.drawing.surface, preview?.surface_curve_m ?? null);
  const waterTableM = drawnCurve(drawing.drawing.water_table, preview?.water_table_curve_m ?? null);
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
  const chosenShape = chosenCurve === null ? null : drawing.drawing[chosenCurve];
  // The point of the region or curve selected that is in hand.
  const chosenPoint = selection && "point" in selection ? selection.point : undefined;
  const shownHandles = selected ? handles(selected) : chosenShape ? pointHandles(chosenShape.points_m) : [];

  // Nothing is held above the surface.
  const regionAt = (pointM: Point) =>
    curvesM && pointM[1] >= surfaceDepthM(surfaceM, pointM[0])
      ? regions.findIndex((region, i) => holds(region.kind === "layer", curvesM[i], pointM))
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
  // The curve within reach of (px, py), the nearer of the two.
  const curveAt = (px: number, py: number): CurveName | null => {
    const [waterTablePx, surfacePx] = [
      waterTableM ? distanceToCurve(waterTableM, px, py) : Infinity,
      surfaceM ? distanceToCurve(surfaceM, px, py) : Infinity,
    ];
    return Math.min(waterTablePx, surfacePx) > NEAR_PX ? null : waterTablePx < surfacePx ? "water_table" : "surface";
  };

  const edit = (next: DrawingAndLine, step: "new" | "same") => props.onEdit(next, step);
  const place = (pointM: Point) => snapped(pointM, drawing.drawing, snap);

  const finish = (pointsM: Point[]) => {
    const keptM = pointsM.filter(
      (pointM, i) => i === 0 || !samePosition(pointM[0], pointsM[i - 1][0]) || !samePosition(pointM[1], pointsM[i - 1][1]),
    );
    setDraftM([]);
    if (keptM.length < (tool === "body" ? 3 : 1)) return;
    if (tool === "surface" || tool === "water_table") {
      // A curve drawn takes the place of the one drawn before.
      edit(setCurve(drawing, tool, newCurve(keptM, drawing.drawing, props.smooth)), "new");
      props.onSelect({ kind: tool });
    } else {
      const made = addRegion(
        drawing,
        newRegion(tool === "layer" ? "layer" : "body", keptM, drawing.drawing, props.smooth),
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
        props.onSelect({ kind, index: placedXsM.findIndex((placedM) => samePosition(placedM, xM)) });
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
      const placed = next.drawing[chosenCurve]!.points_m.findIndex(([xM]) => samePosition(xM, placedM[0]));
      props.onSelect({ kind: chosenCurve, point: placed });
      begin(event, { kind: "curvePoint", name: chosenCurve, point: placed, fromM: atM, moved: true });
      return;
    }
    if (tool === "point" && selected && (selected.kind === "layer" || selected.kind === "body") && !removing) {
      const index = selection!.kind === "region" ? selection!.index : 0;
      const next = addPoint(drawing, index, place(atM));
      edit(next, "new");
      const added = next.drawing.regions[index] as typeof selected;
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
    let next: DrawingAndLine;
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
      const made = addRegion(drawing, newRegion(drag.tool, pointsM, drawing.drawing));
      edit(made.drawing, "new");
      props.onSelect({ kind: "region", index: made.index });
      props.onTool("select");
    }
    setDrag(null);
  };

  // The domain as the view draws it, kept while the view and the server's answers stay.
  const drawnShotDomain = useMemo(() => {
    const shotDomain = domain && drawnDomain(domain, surfaceM);
    return (
      shotDomain && {
        outline: plotted(shotDomain.outlineM, view),
        bands: shotDomain.bandsM && plotted(shotDomain.bandsM, view),
        edges: shotDomain.edgesM && plotted(shotDomain.edgesM, view),
        halfSpace: plotted(shotDomain.halfSpaceM, view),
      }
    );
  }, [domain, surfaceM, view]);
  // The regions' curves as drawn, the selected one chosen.
  const drawnRegions = useMemo(
    () =>
      curvesM?.map((curveM, i) => ({
        curveM,
        closed: regions[i].kind !== "layer",
        chosen: selection?.kind === "region" && selection.index === i,
      })) ?? [],
    [curvesM, regions, selection],
  );

  const under = cursorM ? regionAt(cursorM) : -1;
  const material = under >= 0 ? regions[under].material : null;
  const grid = preview?.shear_velocity_picture;
  const shapeDraft = drag?.kind === "shape" ? drag : null;
  const cursorStyle =
    drag?.kind === "pan" ? "grabbing" : tool === "select" ? "default" : tool === "point" ? "copy" : "crosshair";
  const surfacePoints = surfaceM && plotted(surfaceM, view);

  return (
    <SectionPlot
      plot={plot}
      spanM={drawing.drawing.span_m}
      depthM={drawing.drawing.depth_m}
      label="The section: draw on it with the tools"
      cursor={cursorStyle}
      under={
        grid && (
          <>
            {preview.empty !== null &&
              (surfacePoints ? (
                <polygon
                  points={`${surfacePoints} ${sx(endM)},${sz(grid.depth_m)} ${sx(startM)},${sz(grid.depth_m)}`}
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
        )
      }
      beneath={
        drawnShotDomain && (
          <g className="domain" role="img" aria-label={`Shot ${drawing.shot + 1}'s domain, as SPECFEM2D meshes it`}>
            <polygon points={drawnShotDomain.halfSpace} className="half-space" />
            {drawnShotDomain.bands && (
              <polygon points={drawnShotDomain.bands} className="absorbing" fill="url(#modeling-absorbing)" />
            )}
            <polygon points={drawnShotDomain.outline} className="outline halo" />
            <polygon points={drawnShotDomain.outline} className="outline" />
            {drawnShotDomain.edges && <polyline points={drawnShotDomain.edges} className="absorbing-edges" />}
          </g>
        )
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
          {shapeDraft && <ShapeDraft drag={shapeDraft} sx={sx} sz={sz} />}
        </>
      }
      regions={drawnRegions}
      surfaceM={surfaceM}
      waterTableM={waterTableM}
      chosenCurve={chosenCurve}
      receivers={receiverXsM.map((xM, i) => ({
        xM,
        depthM: receiverStandingDepthsM[i],
        chosen: selection?.kind === "receiver" && selection.index === i,
      }))}
      shots={shotXsM.map((xM, i) => ({
        xM,
        depthM: shotStandingDepthsM[i],
        chosen: selection?.kind === "shot" && selection.index === i,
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
            {under >= 0 && (
              <span>
                {regions[under].name}, {material && described(material, material.kind === "soil" ? soilName(material, props.soils) : null)}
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
