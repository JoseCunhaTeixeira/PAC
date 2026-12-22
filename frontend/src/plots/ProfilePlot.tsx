import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { canvasPalette, useTheme } from "../theme";
import { useContainerWidth } from "./useContainerWidth";
import { useTouchGestures } from "./useTouchGestures";
import { CLICK_PX } from "./useZoom";
import {
  cellWidth,
  drawCell,
  drawLaneLabels,
  drawProfileAxis,
  LANE,
  nearestOnScreen,
  receiverPath,
  starPath,
  symbolSizes,
  type CellTone,
} from "./profileDraw";
import { Plot } from "../kit/kit";
import { TipLines } from "../kit/TipLines";
import { useTouchScreen } from "../kit/media";
import type { Tip } from "../kit/tips";
import { profileExtent, type ProfileGeometry } from "./profile";
import { vizPalette } from "./palette";
import { num, POSITION_MARGIN_M, xmidText } from "../kit/numbers";
import type { SchemaCell as Cell, SchemaShot as Shot, SchemaWindowSources as WindowSources } from "../schema";
import { useLeastWidth } from "../kit/media";

// The profile from above, in both apps: over a run (Processing's Visualization) and over a profile's
// records (a profile no run has processed yet, a modeled profile's shots on Modeling's
// Visualization). Every shot (a star) and receiver (an inverted triangle) along it, every window as
// a cell coloured by the stage's state (where the profile has windows: their lane), and the
// selected window: its receivers, the shots its image stacks (blue), those it leaves out (red,
// grey) and the reach it stacks them within. On the records' stage, the cells are the shots
// themselves, and the windows that stack the selected one are blue. What the pointer is on stands
// out, as on the computing pages, and is said in a hover beside it. A click selects: no zoom of its
// own (no tools, no wheel), the records' gathers' along the profile.

// The lanes every profile plot shares (profileDraw.ts).
const MARGIN_LEFT_PX = LANE.left;
const MARGIN_RIGHT_PX = LANE.right;
const SHOT_Y = LANE.shotY;
const WINDOW_Y = LANE.windowY;
const WINDOW_H = LANE.windowH;
const AXIS_H = LANE.axisH;

type Mode = "windows" | "records";

interface Hit {
  row: "shot" | "receiver" | "window";
  index: number;
}

export function ProfilePlot({
  profile,
  cells,
  mode,
  selected,
  selection = null,
  sources,
  stacking,
  onSelect,
  onShot,
  onWindow,
  legend,
}: {
  /** The profile: a run's (its card), or a profile's records' (profileGeometry). */
  profile: ProfileGeometry;
  /** The stage's cells: windows at their middle, or records at their shot. */
  cells: Cell[] | null;
  mode: Mode;
  /** The selected cell's key: a window's folder, or a record's name. */
  selected: string | null;
  /** On the records' stage, the records selected at once (a run's shots: Modeling's Meshes tab),
   * `selected` among them: each ringed, the guide down to the axis where one alone is. */
  selection?: readonly string[] | null;
  /** The selected window's shots: those it stacks, those it leaves out and why. */
  sources: WindowSources | null;
  /** On the records' stage: the windows that stack the selected record. */
  stacking: string[] | null;
  onSelect: (key: string) => void;
  onShot?: (name: string) => void;
  onWindow?: (key: string) => void;
  /** Under the profile, on the left: what its marks and colours are. */
  legend?: ReactNode;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  // A tap's words on a touch screen.
  const touch = useTouchScreen();
  const press = touch ? "tap" : "click";
  const axes = canvasPalette(theme);
  const palette = vizPalette(theme);
  const [containerRef, containerWidth] = useContainerWidth<HTMLDivElement>();
  const width = Math.max(useLeastWidth(320), Math.floor(containerWidth || 800));
  const plotW = width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX;
  // The windows' lane where the profile has windows (a profile's records have none yet).
  const windowed = profile.windows.length > 0;
  const bottom = windowed ? WINDOW_Y + WINDOW_H : WINDOW_Y;
  const axisTop = bottom + LANE.axisGap;
  const [mouse, setMouse] = useState<{ x: number; y: number } | null>(null);
  const down = useRef<{ x: number; y: number } | null>(null);

  const shots = useMemo(
    () => Object.entries(profile.source_positions_m).map(([name, positionM]) => ({ name, positionM })).sort((a, b) => a.positionM - b.positionM),
    [profile.source_positions_m],
  );
  // A profile without shots (passive): no shots' lane, everything drawn that much higher (its
  // heights `lift` above the canvas's), as the computing pages' geometry.
  const lift = shots.length > 0 ? 0 : LANE.receiverY - SHOT_Y;
  const height = axisTop + AXIS_H - lift;
  // The whole profile, whatever the plots under it zoom on.
  const [profileStartM, profileEndM] = useMemo(() => profileExtent(profile), [profile]);
  const xOf = useCallback(
    (positionM: number) => MARGIN_LEFT_PX + ((positionM - profileStartM) / (profileEndM - profileStartM)) * plotW,
    [profileStartM, profileEndM, plotW],
  );

  // The cells by key, and those at a position along the profile, in order.
  const placed = useMemo(
    () =>
      (cells ?? [])
        .filter((cell): cell is Cell & { x_m: number } => cell.x_m !== null)
        .sort((a, b) => a.x_m - b.x_m),
    [cells],
  );
  const shotUse = useMemo(() => {
    const uses = new Map<string, Shot>();
    for (const shot of sources?.shots ?? []) uses.set(shot.name, shot);
    return uses;
  }, [sources]);
  const recordCells = useMemo(() => new Map((cells ?? []).map((cell) => [cell.key, cell])), [cells]);
  const windowCells = useMemo(() => (mode === "windows" ? placed : []), [mode, placed]);
  const selectedWindow = mode === "windows" ? profile.windows.find((one) => one.key === selected) : undefined;
  const stacked = useMemo(() => new Set(stacking ?? []), [stacking]);
  // On the records' stage, the records ringed: those selected at once, or the one.
  const ringed = useMemo(() => new Set(selection ?? (selected === null ? [] : [selected])), [selection, selected]);

  // A cell's width: a receiver's spacing on screen, whatever the windows' step.
  const cellW = useMemo(
    () => cellWidth(profile.windows.map((window) => window.xmid_m), profile.receiver_positions_m, profileEndM - profileStartM, plotW),
    [profile.windows, profile.receiver_positions_m, profileStartM, profileEndM, plotW],
  );

  function hitAt(px: number, py: number): Hit | null {
    if (px < MARGIN_LEFT_PX - 4 || px > MARGIN_LEFT_PX + plotW + 4) return null;
    const nearest = (positionsM: number[], tolerancePx: number) => nearestOnScreen(positionsM, xOf, px, tolerancePx);
    if (py >= SHOT_Y - 12 && py <= SHOT_Y + 10) {
      const i = nearest(shots.map((shot) => shot.positionM), 7);
      return i >= 0 ? { row: "shot", index: i } : null;
    }
    if (py > SHOT_Y + 10 && py < WINDOW_Y - 2) {
      const i = nearest(profile.receiver_positions_m, 5);
      return i >= 0 ? { row: "receiver", index: i } : null;
    }
    if (windowed && py >= WINDOW_Y - 2 && py <= bottom) {
      const i = nearest(profile.windows.map((window) => window.xmid_m), Math.max(cellW / 2 + 2, 6));
      return i >= 0 ? { row: "window", index: i } : null;
    }
    return null;
  }

  const hit = mouse ? hitAt(mouse.x, mouse.y + lift) : null;

  // What the pointer is on, in a hover beside it (the profile plots keep theirs): the shot, the
  // receiver or the window under it (a cell's own lines: its name, then its checks').
  const tooltip = useMemo((): Tip | null => {
    if (!hit) return null;
    // A cell's own lines (the checks'): its name, then a bullet a line.
    const cellTip = (lines: readonly string[]): Tip => ({ title: lines[0], notes: lines.slice(1) });
    if (hit.row === "shot") {
      const shot = shots[hit.index];
      if (mode === "records") {
        const cell = recordCells.get(shot.name);
        return cell
          ? cellTip(cell.hover)
          : {
              title: shot.name,
              values: `${num(shot.positionM, 4)} m`,
              notes: [ringed.has(shot.name) ? "shown under the profile" : `${press} to show it`],
            };
      }
      const use = shotUse.get(shot.name);
      const notes: string[] = [];
      if (use) notes.push(use.why);
      else if (selectedWindow) notes.push(`${num(Math.abs(shot.positionM - selectedWindow.xmid_m), 4)} m from the window's center`);
      if (onShot) notes.push(`${press} to open its record`);
      return { title: `Shot ${shot.name}`, values: `${num(shot.positionM, 4)} m`, notes };
    }
    if (hit.row === "receiver") {
      const x = profile.receiver_positions_m[hit.index];
      const inside = selectedWindow && x >= selectedWindow.first_x_m - POSITION_MARGIN_M && x <= selectedWindow.last_x_m + POSITION_MARGIN_M;
      return { title: `Receiver ${hit.index + 1}`, values: `${num(x, 4)} m`, notes: inside ? ["in the selected window"] : [] };
    }
    const window = profile.windows[hit.index];
    if (mode === "records") {
      return {
        title: xmidText(window.xmid_m),
        notes: [
          stacked.has(window.key) ? "stacks the selected record" : "does not stack it",
          ...(onWindow ? [`${press} to open its dispersion`] : []),
        ],
      };
    }
    const cell = windowCells.find((one) => one.key === window.key);
    if (!cell) return { title: xmidText(window.xmid_m) };
    return cellTip(cell.hover);
  }, [hit, shots, mode, recordCells, shotUse, selectedWindow, profile, ringed, stacked, windowCells, onShot, onWindow, press]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.width = width + "px";
    canvas.style.height = height + "px";
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.translate(0, -lift);

    drawLaneLabels(ctx, axes.tick, shots.length > 0, windowed);

    ctx.save();
    ctx.beginPath();
    ctx.rect(MARGIN_LEFT_PX, lift, plotW, height);
    ctx.clip();

    // The selected window: a band down every row over its receivers, and the reach its shots
    // lie within on the shots' row.
    if (selectedWindow) {
      // Any distance (no farthest): no reach to draw.
      if (profile.reach_m && profile.reach_m[1] !== null && shots.length) {
        const [, farDistanceM] = profile.reach_m;
        ctx.fillStyle = palette.reach;
        const leftPx = xOf(selectedWindow.xmid_m - farDistanceM);
        const rightPx = xOf(selectedWindow.xmid_m + farDistanceM);
        ctx.fillRect(leftPx, SHOT_Y - 11, rightPx - leftPx, 22);
      }
      ctx.fillStyle = palette.selected;
      const leftPx = xOf(selectedWindow.first_x_m) - 4;
      const rightPx = xOf(selectedWindow.last_x_m) + 4;
      ctx.fillRect(leftPx, SHOT_Y - 12, rightPx - leftPx, bottom - SHOT_Y + 12);
    }

    // The window under the pointer, as the computing pages show it: a band over its receivers
    // (the selected one has its own), its receivers blue, its cell outlined.
    const hovered = hit?.row === "window" ? profile.windows[hit.index] : undefined;
    if (hovered && hovered !== selectedWindow) {
      ctx.fillStyle = palette.selected;
      const leftPx = xOf(hovered.first_x_m) - 4;
      const rightPx = xOf(hovered.last_x_m) + 4;
      ctx.fillRect(leftPx, SHOT_Y - 12, rightPx - leftPx, bottom - SHOT_Y + 12);
    }

    // Symbols sized to their spacing on screen: a profile of many shots or receivers keeps them
    // apart.
    const { starR, triangleR } = symbolSizes(shots.map((shot) => shot.positionM), profile.receiver_positions_m, [profileStartM, profileEndM], plotW);

    // Shots: stars. How the selected window uses each, by colour: stacked (blue), some of its
    // traces left out (hollow blue), left out or failed (red), left with too few receivers
    // (amber), out of its reach or inside it (grey). On the records' stage, each record's state.
    shots.forEach((shot, i) => {
      const x = xOf(shot.positionM);
      let fill: string | null = palette.status.none;
      let stroke: string | null = null;
      let rightPx = starR;
      if (mode === "records") {
        const cell = recordCells.get(shot.name);
        fill = cell ? palette.status[cell.status] : palette.status.none;
      } else if (sources) {
        const use = shotUse.get(shot.name);
        if (use) {
          if (use.use === "used") fill = palette.use.used;
          else if (use.use === "part") {
            fill = null;
            stroke = palette.use.part;
          } else if (use.use === "excluded" || use.use === "failed" || use.use === "traces") {
            fill = palette.use[use.use];
          } else {
            fill = palette.faint;
            rightPx = starR * 0.8;
          }
        }
      }
      // The shot under the pointer: bigger, and a grey one darker.
      if (hit?.row === "shot" && hit.index === i) {
        rightPx = starR * 1.35;
        if (fill === palette.faint || fill === palette.status.none) fill = palette.muted;
      }
      starPath(ctx, x, SHOT_Y, rightPx);
      if (fill) {
        ctx.fillStyle = fill;
        ctx.fill();
      }
      if (stroke) {
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.4;
        ctx.stroke();
      }
      if (mode === "records" && ringed.has(shot.name)) {
        ctx.strokeStyle = palette.selectedEdge;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(x, SHOT_Y, starR + 4, 0, 2 * Math.PI);
        ctx.stroke();
      }
    });

    // Receivers: inverted triangles, those of the selected window and of the window under the
    // pointer blue; the one under the pointer bigger and darker (blue is a window's).
    const within = (positionM: number, window: typeof selectedWindow) =>
      window !== undefined && positionM >= window.first_x_m - POSITION_MARGIN_M && positionM <= window.last_x_m + POSITION_MARGIN_M;
    profile.receiver_positions_m.forEach((positionM, i) => {
      const inWindow = within(positionM, selectedWindow) || within(positionM, hovered);
      const pointed = hit?.row === "receiver" && hit.index === i;
      receiverPath(ctx, xOf(positionM), triangleR, pointed ? triangleR * 1.35 : inWindow ? triangleR * 1.25 : triangleR);
      ctx.fillStyle = inWindow ? palette.series : pointed ? palette.ink : palette.muted;
      ctx.fill();
    });

    // Windows: a cell at each middle, as the rails draw theirs (profileDraw's drawCell); one telling
    // its checks apart (the image's, the curve's), a band each; the one under the pointer
    // stronger and taller, the selected one stronger and edged.
    const cellOf = new Map(windowCells.map((cell) => [cell.key, cell]));
    for (const window of profile.windows) {
      let tones: CellTone[] = ["none"];
      if (mode === "windows") {
        const cell = cellOf.get(window.key);
        tones = !cell ? ["none"] : cell.parts?.length ? cell.parts : [cell.status];
      } else if (stacked.has(window.key)) {
        tones = ["series"];
      }
      const chosen = mode === "windows" && window === selectedWindow;
      const strength = chosen ? "active" : window === hovered ? "hover" : "rest";
      // How many modes were picked in it, written in its curve's band when more than one.
      const modes = cellOf.get(window.key)?.modes?.length ?? 0;
      drawCell(ctx, theme, xOf(window.xmid_m), cellW, tones, strength, chosen, modes > 1 ? String(modes) : undefined);
    }

    // The selected cell's guide down to the axis: a record's where it alone is ringed.
    const selectedPositionM =
      mode === "windows"
        ? selectedWindow?.xmid_m
        : ringed.size === 1
          ? shots.find((shot) => ringed.has(shot.name))?.positionM
          : undefined;
    if (selectedPositionM !== undefined) {
      const x = xOf(selectedPositionM);
      ctx.strokeStyle = palette.selectedEdge;
      ctx.globalAlpha = 0.55;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x, mode === "windows" ? WINDOW_Y + WINDOW_H + 2 : SHOT_Y + 10);
      ctx.lineTo(x, bottom);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }

    // The hovered element.
    if (hit) {
      const x =
        hit.row === "shot"
          ? xOf(shots[hit.index].positionM)
          : hit.row === "receiver"
            ? xOf(profile.receiver_positions_m[hit.index])
            : xOf(profile.windows[hit.index].xmid_m);
      ctx.strokeStyle = palette.hover;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, 4);
      ctx.lineTo(x, bottom);
      ctx.stroke();
    }
    ctx.restore();

    drawProfileAxis(ctx, [profileStartM, profileEndM], plotW, axes, axisTop);
  }, [
    width, height, lift, plotW, windowed, bottom, axisTop, profileStartM, profileEndM, xOf, axes, palette, theme, shots, profile, mode, ringed,
    sources, shotUse, recordCells, windowCells, selectedWindow, stacked, cellW, hit,
  ]);

  function logical(e: { currentTarget: Element; clientX: number; clientY: number }) {
    const box = e.currentTarget.getBoundingClientRect();
    return { x: ((e.clientX - box.left) / box.width) * width, y: ((e.clientY - box.top) / box.height) * height };
  }

  // A finger held on it (a touch screen's) reads it as the pointer does, the reading kept once it lifts,
  // until a finger lands elsewhere.
  useTouchGestures(touch ? canvasRef : null, {
    onElsewhere: () => setMouse(null),
    onHappening: (happening) => {
      const canvas = canvasRef.current;
      if (canvas && (happening.type === "hold" || happening.type === "holdMove"))
        setMouse(logical({ currentTarget: canvas, clientX: happening.at[0], clientY: happening.at[1] }));
    },
  });

  function click(e: React.MouseEvent<HTMLCanvasElement>) {
    const at = down.current;
    down.current = null;
    if (!at || Math.hypot(e.clientX - at.x, e.clientY - at.y) >= CLICK_PX) return;
    const { x, y } = logical(e);
    const found = hitAt(x, y + lift);
    if (!found) return;
    if (found.row === "shot") {
      const name = shots[found.index].name;
      if (mode === "records") onSelect(name);
      else onShot?.(name);
    } else if (found.row === "window") {
      const key = profile.windows[found.index].key;
      if (mode === "windows") onSelect(key);
      else onWindow?.(key);
    }
  }

  const cursor = hit && hit.row !== "receiver" ? "pointer" : undefined;
  return (
    <Plot reads={false} legend={legend}>
      <div ref={containerRef} style={{ position: "relative", width: "100%" }}>
        <canvas
          ref={canvasRef}
          role="application"
          aria-label="The profile from above"
          style={{ display: "block", cursor }}
          onMouseMove={(e) => setMouse(logical(e))}
          onMouseLeave={() => setMouse(null)}
          onMouseDown={(e) => {
            down.current = { x: e.clientX, y: e.clientY };
          }}
          onClick={click}
        />
        {tooltip && mouse && (
          <div
            className="hover-tooltip"
            style={
              mouse.x > width * 0.6
                ? { right: width - mouse.x + 14, top: mouse.y + 14 }
                : { left: mouse.x + 14, top: mouse.y + 14 }
            }
          >
            <TipLines tip={tooltip} />
          </div>
        )}
      </div>
    </Plot>
  );
}
