import { useEffect, useMemo, useRef, useState } from "react";
import { API, type Acquisition, type Windowing, profileName } from "../api";
import { bound } from "./numbers";
import { windowingOf } from "../processing";
import { canvasPalette, useTheme } from "../theme";
import { useContainerWidth } from "./useContainerWidth";
import { AlertCircleIcon } from "./icons";
import {
  drawElevation,
  cellWidth,
  drawCell,
  drawLaneLabels,
  drawLineAxis,
  ELEVATION,
  groundAt,
  LANE,
  LANE_BOTTOM,
  lineSpan,
  receiverPath,
  reliefOf,
  slopeDegrees,
  starPath,
  symbolSizes,
} from "./lineDraw";
import { useZoom, type PlotRect, type Range } from "./useZoom";
import { ZoomSelection } from "./ZoomOverlay";
import { TipLines } from "./HoverTooltip";
import type { Tip } from "./tips";
import { vizPalette } from "./viz/palette";

// The line a computing page will process, from above: its shots (stars), its receivers
// (inverted triangles) and the windows the MASW settings make (a cell at each middle), and the
// line's topography under them (straight when it is flat). Hover a shot, a receiver or a window
// for what it is; a window shows its receivers, the shots it stacks and the distances it takes
// them within. The wheel zooms along the line; a drag does what its box's tools say (above it).

interface WindowSummary {
  xmid_m: number;
  start_index: number;
  end_index: number;
  shot_count: number;
  source_positions_m?: number[]; // older backends give none
}

type Hit = { row: "shot" | "receiver" | "window"; index: number };

// The lanes, symbols and axis every line plot shares (lineDraw.ts): Visualization's alike.
const MARGIN_LEFT_PX = LANE.left;
const MARGIN_RIGHT_PX = LANE.right;
const SHOT_Y = LANE.shotY;
const WINDOW_Y = LANE.windowY;
const ELEVATION_TOP = LANE_BOTTOM + ELEVATION.gap;

const same = (a: number, b: number) => Math.abs(a - b) < 1e-6;

export function GeometryPlot({
  acquisition,
  windowing,
  onCount,
  showSources = true,
  unit = "shots",
}: {
  acquisition: Acquisition;
  windowing: Windowing;
  onCount?: (windowCount: number) => void;
  showSources?: boolean;
  /** What a window stacks: shots, or noise records. */
  unit?: string;
}) {
  // null until the backend has counted them.
  const [counted, setWindows] = useState<WindowSummary[] | null>(null);
  const windows = useMemo(() => counted ?? [], [counted]);
  const [invalid, setInvalid] = useState<string | null>(null);
  const [mouse, setMouse] = useState<{ x: number; y: number } | null>(null);
  const [xZoom, setXZoom] = useState<Range | null>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  const axes = canvasPalette(theme);
  const palette = vizPalette(theme);
  const [containerRef, containerWidth] = useContainerWidth<HTMLDivElement>();
  const width = Math.max(360, Math.floor(containerWidth || 900));
  const plotW = width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX;

  // Read via a ref: a parent often passes a fresh inline callback, which would otherwise
  // retrigger the debounced fetch below on every render.
  const onCountRef = useRef(onCount);
  useEffect(() => {
    onCountRef.current = onCount;
  }, [onCount]);

  // A value being typed or wrong (its field says why): the windows drawn stay as they were. A
  // distance left empty is none: the nearest from 0, the farthest at any distance.
  const nearDistanceM = bound(windowing.min_distance_m) ?? 0;
  const farDistanceM = bound(windowing.max_distance_m) ?? Infinity;
  const settled = Number.isFinite(windowing.receiver_count) && Number.isFinite(windowing.receiver_step) && farDistanceM > nearDistanceM;
  useEffect(() => {
    if (!settled) return;
    const timer = setTimeout(() => {
      fetch(`${API}/windows`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ profile: profileName(acquisition), windowing: windowingOf(windowing) }),
      })
        .then(async (res) => {
          const body = await res.json().catch(() => null);
          if (!res.ok) throw new Error(typeof body?.detail === "string" ? body.detail : "");
          return body as WindowSummary[];
        })
        .then((data) => {
          setWindows(data);
          setInvalid(null);
          onCountRef.current?.(data.length);
        })
        .catch((err) => {
          setWindows([]);
          setInvalid(err instanceof Error ? err.message : String(err));
          onCountRef.current?.(0);
        });
    }, 250);
    return () => clearTimeout(timer);
  }, [acquisition, windowing, settled]);

  const receiverPoints = useMemo(
    () => acquisition.receiver_positions_m.map(([positionM, elevationM]): [number, number] => [positionM, elevationM]),
    [acquisition],
  );
  const receiverPositionsM = useMemo(() => receiverPoints.map(([x]) => x), [receiverPoints]);
  const shots = useMemo(
    () =>
      showSources
        ? acquisition.source_positions_m.map(([positionM, elevationM], i) => ({ positionM, elevationM, name: acquisition.files[i] ?? `shot ${i + 1}` }))
        : [],
    [acquisition, showSources],
  );
  // The elevation lane; the hovers say elevations and slopes when the line is not flat.
  const relief = useMemo(
    () => reliefOf(receiverPoints, shots.map((shot): [number, number] => [shot.positionM, shot.elevationM])),
    [receiverPoints, shots],
  );
  const lanesBottom = relief ? ELEVATION_TOP + ELEVATION.h : LANE_BOTTOM;
  const axisTop = lanesBottom + (relief ? ELEVATION.after : LANE.axisGap);
  const sloped = relief !== null && !relief.flat;
  // No shot (a passive line): no shots' lane, the others drawn as high as it (the lanes' own
  // heights `lift` above the canvas's).
  const lift = showSources ? 0 : LANE.receiverY - SHOT_Y;
  const height = axisTop + LANE.axisH - lift;
  // The line's extent as every page's (lineDraw's), so that a window is as wide here as there.
  const extent = useMemo((): Range => lineSpan([...receiverPositionsM, ...shots.map((shot) => shot.positionM)]), [receiverPositionsM, shots]);
  const full = useMemo(() => ({ x: extent, y: [0, 1] as Range }), [extent]);
  const plots: PlotRect[] = [{ left: MARGIN_LEFT_PX, top: 0, width: plotW, height: axisTop - lift, xAxis: LANE.axisH }];
  const zoom = useZoom({
    extent: full,
    plots,
    width,
    height,
    link: {
      zoom: xZoom ? { x: xZoom, y: full.y } : null,
      setZoom: (view) => setXZoom(view && (Math.abs(view.x[0] - extent[0]) > 1e-9 || Math.abs(view.x[1] - extent[1]) > 1e-9) ? view.x : null),
    },
    canvas: canvasRef,
  });
  const [viewMinPositionM, viewMaxPositionM] = zoom.view.x;
  const xOf = (positionM: number) => MARGIN_LEFT_PX + ((positionM - viewMinPositionM) / (viewMaxPositionM - viewMinPositionM)) * plotW;
  // Symbols sized to their spacing on screen, as in Visualization.
  const { starR, triangleR } = symbolSizes(shots.map((shot) => shot.positionM), receiverPositionsM, [viewMinPositionM, viewMaxPositionM], plotW);

  // What is under the pointer: a shot, a receiver or a window, by lane; under the windows, the
  // nearest window too.
  function hitAt(px: number, py: number): Hit | null {
    if (px < MARGIN_LEFT_PX - 6 || px > MARGIN_LEFT_PX + plotW + 6) return null;
    const nearest = (positionsM: number[], tolerance: number) => {
      let best = -1;
      let distance = tolerance;
      positionsM.forEach((positionM, i) => {
        const distancePx = Math.abs(xOf(positionM) - px);
        if (distancePx <= distance) {
          best = i;
          distance = distancePx;
        }
      });
      return best;
    };
    if (showSources && py < (SHOT_Y + LANE.receiverY) / 2) {
      const i = nearest(shots.map((shot) => shot.positionM), 8);
      return i >= 0 ? { row: "shot", index: i } : null;
    }
    if (py < WINDOW_Y - 4) {
      const i = nearest(receiverPositionsM, 7);
      return i >= 0 ? { row: "receiver", index: i } : null;
    }
    if (py <= lanesBottom) {
      const i = nearest(windows.map((w) => w.xmid_m), 40);
      return i >= 0 ? { row: "window", index: i } : null;
    }
    return null;
  }

  const hit = mouse ? hitAt(mouse.x, mouse.y + lift) : null;
  const picked = hit?.row === "window" ? windows[hit.index] : undefined;

  const tooltip = useMemo((): Tip | null => {
    if (!hit) return null;
    if (hit.row === "shot") {
      const shot = shots[hit.index];
      const stacking = windows.filter((w) => (w.source_positions_m ?? []).some((positionM) => same(positionM, shot.positionM))).length;
      return {
        title: `Shot ${shot.name}`,
        values: `${shot.positionM.toFixed(2)} m${sloped ? `; elevation ${shot.elevationM.toFixed(2)} m` : ""}`,
        notes: windows.some((w) => w.source_positions_m) ? [`stacked by ${stacking} of the ${windows.length} windows`] : [],
      };
    }
    if (hit.row === "receiver") {
      const using = windows.filter((w) => hit.index >= w.start_index && hit.index <= w.end_index).length;
      return {
        title: `Receiver ${hit.index + 1}`,
        values: `${receiverPositionsM[hit.index].toFixed(2)} m${sloped ? `; elevation ${receiverPoints[hit.index][1].toFixed(2)} m` : ""}`,
        notes: [`in ${using} of the ${windows.length} windows`],
      };
    }
    const w = windows[hit.index];
    const spacingM = receiverPositionsM.length > 1 ? Math.abs(receiverPositionsM[1] - receiverPositionsM[0]) : 0;
    // The ground at the window's middle, and its slope under the window: the line best through
    // its receivers.
    const windowSlopeDegrees = sloped ? slopeDegrees(receiverPoints.slice(w.start_index, w.end_index + 1)) : null;
    return {
      title: `xmid ${w.xmid_m.toFixed(2)} m`,
      ...(relief && sloped ? { values: `elevation ${groundAt(relief, w.xmid_m).toFixed(2)} m` } : {}),
      notes: [
        `receivers ${w.start_index + 1}–${w.end_index + 1}, ${((w.end_index - w.start_index) * spacingM).toFixed(2)} m`,
        `${w.shot_count} ${unit} stacked`,
        ...(windowSlopeDegrees !== null ? [`slope ${windowSlopeDegrees < 10 ? windowSlopeDegrees.toFixed(1) : Math.round(windowSlopeDegrees)}°`] : []),
      ],
    };
  }, [hit, shots, receiverPositionsM, receiverPoints, relief, sloped, windows, unit]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = globalThis.devicePixelRatio || 1;
    canvas.width = Math.round(width * dpr);
    canvas.height = Math.round(height * dpr);
    canvas.style.width = width + "px";
    canvas.style.height = height + "px";
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);
    ctx.translate(0, -lift);
    const px = (positionM: number) => MARGIN_LEFT_PX + ((positionM - viewMinPositionM) / (viewMaxPositionM - viewMinPositionM)) * plotW;
    drawLaneLabels(ctx, axes.tick, showSources);
    if (relief) drawElevation(ctx, relief, ELEVATION_TOP, [viewMinPositionM, viewMaxPositionM], plotW, { tick: axes.tick, ground: palette.muted });

    ctx.save();
    ctx.beginPath();
    ctx.rect(MARGIN_LEFT_PX, lift, plotW, height);
    ctx.clip();

    // The window under the pointer: a band down every lane over its receivers, and the
    // distances it takes its shots within on the shots' lane.
    if (picked) {
      if (showSources) {
        ctx.fillStyle = palette.reach;
        for (const side of [-1, 1]) {
          const nearPx = px(picked.xmid_m + side * nearDistanceM);
          // Any distance: to the line's end, and past it.
          const farPx = px(picked.xmid_m + side * Math.min(farDistanceM, 10 * (viewMaxPositionM - viewMinPositionM)));
          ctx.fillRect(Math.min(nearPx, farPx), SHOT_Y - 11, Math.abs(farPx - nearPx), 22);
        }
      }
      const first = receiverPositionsM[picked.start_index];
      const last = receiverPositionsM[picked.end_index];
      if (first !== undefined && last !== undefined) {
        ctx.fillStyle = palette.selected;
        ctx.fillRect(px(first) - 4, SHOT_Y - 12, px(last) - px(first) + 8, lanesBottom - SHOT_Y + 12);
      }
    }

    // Shots: those the window under the pointer stacks blue, the others grey.
    if (showSources) {
      const stacked = new Set((picked?.source_positions_m ?? []).map((positionM) => positionM.toFixed(3)));
      shots.forEach((shot, i) => {
        const on = !picked || !picked.source_positions_m || stacked.has(shot.positionM.toFixed(3));
        const hovered = hit?.row === "shot" && hit.index === i;
        ctx.fillStyle = on ? palette.series : palette.faint;
        starPath(ctx, px(shot.positionM), SHOT_Y, hovered ? starR * 1.35 : starR);
        ctx.fill();
      });
    }

    // Receivers: those of the window under the pointer blue; the one under it bigger and
    // darker (blue is a window's).
    receiverPositionsM.forEach((positionM, i) => {
      const inWindow = picked !== undefined && i >= picked.start_index && i <= picked.end_index;
      const hovered = hit?.row === "receiver" && hit.index === i;
      ctx.fillStyle = inWindow ? palette.series : hovered ? palette.ink : palette.muted;
      receiverPath(ctx, px(positionM), triangleR, hovered ? triangleR * 1.35 : inWindow ? triangleR * 1.25 : triangleR);
      ctx.fill();
    });

    // Windows: a cell at each middle, as the rails draw theirs (lineDraw's drawCell), the one
    // under the pointer stronger and taller.
    const cellW = cellWidth(windows.map((w) => w.xmid_m), receiverPositionsM, viewMaxPositionM - viewMinPositionM, plotW);
    windows.forEach((w) => {
      const on = picked !== undefined && same(w.xmid_m, picked.xmid_m);
      drawCell(ctx, theme, px(w.xmid_m), cellW, ["series"], on ? "hover" : "rest");
    });

    // The hovered element: a guide down the lanes.
    if (hit) {
      const x = px(hit.row === "shot" ? shots[hit.index].positionM : hit.row === "receiver" ? receiverPositionsM[hit.index] : windows[hit.index].xmid_m);
      ctx.strokeStyle = palette.hover;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, 4);
      ctx.lineTo(x, lanesBottom);
      ctx.stroke();
    }
    ctx.restore();

    drawLineAxis(ctx, [viewMinPositionM, viewMaxPositionM], plotW, axes, axisTop);
  }, [
    width, height, plotW, viewMinPositionM, viewMaxPositionM, windows, receiverPositionsM, shots, picked, hit, nearDistanceM, farDistanceM, showSources, axes,
    palette, theme, relief, lanesBottom, axisTop, starR, triangleR, lift,
  ]);

  function logical(e: React.MouseEvent<HTMLCanvasElement>) {
    const box = e.currentTarget.getBoundingClientRect();
    return { x: ((e.clientX - box.left) / box.width) * width, y: ((e.clientY - box.top) / box.height) * height };
  }

  return (
    <div className="geometry">
      <div ref={containerRef} style={{ position: "relative", width: "100%" }}>
        <canvas
          ref={canvasRef}
          style={{ display: "block", cursor: zoom.cursorAt(mouse) }}
          onMouseMove={(e) => setMouse(logical(e))}
          onMouseLeave={() => setMouse(null)}
          onMouseDown={zoom.onMouseDown}
        />
        <ZoomSelection box={zoom.selection} />
        {tooltip && mouse && (
          <div
            className="viz-tooltip"
            style={mouse.x > width * 0.65 ? { right: width - mouse.x + 14, top: mouse.y + 14 } : { left: mouse.x + 14, top: mouse.y + 14 }}
          >
            <TipLines tip={tooltip} />
          </div>
        )}
      </div>
      <div className="viz-line-legend geometry-legend">
        {showSources && (
          <span>
            <i className="shot">★</i> {shots.length} shots
          </span>
        )}
        <span>
          <i className="receiver">▼</i> {receiverPositionsM.length} receivers
        </span>
        {invalid !== null ? (
          <span className="field-error" data-tip={`No window${invalid ? `\n${invalid}` : ""}`}>
            <AlertCircleIcon size={13} />
            No window
          </span>
        ) : (
          <span>
            <i className="window" /> {counted === null ? "counting windows…" : `${windows.length} windows`}
          </span>
        )}
      </div>
    </div>
  );
}
