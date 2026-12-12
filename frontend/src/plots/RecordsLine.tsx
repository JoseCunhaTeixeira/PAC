import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { canvasPalette, useTheme } from "../theme";
import { useContainerWidth } from "./useContainerWidth";
import { CLICK_PX, type Range } from "./useZoom";
import { drawLaneLabels, drawLineAxis, LANE, nearestOnScreen, receiverPath, starPath, symbolSizes } from "./lineDraw";
import { Plot } from "../kit/kit";
import { reading, type Readout } from "../kit/tips";
import { AXES } from "./plotDraw";
import { num } from "../kit/numbers";
import { vizPalette } from "./palette";
import type { SchemaProfile as Profile } from "../schema";

// A profile's line from above, over its records' traces (RecordsOnly's), as Visualization's
// Records draws a run's: each record's shot (a star) and each receiver (an inverted triangle) on
// the lanes every line plot shares, the shown record's shot ringed, a guide down from it; a click
// on a star shows its record. The whole line always: the plots under it zoom along it.

// The lanes as every line plot's (lineDraw.ts), the windows' left out: the position axis where
// their lane begins.
const LANES_BOTTOM = LANE.windowY;
const AXIS_TOP = LANES_BOTTOM + LANE.axisGap;

interface Hit {
  row: "shot" | "receiver";
  index: number;
}

export function RecordsLine({
  profile,
  shown,
  onFile,
  extent,
}: {
  profile: Profile;
  /** The record shown: its shot ringed. */
  shown: string;
  onFile: (file: string) => void;
  /** The line's extent along x, as the plots under it have it. */
  extent: Range;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  const axes = canvasPalette(theme);
  const palette = vizPalette(theme);
  const [containerRef, containerWidth] = useContainerWidth<HTMLDivElement>();
  const width = Math.max(320, Math.floor(containerWidth || 800));
  const plotW = width - LANE.left - LANE.right;
  const [mouse, setMouse] = useState<{ x: number; y: number } | null>(null);
  const down = useRef<{ x: number; y: number } | null>(null);

  const shots = useMemo(
    () => profile.records.flatMap((record) => (record.source ? [{ name: record.name, positionM: record.source.x_m }] : [])),
    [profile],
  );
  const receiverPositionsM = useMemo(() => profile.receivers.map((receiver) => receiver.x_m), [profile]);
  // A line without shots (passive): no shots' lane, everything drawn that much higher (its
  // heights `lift` above the canvas's), as every line plot.
  const lift = shots.length > 0 ? 0 : LANE.receiverY - LANE.shotY;
  const height = AXIS_TOP + LANE.axisH - lift;
  const [lineStartM, lineEndM] = extent;
  const xOf = useCallback(
    (positionM: number) => LANE.left + ((positionM - lineStartM) / (lineEndM - lineStartM)) * plotW,
    [lineStartM, lineEndM, plotW],
  );

  function hitAt(px: number, py: number): Hit | null {
    if (px < LANE.left - 4 || px > LANE.left + plotW + 4) return null;
    if (py >= LANE.shotY - 12 && py <= LANE.shotY + 10) {
      const index = nearestOnScreen(shots.map((shot) => shot.positionM), xOf, px, 7);
      return index >= 0 ? { row: "shot", index } : null;
    }
    if (py > LANE.shotY + 10 && py < LANES_BOTTOM - 2) {
      const index = nearestOnScreen(receiverPositionsM, xOf, px, 5);
      return index >= 0 ? { row: "receiver", index } : null;
    }
    return null;
  }

  // What the pointer reads: the shot under it (its record, shown under the line or shown by a
  // click) or the receiver, else the position under it along the line.
  const hit = mouse ? hitAt(mouse.x, mouse.y + lift) : null;
  const readout: Readout | null =
    hit?.row === "shot"
      ? [
          shots[hit.index].name,
          reading(AXES.position, num(shots[hit.index].positionM, 4)),
          shots[hit.index].name === shown ? "Shown under the line" : "Click to show it",
        ]
      : hit?.row === "receiver"
        ? [`Receiver ${hit.index + 1}`, reading(AXES.position, num(receiverPositionsM[hit.index], 4))]
        : mouse && mouse.x >= LANE.left && mouse.x <= LANE.left + plotW
          ? [reading(AXES.position, num(lineStartM + ((mouse.x - LANE.left) / plotW) * (lineEndM - lineStartM), 4))]
          : null;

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

    drawLaneLabels(ctx, axes.tick, shots.length > 0, false);

    ctx.save();
    ctx.beginPath();
    ctx.rect(LANE.left, lift, plotW, height);
    ctx.clip();

    // Symbols sized to their spacing on screen: a line of many shots or receivers keeps them
    // apart.
    const { starR, triangleR } = symbolSizes(shots.map((shot) => shot.positionM), receiverPositionsM, extent, plotW);

    // The shown record's shot: a guide down from it, as Records draws the selected one's.
    const shownShot = shots.find((shot) => shot.name === shown);
    if (shownShot) {
      const x = xOf(shownShot.positionM);
      ctx.strokeStyle = palette.selectedEdge;
      ctx.globalAlpha = 0.55;
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(x, LANE.shotY + 10);
      ctx.lineTo(x, LANES_BOTTOM);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }

    // Shots: stars, the one under the pointer bigger and darker, the shown one ringed.
    shots.forEach((shot, i) => {
      const x = xOf(shot.positionM);
      const pointed = hit?.row === "shot" && hit.index === i;
      starPath(ctx, x, LANE.shotY, pointed ? starR * 1.35 : starR);
      ctx.fillStyle = pointed ? palette.muted : palette.status.none;
      ctx.fill();
      if (shot.name === shown) {
        ctx.strokeStyle = palette.selectedEdge;
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.arc(x, LANE.shotY, starR + 4, 0, 2 * Math.PI);
        ctx.stroke();
      }
    });

    // Receivers: inverted triangles, the one under the pointer bigger and darker.
    receiverPositionsM.forEach((positionM, i) => {
      const pointed = hit?.row === "receiver" && hit.index === i;
      receiverPath(ctx, xOf(positionM), triangleR, pointed ? triangleR * 1.35 : triangleR);
      ctx.fillStyle = pointed ? palette.ink : palette.muted;
      ctx.fill();
    });

    // What the pointer is on: a line down through it.
    if (hit) {
      const x = xOf(hit.row === "shot" ? shots[hit.index].positionM : receiverPositionsM[hit.index]);
      ctx.strokeStyle = palette.hover;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(x, 4);
      ctx.lineTo(x, LANES_BOTTOM);
      ctx.stroke();
    }
    ctx.restore();

    drawLineAxis(ctx, extent, plotW, axes, AXIS_TOP);
  }, [width, height, lift, plotW, extent, xOf, axes, palette, shots, receiverPositionsM, shown, hit]);

  function logical(e: React.MouseEvent<HTMLCanvasElement>) {
    const box = e.currentTarget.getBoundingClientRect();
    return { x: ((e.clientX - box.left) / box.width) * width, y: ((e.clientY - box.top) / box.height) * height };
  }

  function click(e: React.MouseEvent<HTMLCanvasElement>) {
    const at = down.current;
    down.current = null;
    if (!at || Math.hypot(e.clientX - at.x, e.clientY - at.y) >= CLICK_PX) return;
    const { x, y } = logical(e);
    const found = hitAt(x, y + lift);
    if (found?.row === "shot") onFile(shots[found.index].name);
  }

  return (
    <Plot readout={readout}>
      <div ref={containerRef} className="records-line">
        <canvas
          ref={canvasRef}
          role="application"
          aria-label="The line from above"
          style={{ display: "block", cursor: hit?.row === "shot" ? "pointer" : undefined }}
          onMouseMove={(e) => setMouse(logical(e))}
          onMouseLeave={() => setMouse(null)}
          onMouseDown={(e) => {
            down.current = { x: e.clientX, y: e.clientY };
          }}
          onClick={click}
        />
      </div>
    </Plot>
  );
}
