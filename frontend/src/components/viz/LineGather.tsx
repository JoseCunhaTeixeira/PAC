import { useEffect, useMemo, useRef, useState } from "react";
import { CANVAS_FONT, canvasPalette, useTheme } from "../../theme";
import { useContainerWidth } from "../useContainerWidth";
import { niceTicks, type PlotRect, type Range, tickDecimals, useZoom } from "../useZoom";
import { ZoomSelection } from "../ZoomOverlay";
import { TipLines } from "../HoverTooltip";
import type { Tip } from "../tips";
import { num } from "./format";
import { alongLine } from "./line";
import { vizPalette } from "./palette";

// A record's traces as wiggles, each at its receiver's position along the line, under the line
// plot and aligned with it (the same margins, the same zoom along the line): the shot a star
// above its position, the traces the windows left out grey. Time runs down. A computing page's
// muting shows on it too: what it removes of each trace veiled, its tapers half-veiled; and a
// shot's waves played beside it, the time of the frame shown, a line across.

export interface GatherData {
  positions_m: number[]; // each trace's receiver, m along the line
  source_position_m: number | null;
  time_step_s: number; // s between samples
  traces: number[][]; // normalized: the largest |value| 1
  excluded: number[]; // traces left out of the windows
}

/** A muting to preview: each trace kept from the later of `minTime` and its offset over
 * `maxVelocity` to the earlier of `maxTime` and its offset over `minVelocity` (0: no limit),
 * tapered over `taperDuration` seconds inside. */
export interface MuteOverlay {
  offsetsM: number[]; // each trace's distance from the shot, m
  minTimeS: number;
  maxTimeS: number;
  minVelocityMPerS: number; // 0: none
  maxVelocityMPerS: number; // 0: none
  pulseDurationS?: number; // s kept after the slowest arrival: the shot's pulse
  taperDurationS: number;
  /** The trigger's shift, s: the mute measured on the shifted record (a late trigger drops the
   * record's first `shift` seconds, an early one its last). */
  shift?: number;
}

/** What `mute` keeps of trace `i`: [from, to] in seconds of the record as recorded (to < from:
 * nothing). */
function kept(mute: MuteOverlay, i: number): [number, number] {
  const offsetM = mute.offsetsM[i] ?? 0;
  const shift = mute.shift ?? 0;
  const from = Math.max(mute.minTimeS, mute.maxVelocityMPerS > 0 ? offsetM / mute.maxVelocityMPerS : 0) + shift;
  const to =
    Math.min(mute.maxTimeS, mute.minVelocityMPerS > 0 ? offsetM / mute.minVelocityMPerS + (mute.pulseDurationS ?? 0) : Infinity) + shift;
  return [Math.max(0, from), to];
}

const MARGIN_LEFT_PX = 84;
const MARGIN_RIGHT_PX = 16;
const MARGIN_TOP_PX = 26;
const MARGIN_BOTTOM_PX = 46; // the ticks' values, then the axis's title

export function LineGather({
  data,
  extent,
  xZoom,
  onXZoom,
  height = 440,
  mute,
  gain = 1,
  onGain,
  timeS = null,
}: {
  data: GatherData;
  /** The line's extent along x, as the line plot has it. */
  extent: Range;
  /** The zoom along the line, shared with the line plot; null for the whole line. */
  xZoom: Range | null;
  onXZoom: (x: Range | null) => void;
  height?: number;
  /** A muting to preview over the record. */
  mute?: MuteOverlay;
  /** The traces' scale, which Ctrl and the wheel change (`onGain`: larger up, smaller down);
   * without `onGain`, Ctrl and the wheel zoom as the wheel does. */
  gain?: number;
  onGain?: (gain: number) => void;
  /** A time marked across the traces (s in the record: the frame of a shot's waves shown), moved
   * without drawing them again; null: none. */
  timeS?: number | null;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  const axes = canvasPalette(theme);
  const palette = vizPalette(theme);
  const [containerRef, containerWidth] = useContainerWidth<HTMLDivElement>();
  const width = Math.max(320, Math.floor(containerWidth || 800));
  const plotW = width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX;
  const plotH = height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX;
  const [mouse, setMouse] = useState<{ x: number; y: number } | null>(null);
  const samples = data.traces[0]?.length ?? 0;
  const durationS = Math.max(data.time_step_s * Math.max(samples - 1, 1), 1e-6);
  // The whole record first; the wheel and the box's tools zoom, Ctrl and the wheel scale the
  // traces.
  const [ownY, setOwnY] = useState<Range | null>(null);
  const full = useMemo(() => ({ x: extent, y: [0, durationS] as Range }), [extent, durationS]);
  const plots: PlotRect[] = [{ left: MARGIN_LEFT_PX, top: MARGIN_TOP_PX, width: plotW, height: plotH, xAxis: MARGIN_BOTTOM_PX, yAxis: MARGIN_LEFT_PX }];
  const zoom = useZoom({
    extent: full,
    plots,
    width,
    height,
    yDown: true,
    link: alongLine(xZoom, onXZoom, ownY, setOwnY, full),
    canvas: canvasRef,
    onScaleWheel: onGain && ((factor) => onGain(Math.min(50, Math.max(0.05, gain / factor)))),
  });
  const [viewMinPositionM, viewMaxPositionM] = zoom.view.x;
  const [viewStartTimeS, viewEndTimeS] = zoom.view.y;
  const excluded = useMemo(() => new Set(data.excluded), [data.excluded]);

  // The trace under the pointer, or the sensor over the plot: its receiver, highlighted.
  const pointed = useMemo(() => {
    if (!mouse || mouse.x < MARGIN_LEFT_PX || mouse.x > MARGIN_LEFT_PX + plotW || mouse.y < 0 || mouse.y > MARGIN_TOP_PX + plotH) return null;
    const pointerPositionM = viewMinPositionM + ((mouse.x - MARGIN_LEFT_PX) / plotW) * (viewMaxPositionM - viewMinPositionM);
    let best = -1;
    data.positions_m.forEach((positionM, i) => {
      if (best < 0 || Math.abs(positionM - pointerPositionM) < Math.abs(data.positions_m[best] - pointerPositionM)) best = i;
    });
    return best < 0 ? null : best;
  }, [mouse, plotW, plotH, viewMinPositionM, viewMaxPositionM, data]);

  const hover = useMemo((): Tip | null => {
    if (pointed === null || !mouse) return null;
    const positionM = data.positions_m[pointed];
    const notes: string[] = [];
    if (data.source_position_m !== null) notes.push(`${num(Math.abs(positionM - data.source_position_m), 4)} m from the shot`);
    if (excluded.has(pointed)) notes.push("left out of the windows");
    // In the plot, the time under the pointer, and whether the muting removes it.
    let timeText = "";
    if (mouse.y >= MARGIN_TOP_PX) {
      const timeS = viewStartTimeS + ((mouse.y - MARGIN_TOP_PX) / plotH) * (viewEndTimeS - viewStartTimeS);
      timeText = `; ${num(timeS * 1000, 4)} ms`;
      if (mute) {
        const [from, to] = kept(mute, pointed);
        if (timeS < from || timeS > to) notes.push("muted");
      }
    }
    return { title: `Receiver ${pointed + 1}`, values: `${num(positionM, 4)} m${timeText}`, notes };
  }, [pointed, mouse, plotH, viewStartTimeS, viewEndTimeS, data, excluded, mute]);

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
    const xOf = (positionM: number) => MARGIN_LEFT_PX + ((positionM - viewMinPositionM) / (viewMaxPositionM - viewMinPositionM)) * plotW;
    const yOf = (timeS: number) => MARGIN_TOP_PX + ((timeS - viewStartTimeS) / (viewEndTimeS - viewStartTimeS)) * plotH;

    // Each trace's half-width: under half the tightest spacing on screen.
    let gap = Infinity;
    const sorted = [...data.positions_m].sort((a, b) => a - b);
    for (let i = 1; i < sorted.length; i++) gap = Math.min(gap, sorted[i] - sorted[i - 1]);
    const amplitude = Math.max(2, Math.min(40, ((Number.isFinite(gap) ? gap : 1) / (viewMaxPositionM - viewMinPositionM)) * plotW * 0.9));
    const first = Math.max(0, Math.floor(viewStartTimeS / data.time_step_s));
    const last = Math.min(samples - 1, Math.ceil(viewEndTimeS / data.time_step_s));
    const scale = amplitude * gain;

    ctx.save();
    ctx.beginPath();
    ctx.rect(MARGIN_LEFT_PX, MARGIN_TOP_PX, plotW, plotH);
    ctx.clip();
    const ink = theme === "dark" ? "#e6e6ea" : "#1c1c20";
    data.traces.forEach((trace, i) => {
      const base = xOf(data.positions_m[i]);
      if (base < MARGIN_LEFT_PX - amplitude || base > MARGIN_LEFT_PX + plotW + amplitude) return;
      const out = excluded.has(i);
      // Positive lobes filled (variable area), the whole wiggle stroked.
      if (!out) {
        ctx.fillStyle = ink;
        ctx.beginPath();
        ctx.moveTo(base, yOf(first * data.time_step_s));
        for (let j = first; j <= last; j++) ctx.lineTo(base + Math.max(0, trace[j]) * scale, yOf(j * data.time_step_s));
        ctx.lineTo(base, yOf(last * data.time_step_s));
        ctx.closePath();
        ctx.fill();
      }
      ctx.strokeStyle = out ? palette.status.fail : ink;
      ctx.globalAlpha = out ? 0.55 : 1;
      ctx.lineWidth = out ? 1 : 0.7;
      ctx.beginPath();
      for (let j = first; j <= last; j++) {
        const px = base + trace[j] * scale;
        const py = yOf(j * data.time_step_s);
        if (j === first) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
    });

    // The muting: what it removes veiled, trace by trace, its tapers half-veiled; each veil one
    // shape, its traces' slots overlapping a little, so that no seam shows between them.
    if (mute) {
      const slot = Math.max(2, ((Number.isFinite(gap) ? gap : 1) / (viewMaxPositionM - viewMinPositionM)) * plotW);
      const end = (samples - 1) * data.time_step_s;
      const veil = new Path2D();
      const half = new Path2D();
      const band = (path: Path2D, left: number, from: number, to: number) =>
        path.rect(left, yOf(from), slot + 1, yOf(to) - yOf(from));
      data.positions_m.forEach((positionM, i) => {
        const left = xOf(positionM) - slot / 2 - 0.5;
        const [from, to] = kept(mute, i);
        if (to <= from) {
          band(veil, left, 0, end);
          return;
        }
        band(veil, left, 0, from);
        if (to < end) band(veil, left, to, end);
        const taper = Math.min(mute.taperDurationS, (Math.min(to, end) - from) / 2);
        if (taper > 0) {
          band(half, left, from, from + taper);
          if (to < end) band(half, left, to - taper, to);
        }
      });
      ctx.fillStyle = theme === "dark" ? "rgba(33, 40, 51, 0.82)" : "rgba(214, 219, 227, 0.82)";
      ctx.fill(veil);
      ctx.fillStyle = theme === "dark" ? "rgba(33, 40, 51, 0.45)" : "rgba(214, 219, 227, 0.45)";
      ctx.fill(half);
    }
    ctx.restore();

    // Above the plot: the receivers (left-out ones red, the one pointed at bigger and darker)
    // and the shot.
    ctx.save();
    ctx.beginPath();
    ctx.rect(MARGIN_LEFT_PX - 8, 0, plotW + 16, MARGIN_TOP_PX);
    ctx.clip();
    data.positions_m.forEach((positionM, i) => {
      const x = xOf(positionM);
      const on = i === pointed;
      const r = on ? 5 : 3.5;
      ctx.fillStyle = excluded.has(i) ? palette.status.fail : on ? palette.ink : palette.muted;
      ctx.beginPath();
      ctx.moveTo(x - r, MARGIN_TOP_PX - 4 - r * 1.7);
      ctx.lineTo(x + r, MARGIN_TOP_PX - 4 - r * 1.7);
      ctx.lineTo(x, MARGIN_TOP_PX - 4);
      ctx.closePath();
      ctx.fill();
    });
    if (data.source_position_m !== null) {
      const x = xOf(data.source_position_m);
      ctx.fillStyle = palette.series;
      ctx.beginPath();
      for (let k = 0; k < 10; k++) {
        const radius = k % 2 === 0 ? 7 : 3.2;
        const angle = -Math.PI / 2 + (k * Math.PI) / 5;
        const px = x + radius * Math.cos(angle);
        const py = 10 + radius * Math.sin(angle);
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.closePath();
      ctx.fill();
    }
    ctx.restore();

    // Axes: position along the line, time down.
    ctx.strokeStyle = axes.axis;
    ctx.lineWidth = 1;
    ctx.strokeRect(MARGIN_LEFT_PX + 0.5, MARGIN_TOP_PX + 0.5, plotW - 1, plotH - 1);
    ctx.font = CANVAS_FONT;
    ctx.fillStyle = axes.tick;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const positionTicksM = niceTicks(viewMinPositionM, viewMaxPositionM, Math.max(3, Math.floor(plotW / 90)));
    const positionDecimals = tickDecimals((viewMaxPositionM - viewMinPositionM) / 8);
    for (const tickPositionM of positionTicksM) {
      const x = xOf(tickPositionM);
      if (x < MARGIN_LEFT_PX - 1 || x > MARGIN_LEFT_PX + plotW + 1) continue;
      ctx.beginPath();
      ctx.moveTo(x, MARGIN_TOP_PX + plotH);
      ctx.lineTo(x, MARGIN_TOP_PX + plotH + 4);
      ctx.stroke();
      ctx.fillText(tickPositionM.toFixed(positionDecimals), x, MARGIN_TOP_PX + plotH + 6);
    }
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const timeTicksS = niceTicks(viewStartTimeS, viewEndTimeS, Math.max(3, Math.floor(plotH / 55)));
    const timeDecimals = tickDecimals((viewEndTimeS - viewStartTimeS) / 6);
    for (const tickTimeS of timeTicksS) {
      const y = yOf(tickTimeS);
      if (y < MARGIN_TOP_PX - 1 || y > MARGIN_TOP_PX + plotH + 1) continue;
      ctx.beginPath();
      ctx.moveTo(MARGIN_LEFT_PX - 4, y);
      ctx.lineTo(MARGIN_LEFT_PX, y);
      ctx.stroke();
      ctx.fillText(tickTimeS.toFixed(timeDecimals), MARGIN_LEFT_PX - 7, y);
    }
    // The axes' titles, alike: position under, time left.
    ctx.font = CANVAS_FONT;
    ctx.fillStyle = axes.title;
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText("Position (m)", MARGIN_LEFT_PX + plotW / 2, height - 6);
    ctx.save();
    ctx.translate(18, MARGIN_TOP_PX + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("Time (s)", 0, 0);
    ctx.restore();
  }, [data, width, height, plotW, plotH, viewMinPositionM, viewMaxPositionM, viewStartTimeS, viewEndTimeS, samples, excluded, axes, palette, theme, mute, pointed, gain]);

  return (
    <div ref={containerRef} style={{ position: "relative", width: "100%" }}>
      <canvas
        ref={canvasRef}
        style={{ display: "block", height, cursor: zoom.cursorAt(mouse) }}
        onMouseMove={(e) => {
          const box = e.currentTarget.getBoundingClientRect();
          setMouse({ x: ((e.clientX - box.left) / box.width) * width, y: ((e.clientY - box.top) / box.height) * height });
        }}
        onMouseLeave={() => setMouse(null)}
        onMouseDown={zoom.onMouseDown}
      />
      <ZoomSelection box={zoom.selection} />
      {timeS !== null && timeS >= viewStartTimeS && timeS <= viewEndTimeS && (
        <div
          className="viz-gather-time"
          aria-hidden="true"
          style={{
            left: MARGIN_LEFT_PX,
            width: plotW,
            top: MARGIN_TOP_PX + ((timeS - viewStartTimeS) / (viewEndTimeS - viewStartTimeS)) * plotH,
          }}
        />
      )}
      {hover && mouse && (
        <div
          className="viz-tooltip"
          style={mouse.x > width * 0.6 ? { right: width - mouse.x + 14, top: mouse.y + 14 } : { left: mouse.x + 14, top: mouse.y + 14 }}
        >
          <TipLines tip={hover} />
        </div>
      )}
    </div>
  );
}
