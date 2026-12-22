import { useEffect, useRef, useState } from "react";
import { COLOR_MAPS } from "./colormaps";
import { dispersionHeatmap } from "./dispersionHeatmap";
import { CANVAS_FONT, canvasPalette, useTheme } from "../theme";
import { nearestIndex, useCanvasHover } from "./useCanvasHover";
import { AXES, drawAxes, drawAxisTitles, drawColourBar } from "./plotDraw";
import { useContainerWidth } from "./useContainerWidth";
import { CLICK_PX, useZoom, visibleCells, type PlotRect } from "./useZoom";
import type { CanvasHoverPos } from "./useCanvasHover";
import { TOOL_CURSORS, type DragTool } from "../kit/plotBox";
import { ZoomSelection } from "./ZoomOverlay";
import { Plot } from "../kit/kit";
import { reading, type Readout } from "../kit/tips";
import { CURVE_COLORS, modeName, VELOCITY_AXES } from "./modes";
import type { SchemaDispersionImage as DispersionImage, SchemaWindowPicks as WindowPicks } from "../schema";
import { useLeastWidth, usePlotRoom } from "../kit/media";

// The top margin holds the colour bar.
const MARGIN_LEFT_PX = 60, MARGIN_RIGHT_PX = 16, MARGIN_TOP_PX = 30, MARGIN_BOTTOM_PX = 38;
const BASE_W = 716; // the drawing's width until its card is measured
const MIN_FIT_PLOT_H = 240; // the plot's height at least, in a popup's room (maxHeightPx) or a phone's
const FONT = CANVAS_FONT;

export function DispersionImageCanvas({
  image,
  picks,
  pendingPolygon = null,
  onLassoComplete,
  dragMode = "select",
  maxHeightPx,
}: {
  image: DispersionImage;
  /** The window's picks, drawn on its image. */
  picks: WindowPicks;
  pendingPolygon?: [number, number][] | null;
  // Without it the image has no lasso: a drag only zooms.
  onLassoComplete?: (polygon: [number, number][]) => void;
  /** What a drag does, with a lasso: the picking's tools (a box's tool in Visualization). */
  dragMode?: DragTool;
  /** The drawing's height at most (a popup's room; a phone's, the room between its bars, as well);
   * its plot never under MIN_FIT_PLOT_H. */
  maxHeightPx?: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const heatmapRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);
  const dragPointsRef = useRef<[number, number][]>([]);
  // While the mouse draws a lasso, it is followed on the whole window, as a zoom box's drag is:
  // out of the image the lasso runs along the image's border (clampedDataPoint), back in it goes
  // on, and a release anywhere closes it.
  const [lassoing, setLassoing] = useState(false);
  const lassoEnds = useRef<{ moved: (clientX: number, clientY: number) => void; released: () => void; dropped: () => void } | null>(null);
  useEffect(() => {
    lassoEnds.current = { moved: lassoMovedTo, released: onMouseUp, dropped: lassoDropped };
  });
  useEffect(() => {
    if (!lassoing) return;
    const onMove = (ev: MouseEvent) => {
      // The button let go unseen (a menu or a hold took the release, or another window): the
      // lasso dropped.
      if ((ev.buttons & 1) === 0) lassoEnds.current?.dropped();
      else lassoEnds.current?.moved(ev.clientX, ev.clientY);
    };
    const onUp = (ev: MouseEvent) => {
      if (ev.button === 0) lassoEnds.current?.released();
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [lassoing]);
  const theme = useTheme();
  const palette = canvasPalette(theme);
  const [containerRef, containerWidth] = useContainerWidth<HTMLDivElement>();
  // As wide as its card, the text at its own size; the height follows, within bounds.
  const TOTAL_W = Math.max(useLeastWidth(420), Math.round(containerWidth || BASE_W));
  const PLOT_W = TOTAL_W - MARGIN_LEFT_PX - MARGIN_RIGHT_PX;
  const mostH = Math.min(maxHeightPx ?? Infinity, usePlotRoom());
  const fitH = mostH === Infinity ? Infinity : Math.max(MIN_FIT_PLOT_H, mostH - MARGIN_TOP_PX - MARGIN_BOTTOM_PX);
  const PLOT_H = Math.round(Math.min(540, Math.max(360, PLOT_W * 0.6), fitH));
  const TOTAL_H = MARGIN_TOP_PX + PLOT_H + MARGIN_BOTTOM_PX;
  // The axis strips take the whole margins under and left of the plot.
  const PLOTS: PlotRect[] = [{ left: MARGIN_LEFT_PX, top: MARGIN_TOP_PX, width: PLOT_W, height: PLOT_H, xAxis: MARGIN_BOTTOM_PX, yAxis: MARGIN_LEFT_PX }];
  const scale = 1;
  const lasso = dragMode === "lasso" && onLassoComplete !== undefined;
  // The pointer: the zoom's cursor, and what the image holds under it.
  const { pos: hoverPos, onMouseMove: onHoverMove, onMouseLeave: onHoverLeave, hoverAt } = useCanvasHover(scale);

  // The velocities' axis, as its title names it.
  const velocityAxis = VELOCITY_AXES[image.velocity_type];
  const minFrequencyHz = image.frequencies_hz[0], maxFrequencyHz = image.frequencies_hz[image.frequencies_hz.length - 1];
  const minVelocityMPerS = image.velocities_m_per_s[0], maxVelocityMPerS = image.velocities_m_per_s[image.velocities_m_per_s.length - 1];

  const zoom = useZoom({
    extent: { x: [minFrequencyHz, maxFrequencyHz], y: [minVelocityMPerS, maxVelocityMPerS] },
    plots: PLOTS,
    width: TOTAL_W,
    height: TOTAL_H,
    // With a lasso, the picking's tools choose (lasso, pointer, zoom); else its box's.
    tool: onLassoComplete !== undefined ? (dragMode === "lasso" ? "select" : dragMode) : undefined,
    canvas: canvasRef,
    onTouchPoint: hoverAt,
    fingerTool: lasso ? { start: lassoStarted, move: lassoMoved, end: onMouseUp, cancel: lassoDropped } : null,
  });
  // The frequencies and velocities on show: the whole image, or the zoom.
  const [viewMinFrequencyHz, viewMaxFrequencyHz] = zoom.view.x;
  const [viewMinVelocityMPerS, viewMaxVelocityMPerS] = zoom.view.y;

  const xOf = (frequencyHz: number) => MARGIN_LEFT_PX + ((frequencyHz - viewMinFrequencyHz) / (viewMaxFrequencyHz - viewMinFrequencyHz)) * PLOT_W;
  const yOf = (velocityMPerS: number) => MARGIN_TOP_PX + PLOT_H - ((velocityMPerS - viewMinVelocityMPerS) / (viewMaxVelocityMPerS - viewMinVelocityMPerS)) * PLOT_H;
  const frequencyHzAt = (px: number) => viewMinFrequencyHz + ((px - MARGIN_LEFT_PX) / PLOT_W) * (viewMaxFrequencyHz - viewMinFrequencyHz);
  const velocityMPerSAt = (py: number) => viewMinVelocityMPerS + ((MARGIN_TOP_PX + PLOT_H - py) / PLOT_H) * (viewMaxVelocityMPerS - viewMinVelocityMPerS);


  // build the heatmap once per image, at native (nf x nv) resolution
  useEffect(() => {
    heatmapRef.current = dispersionHeatmap(image.energies);
    draw();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [image, theme, scale, PLOT_W, PLOT_H]);

  function draw() {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const renderScale = dpr * scale;
    canvas.width = Math.round(TOTAL_W * renderScale);
    canvas.height = Math.round(TOTAL_H * renderScale);
    canvas.style.width = TOTAL_W * scale + "px";
    canvas.style.height = TOTAL_H * scale + "px";
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(renderScale, 0, 0, renderScale, 0, 0);
    ctx.clearRect(0, 0, TOTAL_W, TOTAL_H);

    // Everything in data units is clipped to the plot, which a zoom cuts through.
    ctx.save();
    ctx.beginPath();
    ctx.rect(MARGIN_LEFT_PX, MARGIN_TOP_PX, PLOT_W, PLOT_H);
    ctx.clip();

    const heatmap = heatmapRef.current;
    if (heatmap && heatmap.width > 0 && heatmap.height > 0) {
      // Only the heatmap's cells on show, scaled to the plot, each cell centred on its sample:
      // its columns' edges half a step either side of the frequencies, from fMin - df/2 to
      // fMax + df/2, its rows' from vMax + dv/2 (top) down to vMin - dv/2. Edges on the first
      // and last samples would draw the image up to half a cell off its picks: on a steep
      // branch, a ridge seemingly beside its curve.
      const frequencyCount = heatmap.width, velocityCount = heatmap.height;
      const halfFrequencyStepHz = frequencyCount > 1 ? (maxFrequencyHz - minFrequencyHz) / (frequencyCount - 1) / 2 : 0.5;
      const halfVelocityStepMPerS = velocityCount > 1 ? (maxVelocityMPerS - minVelocityMPerS) / (velocityCount - 1) / 2 : 0.5;
      const edgeMinFrequencyHz = minFrequencyHz - halfFrequencyStepHz, edgeMaxFrequencyHz = maxFrequencyHz + halfFrequencyStepHz;
      const edgeMinVelocityMPerS = minVelocityMPerS - halfVelocityStepMPerS, edgeMaxVelocityMPerS = maxVelocityMPerS + halfVelocityStepMPerS;
      const [firstColumn, endColumn] = visibleCells(frequencyCount, edgeMinFrequencyHz, edgeMaxFrequencyHz, viewMinFrequencyHz, viewMaxFrequencyHz);
      const [firstRow, endRow] = visibleCells(velocityCount, edgeMaxVelocityMPerS, edgeMinVelocityMPerS, viewMinVelocityMPerS, viewMaxVelocityMPerS);
      if (endColumn > firstColumn && endRow > firstRow) {
        const edgeFrequencyHz = (column: number) => edgeMinFrequencyHz + (column / frequencyCount) * (edgeMaxFrequencyHz - edgeMinFrequencyHz);
        const edgeVelocityMPerS = (row: number) => edgeMaxVelocityMPerS - (row / velocityCount) * (edgeMaxVelocityMPerS - edgeMinVelocityMPerS);
        const imageLeft = xOf(edgeFrequencyHz(firstColumn)), imageRight = xOf(edgeFrequencyHz(endColumn));
        const imageTop = yOf(edgeVelocityMPerS(firstRow)), imageBottom = yOf(edgeVelocityMPerS(endRow));
        ctx.drawImage(heatmap, firstColumn, firstRow, endColumn - firstColumn, endRow - firstRow, imageLeft, imageTop, imageRight - imageLeft, imageBottom - imageTop);
      }
    }

    // Where the checks' flags start: v = f * wavelength, clipped to the velocity axis. Below
    // min_wavelength_m (two spacings) picks may be aliased; above max_wavelength_m (sigpipe's
    // reach, max_wavelength_in_window_lengths window lengths) they lie beyond the window's reach.
    const wavelengthLabels: { x: number; y: number; text: string }[] = [];
    function drawWavelengthBound(wavelengthM: number | null, labelText: string) {
      if (!ctx || wavelengthM === null) return;
      ctx.save();
      ctx.strokeStyle = "#999999";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([6, 4]);
      ctx.beginPath();
      let started = false;
      let lastPoint: [number, number] | null = null;
      image.frequencies_hz.forEach((frequencyHz) => {
        const velocityMPerS = frequencyHz * wavelengthM;
        if (velocityMPerS < minVelocityMPerS || velocityMPerS > maxVelocityMPerS) {
          started = false;
          return;
        }
        const x = xOf(frequencyHz);
        const y = yOf(velocityMPerS);
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
        // labelled at its last point on show
        if (frequencyHz >= viewMinFrequencyHz && frequencyHz <= viewMaxFrequencyHz && velocityMPerS >= viewMinVelocityMPerS && velocityMPerS <= viewMaxVelocityMPerS) lastPoint = [x, y];
      });
      ctx.stroke();
      ctx.restore();
      if (lastPoint) wavelengthLabels.push({ x: lastPoint[0], y: lastPoint[1], text: labelText });
    }
    drawWavelengthBound(picks.min_wavelength_m, "λmin");
    drawWavelengthBound(picks.max_wavelength_m, "λmax");

    // curves
    picks.curves.forEach((curve, i) => {
      const color = CURVE_COLORS[i % CURVE_COLORS.length];

      // error bar whiskers, drawn under the curve line
      if (curve.velocity_stds_m_per_s) {
        ctx.strokeStyle = color;
        ctx.lineWidth = 1;
        ctx.globalAlpha = 0.6;
        curve.frequencies_hz.forEach((frequencyHz, k) => {
          const velocityStdMPerS = curve.velocity_stds_m_per_s?.[k];
          if (velocityStdMPerS == null) return;
          const x = xOf(frequencyHz);
          const yTop = yOf(curve.velocities_m_per_s[k] + velocityStdMPerS);
          const yBot = yOf(curve.velocities_m_per_s[k] - velocityStdMPerS);
          ctx.beginPath();
          ctx.moveTo(x, yTop);
          ctx.lineTo(x, yBot);
          ctx.stroke();
        });
        ctx.globalAlpha = 1;
      }

      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      curve.frequencies_hz.forEach((frequencyHz, k) => {
        const x = xOf(frequencyHz);
        const y = yOf(curve.velocities_m_per_s[k]);
        if (k === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    });

    // in-progress or pending lasso
    const polygon = draggingRef.current ? dragPointsRef.current : pendingPolygon;
    if (polygon && polygon.length > 1) {
      ctx.save();
      ctx.strokeStyle = "#00e0ff";
      ctx.fillStyle = "rgba(0,224,255,0.15)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash(draggingRef.current ? [] : [4, 3]);
      ctx.beginPath();
      polygon.forEach(([frequencyHz, velocityMPerS], k) => {
        const x = xOf(frequencyHz);
        const y = yOf(velocityMPerS);
        if (k === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
    ctx.restore();

    wavelengthLabels.forEach(({ x, y, text }) => {
      ctx.save();
      ctx.font = FONT;
      ctx.fillStyle = "#999999";
      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText(text, x - 4, y - 2);
      ctx.restore();
    });

    // The colour bar above the image, on its right: the amplitude (normalized per frequency) in the
    // colours the heatmap gives it (its square's).
    drawColourBar(ctx, PLOTS[0], (t) => COLOR_MAPS.dispersion_energy(t ** 2), "Amplitude (normalized per frequency)", ["0", "1"], palette);

    drawAxes(ctx, PLOTS[0], { view: [viewMinFrequencyHz, viewMaxFrequencyHz], at: xOf }, { view: [viewMinVelocityMPerS, viewMaxVelocityMPerS], at: yOf }, palette);
    drawAxisTitles(ctx, PLOTS[0], TOTAL_H, { x: AXES.frequency, y: velocityAxis }, palette.title);
  }

  useEffect(() => {
    draw();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pendingPolygon, image, picks, theme, scale, viewMinFrequencyHz, viewMaxFrequencyHz, viewMinVelocityMPerS, viewMaxVelocityMPerS, TOTAL_W, TOTAL_H, PLOT_W, PLOT_H]);

  function clampedDataPoint(offsetX: number, offsetY: number): [number, number] {
    // offsetX/Y are in displayed CSS pixels; rescale to the logical
    // coordinate space (TOTAL_W x TOTAL_H) the drawing code above uses,
    // since the canvas is displayed smaller than that when its container
    // is narrower than TOTAL_W.
    const canvas = canvasRef.current;
    const scaleX = canvas && canvas.clientWidth ? TOTAL_W / canvas.clientWidth : 1;
    const scaleY = canvas && canvas.clientHeight ? TOTAL_H / canvas.clientHeight : 1;
    return clampedDataPointAt(offsetX * scaleX, offsetY * scaleY);
  }

  /** A point of the drawing (logical px) held within the plot, in data units through the view on
   * show: the same (frequency, velocity) polygon whatever the zoom. */
  function clampedDataPointAt(x: number, y: number): [number, number] {
    const px = Math.min(Math.max(x, MARGIN_LEFT_PX), MARGIN_LEFT_PX + PLOT_W);
    const py = Math.min(Math.max(y, MARGIN_TOP_PX), MARGIN_TOP_PX + PLOT_H);
    return [frequencyHzAt(px), velocityMPerSAt(py)];
  }

  // A finger's lasso (a touch screen's), as the mouse's: begun where it lands, drawn as it moves,
  // closed as it lifts (onMouseUp), dropped as a second finger lands.
  function lassoStarted(pos: CanvasHoverPos) {
    draggingRef.current = true;
    dragPointsRef.current = [clampedDataPointAt(pos.x, pos.y)];
  }
  function lassoMoved(pos: CanvasHoverPos) {
    if (!draggingRef.current) return;
    dragPointsRef.current.push(clampedDataPointAt(pos.x, pos.y));
    draw();
  }
  function lassoDropped() {
    setLassoing(false);
    draggingRef.current = false;
    dragPointsRef.current = [];
    draw();
  }

  // A lasso within a few pixels is a click (a double-click's, say), which
  // keeps the pending lasso.
  function isClick(polygon: [number, number][]) {
    const pixelXs = polygon.map(([frequencyHz]) => xOf(frequencyHz));
    const pixelYs = polygon.map(([, velocityMPerS]) => yOf(velocityMPerS));
    const widthPx = (Math.max(...pixelXs) - Math.min(...pixelXs)) * scale;
    const heightPx = (Math.max(...pixelYs) - Math.min(...pixelYs)) * scale;
    return widthPx < CLICK_PX && heightPx < CLICK_PX;
  }

  function onMouseDown(e: React.MouseEvent<HTMLCanvasElement>) {
    // Along an axis's tick labels, a zoom of that axis, as with every tool.
    if (zoom.axisAt(hoverPos)) {
      zoom.onMouseDown(e);
      return;
    }
    // The left button's alone: the middle one moves the image, as on every plot.
    if (e.button !== 0) {
      zoom.onMouseDown(e);
      return;
    }
    // No text selection while drawing, nor the browser's drag of one the image is in (a
    // see-through copy following the pointer, the lasso then given no more moves).
    e.preventDefault();
    draggingRef.current = true;
    dragPointsRef.current = [clampedDataPoint(e.nativeEvent.offsetX, e.nativeEvent.offsetY)];
    setLassoing(true);
  }

  // The mouse's lasso at a point of the window (client px), wherever it is.
  function lassoMovedTo(clientX: number, clientY: number) {
    const canvas = canvasRef.current;
    if (!draggingRef.current || !canvas) return;
    const box = canvas.getBoundingClientRect();
    dragPointsRef.current.push(clampedDataPoint(clientX - box.left, clientY - box.top));
    draw();
  }

  function onMouseUp() {
    setLassoing(false);
    if (!draggingRef.current) return;
    draggingRef.current = false;
    const polygon = dragPointsRef.current;
    dragPointsRef.current = [];
    if (polygon.length >= 3 && !isClick(polygon)) onLassoComplete?.(polygon);
    draw();
  }

  // What the image reads at (f, v): the frequency, the velocity (with its pick's ± where given),
  // the amplitude as drawn (a fraction of its frequency's peak, where there is one) and the
  // wavelength.
  const values = (frequencyHz: number, velocityMPerS: number, velocityStdMPerS: number | null = null): string[] => {
    const column = image.energies[nearestIndex(image.frequencies_hz, frequencyHz)] ?? [];
    const peak = column.reduce((most, value) => Math.max(most, value), 0);
    const value = column[nearestIndex(image.velocities_m_per_s, velocityMPerS)];
    const wavelengthM = velocityMPerS / frequencyHz;
    return [
      reading(AXES.frequency, frequencyHz.toFixed(1)),
      reading(velocityAxis, `${velocityMPerS.toFixed(0)}${velocityStdMPerS !== null ? ` ± ${velocityStdMPerS.toFixed(0)}` : ""}`),
      ...(peak > 0 && value !== undefined ? [reading("Amplitude", (value / peak).toFixed(2))] : []),
      reading(AXES.wavelength, `${+wavelengthM.toFixed(wavelengthM < 10 ? 2 : 1)}`),
    ];
  };

  // What the pointer reads on the image: over a λ line, how the checks define it; over a pick,
  // its curve's; else the image's values there.
  const readout = ((): Readout | null => {
    if (!hoverPos) return null;
    const { x, y } = hoverPos;
    if (x < MARGIN_LEFT_PX || x > MARGIN_LEFT_PX + PLOT_W || y < MARGIN_TOP_PX || y > MARGIN_TOP_PX + PLOT_H) return null;
    const near = (wavelengthM: number | null) => {
      if (wavelengthM === null) return false;
      // Pixels from the line v = f λ, across it or along it, whichever is shorter.
      const across = Math.abs(yOf(frequencyHzAt(x) * wavelengthM) - y);
      const along = Math.abs(xOf(velocityMPerSAt(y) / wavelengthM) - x);
      return Math.min(across, along) <= 6;
    };
    // A λ line's point under the pointer: its frequency, and the velocity there on the line.
    const onLine = (wavelengthM: number) => values(frequencyHzAt(x), frequencyHzAt(x) * wavelengthM);
    if (picks.min_wavelength_m !== null && near(picks.min_wavelength_m)) return ["λmin (2 receiver spacings)", ...onLine(picks.min_wavelength_m)];
    if (picks.max_wavelength_m !== null && near(picks.max_wavelength_m)) return [`λmax (${picks.max_wavelength_in_window_lengths} window lengths)`, ...onLine(picks.max_wavelength_m)];
    let pick: { label: string; frequencyHz: number; velocityMPerS: number; velocityStdMPerS: number | null; distancePx: number } | null = null;
    for (const curve of picks.curves) {
      for (let k = 0; k < curve.frequencies_hz.length; k++) {
        const distancePx = Math.hypot(xOf(curve.frequencies_hz[k]) - x, yOf(curve.velocities_m_per_s[k]) - y);
        if (distancePx <= 6 && (!pick || distancePx < pick.distancePx)) {
          pick = {
            label: modeName(curve.wave_type, curve.mode),
            frequencyHz: curve.frequencies_hz[k],
            velocityMPerS: curve.velocities_m_per_s[k],
            velocityStdMPerS: curve.velocity_stds_m_per_s?.[k] ?? null,
            distancePx: distancePx,
          };
        }
      }
    }
    if (pick) return [`Picked ${pick.label}`, ...values(pick.frequencyHz, pick.velocityMPerS, pick.velocityStdMPerS)];
    return values(frequencyHzAt(x), velocityMPerSAt(y));
  })();

  // The picked curves named in the foot, as every plot's legend: each mark its line on the image's
  // dark, as it shows over a ridge.
  const legend = picks.curves.map((curve, i) => (
    <span key={i}>
      <i className="on-image" style={{ color: CURVE_COLORS[i % CURVE_COLORS.length] }} />
      {modeName(curve.wave_type, curve.mode)}
    </span>
  ));

  return (
    <Plot readout={readout} legend={legend}>
      <div ref={containerRef} style={{ width: "100%", position: "relative" }}>
        <canvas
          ref={canvasRef}
          style={{
            cursor: lasso && !zoom.axisAt(hoverPos) ? TOOL_CURSORS.lasso : zoom.cursorAt(hoverPos),
            touchAction: zoom.touchAction ?? "none",
            display: "block",
            height: TOTAL_H * scale,
          }}
          onMouseDown={lasso ? onMouseDown : zoom.onMouseDown}
          onMouseMove={onHoverMove}
          onMouseLeave={onHoverLeave}
        />
        <ZoomSelection box={zoom.selection} />
      </div>
    </Plot>
  );
}
