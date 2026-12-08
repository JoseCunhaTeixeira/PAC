import { useEffect, useMemo, useRef } from "react";
import { gistSternR } from "./colormaps";
import { dispersionHeatmap } from "./dispersionHeatmap";
import { CANVAS_FONT, canvasPalette, useTheme } from "../theme";
import { nearestIndex, useCanvasHover } from "./useCanvasHover";
import { useContainerWidth } from "./useContainerWidth";
import { CLICK_PX, evenTicks, tickDecimals, useZoom, visibleCells, type PlotRect } from "./useZoom";
import type { DragTool } from "./plotBox";
import { ZoomSelection } from "./ZoomOverlay";
import { HoverTooltip } from "./HoverTooltip";
import type { Tip } from "./tips";
import { modeName, VELOCITY_AXES, type VelocityType, type WaveType } from "./modes";

/** How a curve was picked: automatically ("auto") or by hand ("hand"). */
export type Origin = "auto" | "hand";

/** sigpipe's DispersionCurve, the fields drawn: a mode's curve, of one wave, by its velocity
 * type. */
export interface DispersionCurve {
  wave_type: WaveType;
  velocity_type: VelocityType;
  mode: number;
  frequencies_hz: number[];
  velocities_m_per_s: number[];
  velocity_stds_m_per_s: number[] | null;
}

/** sigpipe's DispersionImage, the fields drawn. */
export interface DispersionImage {
  /** energies[i][j] at frequencies[i] and velocities[j]. */
  energies: number[][];
  frequencies_hz: number[];
  velocities_m_per_s: number[];
  wave_type: WaveType;
  velocity_type: VelocityType;
}

/** A window's picks, beside its image (PAC's answer of its own): sigpipe's curves as saved, who
 * picked each (by its mode), and where the checks' flags start. */
export interface WindowPicks {
  curves: DispersionCurve[];
  picked_by: Record<number, Origin>;
  /** Under it the aliasing zone; null for an unknown geometry. */
  min_wavelength_m: number | null;
  /** Over it, beyond the window's reach. */
  max_wavelength_m: number | null;
}

// The top margin holds the colour bar.
const MARGIN_LEFT_PX = 60, MARGIN_RIGHT_PX = 16, MARGIN_TOP_PX = 30, MARGIN_BOTTOM_PX = 38;
const LEGEND_W = 120, LEGEND_H = 8;
const BASE_W = 716; // the drawing's width until its card is measured
const FONT = CANVAS_FONT;

const CURVE_COLORS = ["#ffffff", "#ff5050", "#50ff90", "#ffd24d", "#5ab8ff", "#ff8cf0"];

export function DispersionImageCanvas({
  image,
  picks,
  pendingPolygon = null,
  onLassoComplete,
  dragMode = "pan",
}: {
  image: DispersionImage;
  /** The window's picks, drawn on its image. */
  picks: WindowPicks;
  pendingPolygon?: [number, number][] | null;
  // Without it the image has no lasso: a drag only zooms.
  onLassoComplete?: (polygon: [number, number][]) => void;
  /** What a drag does, with a lasso: the picking's tools (a box's tool in Visualization). */
  dragMode?: DragTool;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const heatmapRef = useRef<HTMLCanvasElement | null>(null);
  const draggingRef = useRef(false);
  const dragPointsRef = useRef<[number, number][]>([]);
  const theme = useTheme();
  const palette = canvasPalette(theme);
  const [containerRef, containerWidth] = useContainerWidth<HTMLDivElement>();
  // As wide as its card, the text at its own size; the height follows, within bounds.
  const TOTAL_W = Math.max(420, Math.round(containerWidth || BASE_W));
  const PLOT_W = TOTAL_W - MARGIN_LEFT_PX - MARGIN_RIGHT_PX;
  const PLOT_H = Math.round(Math.min(540, Math.max(360, PLOT_W * 0.6)));
  const TOTAL_H = MARGIN_TOP_PX + PLOT_H + MARGIN_BOTTOM_PX;
  // The axis strips take the whole margins under and left of the plot.
  const PLOTS: PlotRect[] = [{ left: MARGIN_LEFT_PX, top: MARGIN_TOP_PX, width: PLOT_W, height: PLOT_H, xAxis: MARGIN_BOTTOM_PX, yAxis: MARGIN_LEFT_PX }];
  const scale = 1;
  const lasso = dragMode === "lasso" && onLassoComplete !== undefined;
  // The pointer: the zoom's cursor, and what the image holds under it.
  const { pos: hoverPos, onMouseMove: onHoverMove, onMouseLeave: onHoverLeave } = useCanvasHover(scale);

  const minFrequencyHz = image.frequencies_hz[0], maxFrequencyHz = image.frequencies_hz[image.frequencies_hz.length - 1];
  const minVelocityMPerS = image.velocities_m_per_s[0], maxVelocityMPerS = image.velocities_m_per_s[image.velocities_m_per_s.length - 1];

  const zoom = useZoom({
    extent: { x: [minFrequencyHz, maxFrequencyHz], y: [minVelocityMPerS, maxVelocityMPerS] },
    plots: PLOTS,
    width: TOTAL_W,
    height: TOTAL_H,
    // With a lasso, the picking's tools choose (lasso, zoom, hand); else its box's.
    tool: onLassoComplete !== undefined ? (dragMode === "lasso" ? "pan" : dragMode) : undefined,
    canvas: canvasRef,
  });
  // The frequencies and velocities on show: the whole image, or the zoom.
  const [viewMinFrequencyHz, viewMaxFrequencyHz] = zoom.view.x;
  const [viewMinVelocityMPerS, viewMaxVelocityMPerS] = zoom.view.y;

  const xOf = (frequencyHz: number) => MARGIN_LEFT_PX + ((frequencyHz - viewMinFrequencyHz) / (viewMaxFrequencyHz - viewMinFrequencyHz)) * PLOT_W;
  const yOf = (velocityMPerS: number) => MARGIN_TOP_PX + PLOT_H - ((velocityMPerS - viewMinVelocityMPerS) / (viewMaxVelocityMPerS - viewMinVelocityMPerS)) * PLOT_H;
  const frequencyHzAt = (px: number) => viewMinFrequencyHz + ((px - MARGIN_LEFT_PX) / PLOT_W) * (viewMaxFrequencyHz - viewMinFrequencyHz);
  const velocityMPerSAt = (py: number) => viewMinVelocityMPerS + ((MARGIN_TOP_PX + PLOT_H - py) / PLOT_H) * (viewMaxVelocityMPerS - viewMinVelocityMPerS);

  // The colour bar's image: the amplitude (normalized per frequency) from 0 on the left, in the
  // colours the heatmap gives it (its square's, below).
  const legend = useMemo(() => {
    const legendCanvas = document.createElement("canvas");
    legendCanvas.width = 256;
    legendCanvas.height = 1;
    const legendContext = legendCanvas.getContext("2d");
    if (legendContext) {
      const data = legendContext.createImageData(256, 1);
      for (let px = 0; px < 256; px++) {
        const [r, g, b] = gistSternR((px / 255) ** 2);
        data.data.set([r, g, b, 255], px * 4);
      }
      legendContext.putImageData(data, 0, 0);
    }
    return legendCanvas;
  }, []);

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
    // min_wavelength_m (two spacings) picks may be aliased; above max_wavelength_m (three window
    // lengths) they lie beyond the window's reach.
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

    // The colour bar above the image, on its right.
    {
      const legendX = MARGIN_LEFT_PX + PLOT_W - LEGEND_W - 12;
      const legendY = (MARGIN_TOP_PX - LEGEND_H) / 2 - 2;
      ctx.drawImage(legend, 0, 0, legend.width, 1, legendX, legendY, LEGEND_W, LEGEND_H);
      ctx.strokeStyle = palette.axis;
      ctx.lineWidth = 1;
      ctx.strokeRect(legendX, legendY, LEGEND_W, LEGEND_H);
      ctx.font = FONT;
      ctx.textBaseline = "middle";
      ctx.fillStyle = palette.tick;
      ctx.textAlign = "right";
      ctx.fillText("0", legendX - 5, legendY + LEGEND_H / 2);
      ctx.textAlign = "left";
      ctx.fillText("1", legendX + LEGEND_W + 5, legendY + LEGEND_H / 2);
      ctx.fillStyle = palette.title;
      ctx.textAlign = "right";
      ctx.fillText("Amplitude (normalized per frequency)", legendX - 18, legendY + LEGEND_H / 2);
      ctx.textAlign = "left";
    }

    // legend
    ctx.font = FONT;
    ctx.textBaseline = "middle";
    picks.curves.forEach((curve, i) => {
      const entryY = MARGIN_TOP_PX + 14 + i * 17;
      ctx.fillStyle = CURVE_COLORS[i % CURVE_COLORS.length];
      ctx.fillRect(MARGIN_LEFT_PX + PLOT_W - 80, entryY - 4, 10, 8);
      ctx.fillStyle = palette.title;
      ctx.fillText(modeName(curve.wave_type, curve.mode), MARGIN_LEFT_PX + PLOT_W - 64, entryY);
    });

    // axes
    ctx.strokeStyle = palette.axis;
    ctx.lineWidth = 1;
    ctx.font = FONT;
    ctx.fillStyle = palette.tick;

    ctx.beginPath();
    ctx.moveTo(MARGIN_LEFT_PX, MARGIN_TOP_PX);
    ctx.lineTo(MARGIN_LEFT_PX, MARGIN_TOP_PX + PLOT_H);
    ctx.lineTo(MARGIN_LEFT_PX + PLOT_W, MARGIN_TOP_PX + PLOT_H);
    ctx.stroke();

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const velocityTickCount = 6;
    const velocityDecimals = tickDecimals((viewMaxVelocityMPerS - viewMinVelocityMPerS) / velocityTickCount);
    for (const velocityMPerS of evenTicks(viewMinVelocityMPerS, viewMaxVelocityMPerS, velocityTickCount)) {
      const y = yOf(velocityMPerS);
      ctx.beginPath();
      ctx.moveTo(MARGIN_LEFT_PX - 4, y);
      ctx.lineTo(MARGIN_LEFT_PX, y);
      ctx.stroke();
      ctx.fillText(velocityMPerS.toFixed(velocityDecimals), MARGIN_LEFT_PX - 7, y);
    }

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    const frequencyTickCount = 6;
    const frequencyDecimals = tickDecimals((viewMaxFrequencyHz - viewMinFrequencyHz) / frequencyTickCount);
    for (const frequencyHz of evenTicks(viewMinFrequencyHz, viewMaxFrequencyHz, frequencyTickCount)) {
      const x = xOf(frequencyHz);
      ctx.beginPath();
      ctx.moveTo(x, MARGIN_TOP_PX + PLOT_H);
      ctx.lineTo(x, MARGIN_TOP_PX + PLOT_H + 4);
      ctx.stroke();
      ctx.fillText(frequencyHz.toFixed(frequencyDecimals), x, MARGIN_TOP_PX + PLOT_H + 6);
    }

    ctx.fillStyle = palette.title;
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText("Frequency (Hz)", MARGIN_LEFT_PX + PLOT_W / 2, TOTAL_H - 4);
    ctx.save();
    ctx.translate(16, MARGIN_TOP_PX + PLOT_H / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText(VELOCITY_AXES[image.velocity_type], 0, 0);
    ctx.restore();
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
    const px = Math.min(Math.max(offsetX * scaleX, MARGIN_LEFT_PX), MARGIN_LEFT_PX + PLOT_W);
    const py = Math.min(Math.max(offsetY * scaleY, MARGIN_TOP_PX), MARGIN_TOP_PX + PLOT_H);
    // In data units, through the view on show: the same (frequency,
    // velocity) polygon whatever the zoom.
    return [frequencyHzAt(px), velocityMPerSAt(py)];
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
    draggingRef.current = true;
    dragPointsRef.current = [clampedDataPoint(e.nativeEvent.offsetX, e.nativeEvent.offsetY)];
  }

  function onMouseMove(e: React.MouseEvent<HTMLCanvasElement>) {
    onHoverMove(e);
    if (!draggingRef.current) return;
    dragPointsRef.current.push(clampedDataPoint(e.nativeEvent.offsetX, e.nativeEvent.offsetY));
    draw();
  }

  function onMouseUp() {
    if (!draggingRef.current) return;
    draggingRef.current = false;
    const polygon = dragPointsRef.current;
    dragPointsRef.current = [];
    if (polygon.length >= 3 && !isClick(polygon)) onLassoComplete?.(polygon);
    draw();
  }

  // The amplitude as drawn at (f, v): a share of its frequency's peak ("; 0.87"), or nothing.
  const amplitudeAt = (frequencyHz: number, velocityMPerS: number): string => {
    const column = image.energies[nearestIndex(image.frequencies_hz, frequencyHz)] ?? [];
    const peak = column.reduce((most, value) => Math.max(most, value), 0);
    const value = column[nearestIndex(image.velocities_m_per_s, velocityMPerS)];
    return peak > 0 && value !== undefined ? `; ${(value / peak).toFixed(2)}` : "";
  };

  // Over a λ line: how the checks define it, with its value.
  const wavelengthTip = ((): Tip | null => {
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
    const metres = (value: number) => `${+value.toFixed(value < 10 ? 2 : 1)} m`;
    // The line's point under the pointer: its frequency and velocity, and the wavelength.
    const onLine = (wavelengthM: number) => {
      const frequencyHz = frequencyHzAt(x);
      const velocityMPerS = frequencyHz * wavelengthM;
      return `${frequencyHz.toFixed(1)} Hz; ${velocityMPerS.toFixed(0)} m/s${amplitudeAt(frequencyHz, velocityMPerS)}; λ ${metres(wavelengthM)}`;
    };
    if (picks.min_wavelength_m !== null && near(picks.min_wavelength_m)) {
      const wavelengthM = picks.min_wavelength_m;
      return { title: "λmin", values: onLine(wavelengthM), notes: [`2 receiver spacings (${metres(wavelengthM / 2)})`] };
    }
    if (picks.max_wavelength_m !== null && near(picks.max_wavelength_m)) {
      const wavelengthM = picks.max_wavelength_m;
      return { title: "λmax", values: onLine(wavelengthM), notes: [`3 window lengths (${metres(wavelengthM / 3)})`] };
    }
    return null;
  })();

  // Elsewhere on the image: what is under the pointer, a pick first when one is that near.
  const dataTip = ((): Tip | null => {
    if (!hoverPos) return null;
    const { x, y } = hoverPos;
    if (x < MARGIN_LEFT_PX || x > MARGIN_LEFT_PX + PLOT_W || y < MARGIN_TOP_PX || y > MARGIN_TOP_PX + PLOT_H) return null;
    const frequencyHz = frequencyHzAt(x);
    const velocityMPerS = velocityMPerSAt(y);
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
    if (pick) {
      const { label, frequencyHz: pickedFrequencyHz, velocityMPerS: pickedVelocityMPerS, velocityStdMPerS } = pick;
      return {
        title: label,
        values: `${pickedFrequencyHz.toFixed(1)} Hz; ${pickedVelocityMPerS.toFixed(0)}${velocityStdMPerS !== null ? ` ± ${velocityStdMPerS.toFixed(0)}` : ""} m/s${amplitudeAt(pickedFrequencyHz, pickedVelocityMPerS)}; λ ${(pickedVelocityMPerS / pickedFrequencyHz).toFixed(1)} m`,
      };
    }
    // x; y; z (the amplitude); the wavelength.
    return { values: `${frequencyHz.toFixed(1)} Hz; ${velocityMPerS.toFixed(0)} m/s${amplitudeAt(frequencyHz, velocityMPerS)}; λ ${(velocityMPerS / frequencyHz).toFixed(1)} m` };
  })();
  const tip = wavelengthTip ?? dataTip;

  return (
    <div ref={containerRef} style={{ width: "100%", position: "relative" }}>
      <canvas
        ref={canvasRef}
        style={{
          cursor: lasso && !zoom.axisAt(hoverPos) ? "crosshair" : zoom.cursorAt(hoverPos),
          touchAction: "none",
          display: "block",
          height: TOTAL_H * scale,
        }}
        onMouseDown={lasso ? onMouseDown : zoom.onMouseDown}
        onMouseMove={lasso ? onMouseMove : onHoverMove}
        onMouseUp={lasso ? onMouseUp : undefined}
        onMouseLeave={
          lasso
            ? () => {
                onMouseUp();
                onHoverLeave();
              }
            : onHoverLeave
        }
      />
      <ZoomSelection box={zoom.selection} />
      {tip && hoverPos && <HoverTooltip x={hoverPos.x * scale} y={hoverPos.y * scale} tip={tip} />}
    </div>
  );
}
