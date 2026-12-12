import { useEffect, useMemo, useRef, useState } from "react";
import { CANVAS_FONT, canvasPalette, useTheme } from "../../theme";
import { useContainerWidth } from "../../plots/useContainerWidth";
import { Plot } from "../../kit/kit";
import { reading, type Readout } from "../../kit/tips";
import { evenTicks, tickDecimals, useZoom, type PlotRect } from "../../plots/useZoom";
import { ZoomSelection } from "../../plots/ZoomOverlay";
import { num, pct, written } from "../../kit/numbers";
import { parameterLabel } from "./format";
import { vizPalette } from "../../plots/palette";
import type { SchemaChainTraces as ChainTraces, SchemaMarginal as Marginal } from "../../schema";

// The chains of one window's inversion: each chain's samples of a parameter along the run
// (one line a chain: chains that agree overlap, a stuck chain stays flat), and each
// parameter's marginal between its prior's bounds (the chains pooled, each chain's outline
// over it; a flat prior would fill the dashed level).

const MARGIN_LEFT_PX = 56, MARGIN_RIGHT_PX = 10, MARGIN_TOP_PX = 8, MARGIN_BOTTOM_PX = 34;
// The traces' x axis: the samples the run kept, as numbered along it.
const SAMPLE_AXIS = "Saved sample";

/** Whole ticks about `count` apart over [`low`, `high`], each a multiple of 1, 2 or 5 times a power of 10. */
function roundTicks(low: number, high: number, count: number): number[] {
  const raw = (high - low) / count;
  if (!(raw > 0)) return [low];
  const power = 10 ** Math.floor(Math.log10(raw));
  const mantissa = raw / power;
  const step = Math.max(1, (mantissa < 1.5 ? 1 : mantissa < 3.5 ? 2 : mantissa < 7.5 ? 5 : 10) * power);
  const ticks: number[] = [];
  for (let t = Math.ceil(low / step) * step; t <= high; t += step) ticks.push(t);
  return ticks;
}

function useLogical(width: number, height: number) {
  const [mouse, setMouse] = useState<{ x: number; y: number } | null>(null);
  const handlers = {
    onMouseMove: (e: React.MouseEvent<HTMLCanvasElement>) => {
      const box = e.currentTarget.getBoundingClientRect();
      setMouse({ x: ((e.clientX - box.left) / box.width) * width, y: ((e.clientY - box.top) / box.height) * height });
    },
    onMouseLeave: () => setMouse(null),
  };
  return [mouse, handlers] as const;
}

/** The chains' colours, under their plots. */
function ChainLegend({ chainCount }: { chainCount: number }) {
  const palette = vizPalette(useTheme());
  return Array.from({ length: chainCount }, (_, i) => (
    <span key={i}>
      <i style={{ color: palette.chains[i % palette.chains.length] }} />
      Chain {i + 1}
    </span>
  ));
}

export function ChainTracesCanvas({
  traces,
  prior,
  height = 190,
}: {
  traces: ChainTraces;
  prior?: [number, number];
  height?: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  const axes = canvasPalette(theme);
  const palette = vizPalette(theme);
  const [containerRef, containerWidth] = useContainerWidth<HTMLDivElement>();
  const width = Math.max(280, Math.floor(containerWidth || 600));
  const plotW = width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX;
  const plotH = height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX;
  const [mouse, handlers] = useLogical(width, height);

  const sampleCount = Math.max(0, ...traces.values.map((chain) => chain.length));
  const extent = useMemo(() => {
    const values = traces.values.flat();
    const minValue = Math.min(...values);
    const maxValue = Math.max(...values);
    const pad = (maxValue - minValue) * 0.06 || Math.abs(maxValue) * 0.05 || 1;
    return { x: [0, Math.max(1, (sampleCount - 1) * traces.sample_step)] as const, y: [minValue - pad, maxValue + pad] as const };
  }, [traces, sampleCount]);
  const plots: PlotRect[] = [{ left: MARGIN_LEFT_PX, top: MARGIN_TOP_PX, width: plotW, height: plotH, xAxis: MARGIN_BOTTOM_PX, yAxis: MARGIN_LEFT_PX }];
  const zoom = useZoom({ extent, plots, width, height, resetKey: traces.parameter, canvas: canvasRef });
  const [viewMinSample, viewMaxSample] = zoom.view.x;
  const [viewMinValue, viewMaxValue] = zoom.view.y;

  // What the pointer reads: the saved sample under it, and each chain's value there.
  const readout = useMemo((): Readout | null => {
    if (!mouse || mouse.x < MARGIN_LEFT_PX || mouse.x > MARGIN_LEFT_PX + plotW || mouse.y < MARGIN_TOP_PX || mouse.y > MARGIN_TOP_PX + plotH) return null;
    const sample = viewMinSample + ((mouse.x - MARGIN_LEFT_PX) / plotW) * (viewMaxSample - viewMinSample);
    const k = Math.max(0, Math.min(sampleCount - 1, Math.round(sample / traces.sample_step)));
    const unit = /\(([^)]*)\)$/.exec(parameterLabel(traces.parameter))?.[1];
    return [
      reading(SAMPLE_AXIS, String(k * traces.sample_step)),
      ...traces.values.map((chain, i) => reading(unit ? `Chain ${i + 1} (${unit})` : `Chain ${i + 1}`, num(chain[k]))),
    ];
  }, [mouse, plotW, plotH, viewMinSample, viewMaxSample, sampleCount, traces]);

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
    const xOf = (x: number) => MARGIN_LEFT_PX + ((x - viewMinSample) / (viewMaxSample - viewMinSample)) * plotW;
    const yOf = (y: number) => MARGIN_TOP_PX + plotH - ((y - viewMinValue) / (viewMaxValue - viewMinValue)) * plotH;

    ctx.save();
    ctx.beginPath();
    ctx.rect(MARGIN_LEFT_PX, MARGIN_TOP_PX, plotW, plotH);
    ctx.clip();
    if (prior) {
      ctx.strokeStyle = palette.limit;
      ctx.setLineDash([4, 3]);
      for (const bound of prior) {
        ctx.beginPath();
        ctx.moveTo(MARGIN_LEFT_PX, yOf(bound));
        ctx.lineTo(MARGIN_LEFT_PX + plotW, yOf(bound));
        ctx.stroke();
      }
      ctx.setLineDash([]);
    }
    ctx.lineWidth = 1;
    traces.values.forEach((chain, chainIndex) => {
      ctx.strokeStyle = palette.chains[chainIndex % palette.chains.length];
      ctx.globalAlpha = 0.85;
      ctx.beginPath();
      chain.forEach((value, k) => {
        const x = xOf(k * traces.sample_step);
        if (k === 0) ctx.moveTo(x, yOf(value));
        else ctx.lineTo(x, yOf(value));
      });
      ctx.stroke();
    });
    ctx.globalAlpha = 1;
    ctx.restore();

    ctx.strokeStyle = axes.axis;
    ctx.strokeRect(MARGIN_LEFT_PX + 0.5, MARGIN_TOP_PX + 0.5, plotW - 1, plotH - 1);
    ctx.fillStyle = axes.tick;
    ctx.font = CANVAS_FONT;
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    const yDecimals = tickDecimals((viewMaxValue - viewMinValue) / 3);
    for (const t of evenTicks(viewMinValue, viewMaxValue, 3)) ctx.fillText(t.toFixed(yDecimals), MARGIN_LEFT_PX - 5, yOf(t));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const t of roundTicks(viewMinSample, viewMaxSample, 5)) ctx.fillText(written(t), xOf(t), MARGIN_TOP_PX + plotH + 4);
    ctx.fillStyle = axes.title;
    ctx.font = CANVAS_FONT;
    ctx.textBaseline = "bottom";
    ctx.fillText(SAMPLE_AXIS, MARGIN_LEFT_PX + plotW / 2, height - 1);
    ctx.save();
    ctx.translate(12, MARGIN_TOP_PX + plotH / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textBaseline = "middle";
    ctx.fillText(parameterLabel(traces.parameter), 0, 0);
    ctx.restore();
  }, [traces, prior, width, height, plotW, plotH, viewMinSample, viewMaxSample, viewMinValue, viewMaxValue, palette, axes]);

  return (
    <Plot readout={readout} legend={<ChainLegend chainCount={traces.values.length} />}>
      <div ref={containerRef} style={{ width: "100%", position: "relative" }}>
        <canvas
          ref={canvasRef}
          style={{ display: "block", cursor: zoom.cursorAt(mouse) }}
          {...handlers}
          onMouseDown={zoom.onMouseDown}
        />
        <ZoomSelection box={zoom.selection} />
      </div>
    </Plot>
  );
}

const SMALL_MARGIN_LEFT_PX = 34, SMALL_MARGIN_RIGHT_PX = 8, SMALL_MARGIN_TOP_PX = 18, SMALL_MARGIN_BOTTOM_PX = 18, SM_H = 120;

/** Every parameter's marginal, small multiples as many a row as fit. */
export function MarginalsGrid({ marginals }: { marginals: Marginal[] }) {
  const [containerRef, containerWidth] = useContainerWidth<HTMLDivElement>();
  const width = Math.max(260, Math.floor(containerWidth || 600));
  const columns = Math.max(1, Math.min(marginals.length, Math.floor(width / 190)));
  const cell = Math.floor((width - (columns - 1) * 10) / columns);
  return (
    <Plot legend={<ChainLegend chainCount={marginals[0]?.counts.length ?? 0} />}>
      <div ref={containerRef} className="viz-plots">
        {marginals.map((marginal) => (
          <MarginalCanvas key={marginal.parameter} marginal={marginal} width={cell} />
        ))}
      </div>
    </Plot>
  );
}

function MarginalCanvas({ marginal, width }: { marginal: Marginal; width: number }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  const axes = canvasPalette(theme);
  const palette = vizPalette(theme);
  const height = SM_H;
  const plotW = width - SMALL_MARGIN_LEFT_PX - SMALL_MARGIN_RIGHT_PX;
  const plotH = height - SMALL_MARGIN_TOP_PX - SMALL_MARGIN_BOTTOM_PX;
  const [mouse, handlers] = useLogical(width, height);

  const bins = marginal.counts[0]?.length ?? 0;
  const pooled = useMemo(
    () => Array.from({ length: bins }, (_, b) => marginal.counts.reduce((sum, chain) => sum + chain[b], 0)),
    [marginal, bins],
  );
  const total = pooled.reduce((a, b) => a + b, 0);
  const binW = (marginal.max_value - marginal.min_value) / Math.max(bins, 1);
  // Densities: each chain scaled as if it held every sample, so it overlays the pooled bars.
  const chainCount = marginal.counts.length;
  const top = Math.max(1, ...pooled, ...marginal.counts.flat().map((count) => count * chainCount));
  const zoom = useZoom({
    extent: { x: [marginal.min_value, marginal.max_value], y: [0, top * 1.08] },
    plots: [{ left: SMALL_MARGIN_LEFT_PX, top: SMALL_MARGIN_TOP_PX, width: plotW, height: plotH, xAxis: SMALL_MARGIN_BOTTOM_PX, yAxis: SMALL_MARGIN_LEFT_PX }],
    width,
    height,
    canvas: canvasRef,
  });
  const [viewMinValue, viewMaxValue] = zoom.view.x;
  const [viewMinCount, viewMaxCount] = zoom.view.y;

  // What the pointer reads: the bin under it (the parameter's range), the share of the samples in
  // it, and each chain's count there.
  const readout = useMemo((): Readout | null => {
    if (!mouse || mouse.x < SMALL_MARGIN_LEFT_PX || mouse.x > SMALL_MARGIN_LEFT_PX + plotW || mouse.y < SMALL_MARGIN_TOP_PX || mouse.y > SMALL_MARGIN_TOP_PX + plotH) return null;
    const x = viewMinValue + ((mouse.x - SMALL_MARGIN_LEFT_PX) / plotW) * (viewMaxValue - viewMinValue);
    const b = Math.max(0, Math.min(bins - 1, Math.floor((x - marginal.min_value) / binW)));
    const binStart = marginal.min_value + b * binW;
    return [
      reading(parameterLabel(marginal.parameter), `${num(binStart)}–${num(binStart + binW)}`),
      `${pct(total ? pooled[b] / total : 0)} of the samples (${pooled[b]} of ${total})`,
      ...marginal.counts.map((chain, i) => `Chain ${i + 1} ${chain[b]}`),
    ];
  }, [mouse, plotW, plotH, viewMinValue, viewMaxValue, bins, binW, marginal, pooled, total]);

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
    const xOf = (x: number) => SMALL_MARGIN_LEFT_PX + ((x - viewMinValue) / (viewMaxValue - viewMinValue)) * plotW;
    const yOf = (y: number) => SMALL_MARGIN_TOP_PX + plotH - ((y - viewMinCount) / (viewMaxCount - viewMinCount)) * plotH;

    ctx.save();
    ctx.beginPath();
    ctx.rect(SMALL_MARGIN_LEFT_PX, SMALL_MARGIN_TOP_PX, plotW, plotH);
    ctx.clip();
    ctx.fillStyle = palette.seriesSoft;
    pooled.forEach((count, b) => {
      const leftPx = xOf(marginal.min_value + b * binW);
      const rightPx = xOf(marginal.min_value + (b + 1) * binW);
      ctx.fillRect(leftPx + 0.5, yOf(count), Math.max(1, rightPx - leftPx - 1), yOf(0) - yOf(count));
    });
    marginal.counts.forEach((chain, chainIndex) => {
      ctx.strokeStyle = palette.chains[chainIndex % palette.chains.length];
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      chain.forEach((count, b) => {
        const leftPx = xOf(marginal.min_value + b * binW);
        const rightPx = xOf(marginal.min_value + (b + 1) * binW);
        const y = yOf(count * chainCount);
        if (b === 0) ctx.moveTo(leftPx, y);
        else ctx.lineTo(leftPx, y);
        ctx.lineTo(rightPx, y);
      });
      ctx.stroke();
    });
    // The level a flat posterior (the prior's) would fill.
    ctx.strokeStyle = palette.limit;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(SMALL_MARGIN_LEFT_PX, yOf(total / Math.max(bins, 1)));
    ctx.lineTo(SMALL_MARGIN_LEFT_PX + plotW, yOf(total / Math.max(bins, 1)));
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();

    ctx.strokeStyle = axes.axis;
    ctx.strokeRect(SMALL_MARGIN_LEFT_PX + 0.5, SMALL_MARGIN_TOP_PX + 0.5, plotW - 1, plotH - 1);
    ctx.fillStyle = axes.title;
    ctx.font = CANVAS_FONT;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText(parameterLabel(marginal.parameter), SMALL_MARGIN_LEFT_PX, 2);
    ctx.fillStyle = axes.tick;
    ctx.font = CANVAS_FONT;
    ctx.textBaseline = "top";
    ctx.textAlign = "left";
    ctx.fillText(num(viewMinValue), SMALL_MARGIN_LEFT_PX, SMALL_MARGIN_TOP_PX + plotH + 3);
    ctx.textAlign = "right";
    ctx.fillText(num(viewMaxValue), SMALL_MARGIN_LEFT_PX + plotW, SMALL_MARGIN_TOP_PX + plotH + 3);
    ctx.textBaseline = "middle";
    ctx.fillText(total ? pct(viewMaxCount / total, 2) : "", SMALL_MARGIN_LEFT_PX - 3, SMALL_MARGIN_TOP_PX + 4);
    ctx.fillText("0", SMALL_MARGIN_LEFT_PX - 3, SMALL_MARGIN_TOP_PX + plotH);
  }, [marginal, pooled, total, bins, binW, chainCount, width, height, plotW, plotH, viewMinValue, viewMaxValue, viewMinCount, viewMaxCount, palette, axes]);

  return (
    <Plot readout={readout}>
      <div style={{ position: "relative", width, height }}>
        <canvas
          ref={canvasRef}
          style={{ display: "block", cursor: zoom.cursorAt(mouse) }}
          {...handlers}
          onMouseDown={zoom.onMouseDown}
        />
        <ZoomSelection box={zoom.selection} />
      </div>
    </Plot>
  );
}
