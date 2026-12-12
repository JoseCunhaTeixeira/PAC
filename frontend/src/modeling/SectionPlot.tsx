// A section's plot, as the Computing page edits it and Modeling's Visualization shows a made line,
// in its view (sectionView): in the model's frame (a solid line, nothing painted outside it) what
// the page paints (the grid's picture, a shot's waves), the interfaces' and shapes' pieces one
// sees, the surface and the water table; the receivers ▽ and the shots ★ where they stand (on the
// surface or under it); the elevations on the left, the positions under, a colour bar on the
// right; a zoom's box being dragged over all; under it a read-out and the scale's switch, and the
// way back to the whole section where no box's tools give it (kit's BoxTools).

import { type CSSProperties, type ReactNode, type SVGProps, useId, useMemo } from "react";
import { num } from "../kit/numbers";
import { usePlotBox } from "../kit/plotBox";
import { vizPalette } from "../plots/palette";
import { canvasPalette, useTheme } from "../theme";
import { curveDepthM, type DrawnWaterTable } from "./model";
import {
  axis,
  BAR_GAP_PX,
  BAR_WIDTH_PX,
  exaggerated,
  exaggeration,
  MARGIN_BOTTOM_PX,
  MARGIN_LEFT_PX,
  MARGIN_RIGHT_PX,
  MARGIN_TOP_PX,
  plotted,
  RECEIVER_ROW_PX,
  type SectionView,
  TICK_ACROSS_PX,
  TICK_DOWN_PX,
  type ZoomBox,
} from "./sectionView";

// The section's top this near the box's top (px) is at it: half a pixel, under any change one sees.
const TOP_MARGIN_PX = 0.5;

/** A piece one sees of an interface or a shape's outline (x, depth; m), as sigpipe cuts them: a
 * whole outline ends at its first point. */
export interface DrawnPiece {
  pointsM: number[][];
  chosen?: boolean;
}

/** A receiver or a shot where it stands: x along the line and its depth under the section's
 * top (m); a receiver its shot's record left out (at the shot's point) hollow. */
export interface Standing {
  xM: number;
  depthM: number;
  chosen?: boolean;
  leftOut?: boolean;
}

/** The colour bar: `color` from `low` (its bottom) to `high` (its top), four ticks about, its
 * `label` turned beside it. */
export interface Bar {
  low: number;
  high: number;
  label: string;
  color(fraction: number): [number, number, number];
}

interface Props {
  plot: SectionView;
  spanM: readonly [number, number];
  depthM: number;
  /** The svg's name, said to assistive technologies, and how the pointer looks over it. */
  label: string;
  cursor: string;
  /** What the page paints under the curves: in the model's frame alone (`underIn` "model": the
   * grid's picture), or wherever the view shows (`underIn` "view": a shot's waves, over its whole
   * domain). */
  under?: ReactNode;
  underIn?: "model" | "view";
  /** Drawn over the frame, under the curves (a shot's domain and mesh). */
  beneath?: ReactNode;
  /** Drawn over the curves (the editor's handles and drafts). */
  above?: ReactNode;
  /** Over the plot, at its top left: a word on what is drawn (a mesh being made). */
  overlay?: ReactNode;
  pieces: DrawnPiece[];
  /** The surface and the water table as drawn (null: none; the surface is then the section's
   * top), and which of them is chosen. */
  surfaceM: number[][] | null;
  waterTable: DrawnWaterTable | null;
  chosenCurve?: "surface" | "water_table" | null;
  receivers: Standing[];
  shots: Standing[];
  bar?: Bar | null;
  /** A zoom's box being dragged, drawn over all. */
  zoomBox?: ZoomBox | null;
  /** Under the plot, on the left: what the pointer is over, or how to draw. */
  readout: ReactNode;
  /** The svg's pointer handlers. */
  handlers?: SVGProps<SVGSVGElement>;
}

export function SectionPlot(props: Props) {
  const { plot, spanM, depthM, pieces, surfaceM, waterTable, chosenCurve = null, receivers, shots, bar } = props;
  const { svg, frame, width, height, view, reset, isWhole, trueScale, setTrueScale, sx, sz } = plot;
  // In a box, its tools give the way back to the whole section (kit's BoxTools).
  const boxed = usePlotBox() !== null;
  // The plot's colours, PAC's: its axes', and the symbols' ink and muted grey.
  const theme = useTheme();
  const { axis: axisColor } = canvasPalette(theme);
  const { ink, muted } = vizPalette(theme);
  const [startM, endM] = spanM;
  // The model's frame, its own clip's id (an SVG reference takes letters and digits).
  const modelClip = `modeling-model-${useId().replace(/[^A-Za-z0-9]/g, "")}`;

  // The curves as the view draws them, kept while the view and the curves stay.
  const drawn = useMemo(
    () => ({
      pieces: pieces.map((piece) => plotted(piece.pointsM, view)),
      surface: surfaceM && plotted(surfaceM, view),
      waterTable: (waterTable?.pieces ?? []).map((piece) => ({ points: plotted(piece.points_m, view), inSoils: piece.in_soils })),
    }),
    [pieces, surfaceM, waterTable, view],
  );

  const plotWidthPx = Math.max(width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX, 0);
  const plotHeightPx = Math.max(height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX, 0);
  const leftM = view.x0M;
  const rightM = view.x0M + plotWidthPx / view.xPxPerM;
  const topM = view.z0M;
  const bottomM = view.z0M + plotHeightPx / view.zPxPerM;
  // The positions' ticks along the line, and the depths' (elevations under the section's top).
  const positionTicks = axis(leftM, rightM, plotWidthPx / TICK_ACROSS_PX);
  const depthTicks = axis(Math.max(topM, 0), bottomM, plotHeightPx / TICK_DOWN_PX);
  const stretched = exaggerated(view);
  // The water table's ▽ stands on it at the left of the plot: 16 px in from the plot's or the
  // section's edge.
  const markPx = Math.max(sx(startM), MARGIN_LEFT_PX) + 16;
  const markDepthM = waterTable ? curveDepthM(waterTable.curveM, view.x0M + (markPx - MARGIN_LEFT_PX) / view.xPxPerM) : 0;
  // The surface's row (the receivers' ▽ over it) stands above the box while the section's top is
  // in the box; moved into the ground, nothing is drawn outside the box.
  const rowTopPx = sz(0) >= MARGIN_TOP_PX - TOP_MARGIN_PX ? 0 : MARGIN_TOP_PX;

  // The plot's colours as the page's CSS reads them (modeling.css).
  const colors = { "--axis": axisColor, "--section-ink": ink, "--section-muted": muted } as CSSProperties;
  return (
    <div className="section" style={colors}>
      <div className="section-plot" ref={frame}>
        {props.overlay && <div className="section-overlay">{props.overlay}</div>}
        <svg
          ref={svg}
          width={width}
          height={height}
          role="application"
          aria-label={props.label}
          style={{ cursor: props.cursor }}
          onContextMenu={(event) => event.preventDefault()}
          {...props.handlers}
        >
          <defs>
            <pattern id="modeling-empty" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <rect width="8" height="8" className="empty-ground" />
              <line x1="0" y1="0" x2="0" y2="8" className="empty-hatch" />
            </pattern>
            <clipPath id="modeling-plot">
              <rect x={MARGIN_LEFT_PX} y={rowTopPx} width={plotWidthPx} height={Math.max(height - MARGIN_BOTTOM_PX - rowTopPx, 0)} />
            </clipPath>
            <clipPath id="modeling-across">
              <rect x={MARGIN_LEFT_PX - 30} y={0} width={plotWidthPx + 60} height={height} />
            </clipPath>
            <clipPath id="modeling-ground">
              <rect x={MARGIN_LEFT_PX} y={MARGIN_TOP_PX} width={plotWidthPx} height={plotHeightPx} />
            </clipPath>
            <clipPath id={modelClip}>
              <rect x={sx(startM)} y={sz(0)} width={(endM - startM) * view.xPxPerM} height={depthM * view.zPxPerM} />
            </clipPath>
          </defs>

          <g clipPath="url(#modeling-ground)">
            {props.underIn === "view" ? props.under : <g clipPath={`url(#${modelClip})`}>{props.under}</g>}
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
            {props.beneath}
            {drawn.pieces.map((points, i) => (
              <g key={i} className={pieces[i].chosen ? "curve chosen" : "curve"}>
                <polyline points={points} className="halo" />
                <polyline points={points} className="ink" />
              </g>
            ))}
            {drawn.waterTable.map(({ points, inSoils }, i) => (
              <g key={i} className={`curve water-table${inSoils ? "" : " dry"}${chosenCurve === "water_table" ? " chosen" : ""}`}>
                {!inSoils && <title>Under the soils: elastic stays dry</title>}
                <polyline points={points} className="halo" />
                <polyline points={points} className="ink" />
              </g>
            ))}
            {props.above}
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
            {waterTable && (
              <path
                d={`M${markPx - 6},${sz(markDepthM) - 11} h12 l-6,10 z`}
                className={chosenCurve === "water_table" ? "water-mark chosen" : "water-mark"}
              />
            )}
            {receivers.map((receiver, i) => {
              const [cx, cy] = [sx(receiver.xM), sz(receiver.depthM)];
              const half = receiver.chosen ? 6.5 : 4.5;
              return (
                <path
                  key={`r${i}`}
                  d={`M${cx - half},${cy - RECEIVER_ROW_PX - half + 1} L${cx + half},${cy - RECEIVER_ROW_PX - half + 1} L${cx},${cy - 1} Z`}
                  className={`receiver${receiver.chosen ? " chosen" : ""}${receiver.leftOut ? " left-out" : ""}`}
                >
                  {receiver.leftOut && <title>Left out of this shot's record: at its point</title>}
                </path>
              );
            })}
            {shots.map((shot, i) => (
              <Star key={`s${i}`} cx={sx(shot.xM)} cy={sz(shot.depthM)} chosen={shot.chosen ?? false} />
            ))}
          </g>
          <rect
            x={MARGIN_LEFT_PX + 0.5}
            y={MARGIN_TOP_PX + 0.5}
            width={Math.max(plotWidthPx - 1, 0)}
            height={Math.max(plotHeightPx - 1, 0)}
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
          <text x={MARGIN_LEFT_PX + plotWidthPx / 2} y={height - 8} className="axis" textAnchor="middle">
            Position (m)
          </text>
          <text
            transform={`translate(16 ${MARGIN_TOP_PX + plotHeightPx / 2}) rotate(-90)`}
            className="axis"
            textAnchor="middle"
          >
            Elevation (m)
          </text>
          {bar && (
            <ColourBar
              bar={bar}
              x={width - MARGIN_RIGHT_PX + BAR_GAP_PX}
              top={MARGIN_TOP_PX}
              bottom={height - MARGIN_BOTTOM_PX}
              right={width}
            />
          )}
          {props.zoomBox && (
            <rect
              x={Math.min(props.zoomBox.fromPx[0], props.zoomBox.toPx[0])}
              y={Math.min(props.zoomBox.fromPx[1], props.zoomBox.toPx[1])}
              width={Math.abs(props.zoomBox.toPx[0] - props.zoomBox.fromPx[0])}
              height={Math.abs(props.zoomBox.toPx[1] - props.zoomBox.fromPx[1])}
              className="zoom-box"
            />
          )}
        </svg>
      </div>
      <div className="foot">
        <div className="readout" aria-live="off">
          {props.readout}
        </div>
        <div className="scale">
          <span>{stretched ? `Vertical exaggeration ${exaggeration(view).toFixed(1)}×` : "True scale"}</span>
          {(stretched || trueScale) && (
            <button type="button" className="ghost" onClick={() => setTrueScale(!trueScale)}>
              {trueScale ? "Fill the view" : "Show at true scale"}
            </button>
          )}
          {/* Zoomed or dragged: back to the whole section, as Processing's plots go back. */}
          {!isWhole && !boxed && (
            <button type="button" className="ghost" onClick={reset}>
              Reset zoom
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

/** The colour bar, as PAC's: `bar.color` from its low (bottom) to its high (top), four ticks,
 * its label turned beside it. */
function ColourBar({ bar, x, top, bottom, right }: { bar: Bar; x: number; top: number; bottom: number; right: number }) {
  const { low, high } = bar;
  // Its own gradient's id, as an SVG reference takes one: letters and digits.
  const gradient = `modeling-key-${useId().replace(/[^A-Za-z0-9]/g, "")}`;
  const at = (value: number) => bottom - ((value - low) / (high - low || 1)) * (bottom - top);
  const key = high > low ? axis(low, high, 4) : { values: [low], label: num };
  return (
    <g className="colour-bar">
      <defs>
        <linearGradient id={gradient} x1="0" y1="1" x2="0" y2="0">
          {Array.from({ length: 11 }, (_, i) => (
            <stop key={i} offset={i / 10} stopColor={`rgb(${bar.color(i / 10).join(" ")})`} />
          ))}
        </linearGradient>
      </defs>
      <rect x={x} y={top} width={BAR_WIDTH_PX} height={Math.max(bottom - top, 0)} fill={`url(#${gradient})`} className="key" />
      {key.values.map((value) => (
        <g key={value}>
          <line x1={x + BAR_WIDTH_PX} x2={x + BAR_WIDTH_PX + 4} y1={at(value)} y2={at(value)} className="tick-mark" />
          <text x={x + BAR_WIDTH_PX + 7} y={at(value) + 4} className="tick">
            {key.label(value)}
          </text>
        </g>
      ))}
      <text transform={`translate(${right - 12} ${(top + bottom) / 2}) rotate(-90)`} className="axis" textAnchor="middle">
        {bar.label}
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
