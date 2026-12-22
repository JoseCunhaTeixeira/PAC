// A section's plot, as the Drawing page edits it and Modeling's Visualization shows a modeled profile,
// in its view (sectionView): in the model's frame (a solid line) what the page paints (the grid's
// picture, a shot's waves), past it only the ground a shot's run computes there; the interfaces'
// and shapes' pieces one sees, the surface and the water table; the receivers ▽ and the shots ★
// where they stand (on the surface or under it); the elevations on the left, the positions under,
// a colour bar on the right; a zoom's box being dragged over all. It stands as every plot of PAC (kit's Plot): its
// legend and what the pointer reads under it; its box's tools (kit's BoxTools) give its true
// scale's switch and the way back to the whole section.

import { type CSSProperties, type ReactNode, type SVGProps, useId, useMemo } from "react";
import { Plot } from "../kit/kit";
import { useTouchScreen } from "../kit/media";
import { num } from "../kit/numbers";
import { useBoxReset, useBoxScale } from "../kit/plotBox";
import type { Readout } from "../kit/tips";
import { vizPalette } from "../plots/palette";
import { COLOUR_BAR, colourBarFrame, colourBarLeftPx, textWidthPx, valueCentre } from "../plots/plotDraw";
import { canvasPalette, useTheme } from "../theme";
import { interfaceDepthM, type DrawnWaterTable } from "./model";
import {
  C_PML_ID,
  EMPTY_GROUND_ID,
  exaggeration,
  MARGIN_BOTTOM_PX,
  MARGIN_LEFT_PX,
  MARGIN_RIGHT_PX,
  MARGIN_TOP_PX,
  MARKS_ABOVE_PX,
  plotted,
  RECEIVER_ROW_PX,
  type SectionView,
  type ZoomBox,
} from "./sectionView";

// The section's top this near the box's top (px) is at it: half a pixel, under any change one sees.
const TOP_MARGIN_PX = 0.5;
// No line shown whole.
const NONE: number[][][] = [];

/** A piece one sees of an interface or a shape's outline (x, depth; m), as sigpipe cuts them: a
 * whole outline ends at its first point. */
export interface DrawnPiece {
  pointsM: number[][];
  chosen?: boolean;
}

/** A receiver or a shot where it stands: x along the profile and its depth under the section's
 * top (m); a receiver its shot's record left out (at the shot's point) hollow, a shot a Check
 * fails in red. */
export interface Standing {
  xM: number;
  depthM: number;
  chosen?: boolean;
  leftOut?: boolean;
  failing?: boolean;
}

/** The colour bar: `color` from `low` (its left end) to `high` (its right), its `label` left of
 * them. */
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
  /** What the page paints under the interfaces: in the model's frame alone (`underIn` "model": the
   * grid's picture), or wherever the view shows (`underIn` "view": a shot's waves, over its whole
   * domain). */
  under?: ReactNode;
  underIn?: "model" | "view";
  /** What the page paints past the model's frame, under its line: the ground a shot's run
   * computes past the model. */
  past?: ReactNode;
  /** The lines at the ticks what is placed snaps to (the Drawing page's section's alone, while
   * snapping is on: the switch shows what it does; a plot read draws none over its picture). */
  graticule?: boolean;
  /** Drawn over the frame, under the interfaces (a shot's domain and mesh). */
  beneath?: ReactNode;
  /** Drawn over the interfaces (the editor's handles and drafts). */
  above?: ReactNode;
  /** Over the plot, at its top left: a word on what is drawn (a mesh being made). */
  overlay?: ReactNode;
  /** Over the axis under the plot, at its left: what a finger's draft asks (its buttons), the
   * drawing left whole. */
  foot?: ReactNode;
  pieces: DrawnPiece[];
  /** The selection's lines whole (m), dashed under what one sees of them (none: nothing selected
   * shows one). */
  wholesM?: number[][][];
  /** The surface and the water table as drawn (null: none; the surface is then the section's
   * top), and which of them is chosen. */
  surfaceM: number[][] | null;
  waterTable: DrawnWaterTable | null;
  chosenInterface?: "surface" | "water_table" | null;
  receivers: Standing[];
  shots: Standing[];
  bar?: Bar | null;
  /** A zoom's box being dragged, drawn over all. */
  zoomBox?: ZoomBox | null;
  /** Under the plot, on the left: what the colours and the marks are, or how to draw. */
  legend?: ReactNode;
  /** Under the plot, on the right: what the pointer is over (null off the plot). */
  readout: Readout | null;
  /** The svg's pointer handlers. */
  handlers?: SVGProps<SVGSVGElement>;
}

export function SectionPlot(props: Props) {
  const { plot, spanM, depthM, pieces, wholesM = NONE, surfaceM, waterTable, chosenInterface = null, receivers, shots, bar } = props;
  const { svg, frame, width, height, view, reset, isWhole, trueScale, setTrueScale, sx, sz } = plot;
  const touchScreen = useTouchScreen();
  // Its box's tools: the way back to the whole section while zoomed, and the true scale's switch
  // with the vertical exaggeration as shown (to two digits, as the switch writes it).
  useBoxReset(!isWhole, reset);
  useBoxScale({ exaggeration: Number(exaggeration(view).toPrecision(2)), trueScale, setTrueScale });
  // The plot's colours, PAC's: its axes', and the symbols' ink and muted grey.
  const theme = useTheme();
  const { axis: axisColor } = canvasPalette(theme);
  const { ink, muted } = vizPalette(theme);
  const [startM, endM] = spanM;
  // The model's frame, its own clip's id (an SVG reference takes letters and digits).
  const modelClip = `modeling-model-${useId().replace(/[^A-Za-z0-9]/g, "")}`;

  // The interfaces as the view draws them, kept while the view and the interfaces stay.
  const drawn = useMemo(
    () => ({
      pieces: pieces.map((piece) => plotted(piece.pointsM, view)),
      wholes: wholesM.map((lineM) => plotted(lineM, view)),
      surface: surfaceM && plotted(surfaceM, view),
      waterTable: (waterTable?.pieces ?? []).map((piece) => ({ points: plotted(piece.points_m, view), inSoils: piece.in_soils })),
    }),
    [pieces, wholesM, surfaceM, waterTable, view],
  );

  const plotWidthPx = Math.max(width - MARGIN_LEFT_PX - MARGIN_RIGHT_PX, 0);
  const plotHeightPx = Math.max(height - MARGIN_TOP_PX - MARGIN_BOTTOM_PX, 0);
  // The positions' ticks along the profile, and the depths' (elevations under the section's top).
  const { positions: positionTicks, depths: depthTicks } = plot.grid;
  // The water table's ▽ stands on it at the left of the plot: 16 px in from the plot's or the
  // section's edge.
  const markPx = Math.max(sx(startM), MARGIN_LEFT_PX) + 16;
  const markDepthM = waterTable ? interfaceDepthM(waterTable.interfaceM, view.x0M + (markPx - MARGIN_LEFT_PX) / view.xPxPerM) : 0;
  // The surface's row (the receivers' ▽ over it) stands above the box while the section's top is
  // in the box; moved into the ground, nothing is drawn outside the box.
  const rowTopPx = sz(0) >= MARGIN_TOP_PX - TOP_MARGIN_PX ? 0 : MARGIN_TOP_PX;

  // The plot's colours as the page's CSS reads them (modeling.css), its legend's marks' too.
  const colors = { "--axis": axisColor, "--section-ink": ink, "--section-muted": muted } as CSSProperties;
  return (
    <Plot className="section" legend={props.legend} readout={props.readout} style={colors}>
      <div className="section-plot" ref={frame}>
        {props.overlay && <div className="section-overlay">{props.overlay}</div>}
        {props.foot && (
          <div className="section-foot" style={{ left: MARGIN_LEFT_PX }}>
            {props.foot}
          </div>
        )}
        <svg
          ref={svg}
          width={width}
          height={height}
          role="application"
          aria-label={props.label}
          style={{ cursor: props.cursor, touchAction: plot.touchAction }}
          onContextMenu={(event) => event.preventDefault()}
          {...props.handlers}
        >
          <defs>
            <pattern id={EMPTY_GROUND_ID} width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <rect width="8" height="8" className="empty-ground" />
              <line x1="0" y1="0" x2="0" y2="8" className="empty-hatch" />
            </pattern>
            <pattern id={C_PML_ID} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(-45)">
              <rect width="6" height="6" className="c-pml-ground" />
              <line x1="0" y1="0" x2="0" y2="6" className="c-pml-hatch" />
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
            {props.past}
            {props.underIn === "view" ? props.under : <g clipPath={`url(#${modelClip})`}>{props.under}</g>}
            {props.graticule && (
              <>
                {positionTicks.values.map((xM) => (
                  <line
                    key={`gx${xM}`}
                    x1={sx(xM)}
                    x2={sx(xM)}
                    y1={Math.max(sz(0), MARGIN_TOP_PX)}
                    y2={MARGIN_TOP_PX + plotHeightPx}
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
              </>
            )}
            <rect
              x={sx(startM)}
              y={sz(0)}
              width={(endM - startM) * view.xPxPerM}
              height={depthM * view.zPxPerM}
              className="frame"
            />
            {props.beneath}
            {drawn.wholes.map((points, i) => (
              <g key={i} className="interface whole">
                <polyline points={points} className="halo" />
                <polyline points={points} className="ink" />
              </g>
            ))}
            {drawn.pieces.map((points, i) => (
              <g key={i} className={pieces[i].chosen ? "interface chosen" : "interface"}>
                <polyline points={points} className="halo" />
                <polyline points={points} className="ink" />
              </g>
            ))}
            {drawn.waterTable.map(({ points, inSoils }, i) => (
              <g key={i} className={`interface water-table${inSoils ? "" : " dry"}${chosenInterface === "water_table" ? " chosen" : ""}`}>
                {!inSoils && <title>Elastic stays dry under the soils</title>}
                <polyline points={points} className="halo" />
                <polyline points={points} className="ink" />
                {/* Its hint by a finger's hold (kit's TipLayer), within a finger's reach. */}
                {!inSoils && touchScreen && <polyline points={points} className="reach" />}
              </g>
            ))}
            {props.above}
          </g>

          <g clipPath="url(#modeling-plot)">
            {drawn.surface ? (
              <g className={chosenInterface === "surface" ? "interface drawn-surface chosen" : "interface drawn-surface"}>
                <polyline points={drawn.surface} className="halo" />
                <polyline points={drawn.surface} className="ink" />
              </g>
            ) : (
              <line x1={MARGIN_LEFT_PX} x2={width - MARGIN_RIGHT_PX} y1={sz(0)} y2={sz(0)} className="surface" />
            )}
            {waterTable && (
              <path
                d={`M${markPx - 6},${sz(markDepthM) - 11} h12 l-6,10 z`}
                className={chosenInterface === "water_table" ? "water-mark chosen" : "water-mark"}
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
                  {receiver.leftOut && <title>Left out of this record, at the shot</title>}
                </path>
              );
            })}
            {shots.map((shot, i) => (
              <Star key={`s${i}`} cx={sx(shot.xM)} cy={sz(shot.depthM)} chosen={shot.chosen ?? false} failing={shot.failing ?? false} />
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
                <text
                  x={valueCentre(sx(xM), textWidthPx(positionTicks.label(xM)), { left: MARGIN_LEFT_PX, width: plotWidthPx })}
                  y={height - MARGIN_BOTTOM_PX + 18}
                  className="tick"
                  textAnchor="middle"
                >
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
          {bar && <ColourBar bar={bar} plot={{ left: MARGIN_LEFT_PX, top: MARGIN_TOP_PX - MARKS_ABOVE_PX, width: plotWidthPx }} />}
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
    </Plot>
  );
}

/** The colour bar, as every plot's (plotDraw's colourBarFrame): over `plot` at its right,
 * `bar.color` from `bar.low` at its left end to `bar.high` at its right, the two written beside
 * them, its label left of them; one value (a ground of one material) its colour alone (where
 * the ground is painted), written once at its right. */
function ColourBar({ bar, plot }: { bar: Bar; plot: { left: number; top: number; width: number } }) {
  // Its own gradient's id, as an SVG reference takes one: letters and digits.
  const gradient = `modeling-key-${useId().replace(/[^A-Za-z0-9]/g, "")}`;
  const high = num(bar.high);
  const one = num(bar.low) === high;
  const low = one ? "" : num(bar.low);
  const frame = colourBarFrame(plot, textWidthPx(high), colourBarLeftPx(textWidthPx(low), textWidthPx(bar.label)));
  const middle = frame.y + frame.height / 2;
  return (
    <g className="colour-bar">
      <defs>
        <linearGradient id={gradient} x1="0" y1="0" x2="1" y2="0">
          <ColourStops color={bar.color} />
        </linearGradient>
      </defs>
      <rect {...frame} fill={one ? `rgb(${bar.color(0).join(" ")})` : `url(#${gradient})`} className="key" />
      {!one && (
        <text x={frame.x - COLOUR_BAR.valueGapPx} y={middle} dominantBaseline="central" textAnchor="end" className="tick">
          {low}
        </text>
      )}
      <text x={frame.x + frame.width + COLOUR_BAR.valueGapPx} y={middle} dominantBaseline="central" className="tick">
        {high}
      </text>
      <text
        x={frame.x - COLOUR_BAR.valueGapPx - textWidthPx(low) - COLOUR_BAR.titleGapPx}
        y={middle}
        dominantBaseline="central"
        textAnchor="end"
        className="axis"
      >
        {bar.label}
      </text>
    </g>
  );
}

/** A gradient's stops through `color` (a colour map), from its 0 at the gradient's start to its 1
 * at its end: the colour bar's, and the legend's swatch of the ground's colours. */
export function ColourStops({ color }: { color(fraction: number): [number, number, number] }) {
  return Array.from({ length: 11 }, (_, i) => <stop key={i} offset={i / 10} stopColor={`rgb(${color(i / 10).join(" ")})`} />);
}

function Star({ cx, cy, chosen, failing }: { cx: number; cy: number; chosen: boolean; failing: boolean }) {
  const points = Array.from({ length: 10 }, (_, i) => {
    const r = (i % 2 ? 3.2 : 7) * (chosen ? 1.3 : 1);
    const turn = (Math.PI * i) / 5 - Math.PI / 2;
    return `${(cx + r * Math.cos(turn)).toFixed(1)},${(cy + r * Math.sin(turn)).toFixed(1)}`;
  }).join(" ");
  return <polygon points={points} className={["shot", chosen && "chosen", failing && "failing"].filter(Boolean).join(" ")} />;
}
