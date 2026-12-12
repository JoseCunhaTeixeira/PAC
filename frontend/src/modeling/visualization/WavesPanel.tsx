// Visualization's waves: a shot of the made line picked, its waves over the section played from
// the files the line's making kept (each run's, every shot it makes placed at its own place and
// time), frame by frame, its record's wiggles beside them, a line across them at the frame's time.
// A line made before PAC kept them gets a shot's by its SPECFEM2D run made again alone (a PAC job,
// "Rerun this shot"), the line's records kept as they are; the shots without waves marked.

import { useEffect, useRef, useState } from "react";
import { API, messageOf, fetchJson } from "../../api";
import { COLOR_MAPS } from "../../plots/colormaps";
import { PauseIcon, PlayIcon, PulseIcon, WavesIcon } from "../../kit/icons";
import { Card, Empty, Failed, Loading, PlotBox, PlotHead, Segmented, SelectField } from "../../kit/kit";
import { RunPanel } from "../../components/RunPanel";
import { num } from "../../kit/numbers";
import { Gather } from "../../plots/Gather";
import { rescaled } from "../../plots/useZoom";
import { useJson } from "../../kit/useJson";
import { lineUrls } from "../api";
import { standingDepthM } from "../model";
import { SectionPlot } from "../SectionPlot";
import { placeText, useLooked, useSectionView } from "../sectionView";
import {
  type Component,
  type Frame,
  frameOf,
  frameToFetch,
  FRAMES_PER_S,
  leftOutSaid,
  paint,
  playedAfter,
  SPEEDS,
} from "../waves";
import type {
  SchemaJob as Job,
  SchemaLineModel as LineModel,
  SchemaMachine as Machine,
  SchemaWavefieldAxes as WavefieldAxes,
  SchemaWavefieldFrame as WavefieldFrame,
} from "../../schema";

const COMPONENTS: { value: Component; label: string; title: string }[] = [
  { value: "vertical", label: "Vertical", title: "The ground's vertical motion, downward positive" },
  { value: "horizontal", label: "Horizontal", title: "The ground's motion along the line, toward its increasing positions positive" },
];
// The colour bar's name of each, its positive way.
const BAR_LABELS: Record<Component, string> = { vertical: "Vertical motion (down +)", horizontal: "Horizontal motion (right +)" };
// The gain Ctrl and the wheel give the waves, as the records' traces take it.
const [MIN_GAIN, MAX_GAIN] = [0.05, 50];

export function WavesPanel({
  line,
  shot,
  onShot,
}: {
  line: string;
  /** The shot picked, its record's file name: the address's (null, or one not the line's: its
   * first). */
  shot: string | null;
  onShot(shot: string): void;
}) {
  const model = useJson<LineModel>(lineUrls.model(line));
  // Counted once a rerun has ended: the shots with waves listed again, their waves played afresh.
  const [reruns, setReruns] = useState(0);
  const withWaves = useJson<string[]>(lineUrls.withWaves(line), reruns);
  const machine = useJson<Machine>(`${API}/machine`);
  // While a rerun runs (the run bar's: this page's or another's, found or started), the shot it
  // makes again: its job's target, <line>/<shot>.
  const [running, setRunning] = useState(false);
  const [rerunning, setRerunning] = useState<string | null>(null);
  const rerun = (job: Job) => setRerunning(job.target);
  if (model.error) return <Failed title="The line's model could not be read">{model.error}</Failed>;
  if (!model.data) return <Loading what="Reading the line's model…" height={560} />;
  const records = model.data.shot_records;
  const picked = shot !== null && records.includes(shot) ? shot : records[0];
  const index = records.indexOf(picked);
  const held = withWaves.shown ?? [];
  return (
    <>
      <Card
        title="Its waves"
        icon={<WavesIcon size={17} />}
        hint="A shot's waves over the section, kept when the line was made"
        aside={
          <SelectField label="Shot" title="The shot whose waves are shown, by its record" value={picked} onChange={onShot} icon={<PulseIcon size={15} />}>
            {records.map((record) => (
              <option key={record} value={record}>
                {!withWaves.shown || held.includes(record) ? record : `${record} · no waves`}
              </option>
            ))}
          </SelectField>
        }
        className="made-line-card"
      >
        {withWaves.error ? (
          <Failed title="The shots with waves could not be listed">{withWaves.error}</Failed>
        ) : !withWaves.shown ? (
          <Loading what="Listing the shots with waves…" height={480} />
        ) : held.includes(picked) ? (
          <Player key={`${picked} ${reruns}`} line={line} shot={picked} index={index} model={model.data} />
        ) : running && rerunning === `${line}/${picked}` ? (
          <Empty title={`Rerunning ${picked}: its waves play here once SPECFEM2D's run ends.`} />
        ) : (
          <Empty
            title={`This line was made before PAC kept its waves: rerun ${picked} to see them. One SPECFEM2D run, the line's records kept as they are.`}
          />
        )}
      </Card>
      {withWaves.shown && !held.includes(picked) && (
        <RunPanel
          key={picked}
          config={{ drawing: line, record: picked }}
          kind="wavefield"
          target={`${line}/${picked}`}
          missing={machine.data && machine.data.specfem2d === null ? ["SPECFEM2D"] : []}
          summary={
            <span>
              <b>{picked}</b>'s SPECFEM2D run made again, alone, for its waves: the line's records stay as they are
            </span>
          }
          uncounted={(job: Job) => {
            const [jobLine, jobShot] = job.target.split("/");
            return (
              <>
                Rerunning <b>{jobShot}</b>
                {jobLine !== line && ` of ${jobLine}`}: SPECFEM2D's run reports no progress
              </>
            );
          }}
          whole={{ stop: "Nothing of this run is kept: the shot stays without its waves", stopped: "nothing kept" }}
          onRunning={setRunning}
          onFound={rerun}
          onStarted={rerun}
          onDone={() => setReruns((count) => count + 1)}
        />
      )}
    </>
  );
}

/** A shot's waves, read (their axes), then played. */
function Player({ line, shot, index, model }: { line: string; shot: string; index: number; model: LineModel }) {
  const axes = useJson<WavefieldAxes>(lineUrls.waves(line, shot));
  if (axes.error) return <Failed title={`${shot}'s waves could not be read`}>{axes.error}</Failed>;
  if (!axes.data) return <Loading what={`Reading ${shot}'s waves…`} height={480} />;
  return <Playing line={line} shot={shot} index={index} model={model} axes={axes.data} />;
}

/** The frames of shot `shot`'s waves fetched so far (by their index, `count` of them): the one
 * `wanted` (the one shown) first, then the rest in order from it, one at a time, none twice; and
 * what stopped their fetching (null: nothing). */
function useFrames(line: string, shot: string, count: number, wanted: number) {
  const [frames, setFrames] = useState<ReadonlyMap<number, Frame>>(() => new Map());
  const [failure, setFailure] = useState<string | null>(null);
  // The one wanted next, read as each fetch ends.
  const wantedRef = useRef(wanted);
  useEffect(() => {
    wantedRef.current = wanted;
  }, [wanted]);
  useEffect(() => {
    const controller = new AbortController();
    const held = new Map<number, Frame>();
    void (async () => {
      for (let next = frameToFetch(wantedRef.current, count, held); next !== null; next = frameToFetch(wantedRef.current, count, held)) {
        const answer = await fetchJson<WavefieldFrame>(lineUrls.frame(line, shot, next), { signal: controller.signal });
        held.set(next, frameOf(answer));
        setFrames(new Map(held));
      }
    })().catch((error: unknown) => {
      if (!controller.signal.aborted) setFailure(messageOf(error));
    });
    return () => controller.abort();
  }, [line, shot, count]);
  return { frames, failure };
}

/** The spacing of `values` (a grid's axis, equally spaced; 0 for one value). */
const spacing = (values: number[]) => (values.length > 1 ? Math.abs(values[values.length - 1] - values[0]) / (values.length - 1) : 0);

function Playing({
  line,
  shot,
  index,
  model,
  axes,
}: {
  line: string;
  shot: string;
  index: number;
  model: LineModel;
  axes: WavefieldAxes;
}) {
  const count = axes.frame_count;
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [component, setComponent] = useState<Component>("vertical");
  const [gain, setGain] = useState(1);
  const { frames, failure } = useFrames(line, shot, count, frame);
  const plot = useSectionView(model.span_m, model.depth_m, {
    onScaleWheel: (factor) => setGain((now) => Math.min(MAX_GAIN, Math.max(MIN_GAIN, now * factor))),
  });
  const { handlers, cursorM, cursor, zoomBox, hint } = useLooked(plot);
  const { sx, sz, view } = plot;

  // Played: the next frame once fetched, at the speed's pace (a frame arriving leaves it be);
  // the play ends after the last.
  const after = playedAfter(frame, count, frames);
  useEffect(() => {
    if (!playing) return;
    const timer = window.setTimeout(() => {
      if (after === null) setPlaying(false);
      else setFrame(after);
    }, 1_000 / (FRAMES_PER_S * speed));
    return () => window.clearTimeout(timer);
  }, [playing, after, speed]);
  const play = () => {
    if (!playing && frame === count - 1) setFrame(0);
    setPlaying(!playing);
  };

  // The frame shown painted, each grid point a pixel; the last one painted kept while it comes.
  const columns = axes.positions_m.length;
  const rows = axes.elevations_m.length;
  const canvas = useRef<HTMLCanvasElement>(null);
  const shown = frames.get(frame);
  useEffect(() => {
    const context = canvas.current?.getContext("2d");
    if (!context || !shown) return;
    const image = context.createImageData(columns, rows);
    paint(shown[component], gain, image.data);
    context.putImageData(image, 0, 0);
  }, [shown, component, gain, columns, rows]);

  // The grid over the section, each point a cell about it (x along the line, depth: the elevation
  // under the section's top at 0).
  const [acrossM, downM] = [spacing(axes.positions_m), spacing(axes.elevations_m)];
  const [leftM, rightM] = [axes.positions_m[0] - acrossM / 2, axes.positions_m[columns - 1] + acrossM / 2];
  const [topM, bottomM] = [-axes.elevations_m[0] - downM / 2, -axes.elevations_m[rows - 1] + downM / 2];
  // The motion at the grid point under the pointer (none above the surface, or off the grid).
  const pointed = (() => {
    if (!cursorM || !shown || !(acrossM > 0) || !(downM > 0)) return null;
    const column = Math.round((cursorM[0] - axes.positions_m[0]) / acrossM);
    const row = Math.round((cursorM[1] + axes.elevations_m[0]) / downM);
    if (column < 0 || column >= columns || row < 0 || row >= rows) return null;
    const motion = shown[component][row * columns + column];
    return Number.isNaN(motion) ? null : motion;
  })();
  const surfaceM = model.surface_curve_m;
  const timeS = axes.times_s[frame];
  // The receivers the shot's record left out (one at its point), marked and said under it.
  const leftOut = model.shot_left_out_receiver_indices[index];
  const leftOutNote = leftOutSaid(leftOut, model.receiver_positions_m);
  return (
    <div className="waves-stage">
      <div className="waves-view">
        <PlotBox>
          <PlotHead title={`${shot} · its waves`} />
          <div className="made-line-plot">
            <SectionPlot
              plot={plot}
              spanM={model.span_m}
              depthM={model.depth_m}
              label={`${shot}'s waves`}
              cursor={cursor}
              zoomBox={zoomBox}
              underIn="view"
              under={
                <foreignObject
                  x={sx(leftM)}
                  y={sz(topM)}
                  width={Math.max((rightM - leftM) * view.xPxPerM, 0)}
                  height={Math.max((bottomM - topM) * view.zPxPerM, 0)}
                >
                  <canvas ref={canvas} width={columns} height={rows} className="waves-frame" />
                </foreignObject>
              }
              pieces={[...model.interface_pieces_m, ...model.shape_pieces_m].flat().map((pointsM) => ({ pointsM }))}
              surfaceM={surfaceM}
              waterTableM={model.water_table_curve_m}
              receivers={model.receiver_positions_m.map((xM, i) => ({
                xM,
                depthM: standingDepthM(surfaceM, xM, model.receiver_depths_m[i]),
                leftOut: leftOut.includes(i),
              }))}
              shots={[
                {
                  xM: model.shot_positions_m[index],
                  depthM: standingDepthM(surfaceM, model.shot_positions_m[index], model.shot_depths_m[index]),
                },
              ]}
              bar={{ low: -1 / gain, high: 1 / gain, label: BAR_LABELS[component], color: COLOR_MAPS.wave_amplitude }}
              readout={
                cursorM ? (
                  <>
                    <span>{placeText(cursorM)}</span>
                    {pointed !== null && <span>{`Motion ${num(pointed, 2)}`}</span>}
                  </>
                ) : (
                  <span>{`${hint} Ctrl and the wheel scale the motion.`}</span>
                )
              }
              handlers={handlers}
            />
          </div>
        </PlotBox>
        <div className="waves-controls">
          <button
            type="button"
            className="secondary icon"
            aria-label={playing ? "Pause" : "Play"}
            data-tip={playing ? "Pause" : "Play"}
            onClick={play}
          >
            {playing ? <PauseIcon size={16} /> : <PlayIcon size={16} />}
          </button>
          <input
            type="range"
            aria-label="Time"
            min={0}
            max={count - 1}
            step={1}
            value={frame}
            onChange={(event) => setFrame(Number(event.target.value))}
          />
          <span className="waves-time" aria-live="off">
            <b>{`${timeS.toFixed(3)} s`}</b>
            <small>{`frame ${frame + 1} of ${count}`}</small>
          </span>
          <Segmented
            size="sm"
            label="Speed"
            value={String(speed)}
            options={SPEEDS.map((one) => ({ value: String(one), label: `${one}×`, title: `${num(FRAMES_PER_S * one)} frames a second` }))}
            onChange={(value) => setSpeed(Number(value))}
          />
          {/* The motion's scale reset under its component, as a record's under its normalization. */}
          <div className="normalization">
            <Segmented size="sm" label="Component" value={component} options={COMPONENTS} onChange={setComponent} />
            {rescaled(gain) && (
              <button type="button" className="box-reset" onClick={() => setGain(1)}>
                Reset scale
              </button>
            )}
          </div>
        </div>
        {failure ? (
          <Failed title="A frame of the waves could not be read">{failure}</Failed>
        ) : (
          frames.size < count && (
            <p className="note">{`${frames.size} of ${count} frames fetched${shown ? "" : ": this one comes next"}`}</p>
          )
        )}
      </div>
      <div className="waves-record">
        <Gather profile={line} file={shot} kind="shot" spectrum={false} timeS={timeS} />
        {leftOutNote && <p className="note">{leftOutNote}</p>}
      </div>
    </div>
  );
}
