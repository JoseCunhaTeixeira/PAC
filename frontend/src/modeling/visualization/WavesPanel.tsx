// Visualization's waves: the shot picked on the profile from above (the page's), stepped to as the
// Shots tab steps it (UnitSteps, ← and → too), its waves over the section
// played from the files the profile's modeling kept (each run's, every shot it models placed at its own
// place and time), frame by frame, its record's wiggles beside them, a line across them at the
// frame's time. A profile modeled before PAC kept them gets a shot's by its SPECFEM2D run modeled again
// alone (a PAC job, "Rerun this shot"), the profile's records kept as they are; the shots without
// waves marked.

import { useEffect, useMemo, useRef, useState } from "react";
import { API, messageOf, fetchJson } from "../../api";
import { COLOR_MAPS } from "../../plots/colormaps";
import { PauseIcon, PlayIcon, WavesIcon } from "../../kit/icons";
import { Card, Empty, Failed, Loading, PlotBox, PlotHead, Segmented, UnitHead, UnitSteps } from "../../kit/kit";
import { RunPanel } from "../../components/RunPanel";
import { num } from "../../kit/numbers";
import { Gather } from "../../plots/Gather";
import { recordTitle } from "../../plots/profile";
import { rescaled } from "../../plots/useZoom";
import { useJson } from "../../kit/useJson";
import { profileUrls } from "../api";
import { drawnWaterTable, standingDepthM } from "../model";
import { GridCells } from "../GridCells";
import { SectionPlot } from "../SectionPlot";
import { placeReadout, useLooked, useSectionView } from "../sectionView";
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
  SchemaProfileModel as ProfileModel,
  SchemaMachine as Machine,
  SchemaWavefieldAxes as WavefieldAxes,
  SchemaWavefieldFrame as WavefieldFrame,
} from "../../schema";

const COMPONENTS: { value: Component; label: string; title: string }[] = [
  { value: "vertical", label: "Vertical", title: "Vertical motion, positive down" },
  { value: "horizontal", label: "Horizontal", title: "Horizontal motion, positive to the right" },
];
// The colour bar's name of each, its positive way.
const BAR_LABELS: Record<Component, string> = { vertical: "Vertical motion (down +)", horizontal: "Horizontal motion (right +)" };
// The gain Ctrl and the wheel give the waves, as the records' traces take it.
const [MIN_GAIN, MAX_GAIN] = [0.05, 50];

export function WavesPanel({
  profile,
  shots,
  shot,
  onShot,
}: {
  profile: string;
  /** The profile's shots, by their records' file names, in their order. */
  shots: string[];
  /** The shot picked, one of them. */
  shot: string;
  onShot(shot: string): void;
}) {
  const model = useJson<ProfileModel>(profileUrls.model(profile));
  // Counted once a rerun has ended: the shots with waves listed again, their waves played afresh.
  // Listed again at each shot too: a rerun may have ended while another was shown.
  const [reruns, setReruns] = useState(0);
  const withWaves = useJson<string[]>(profileUrls.withWaves(profile), `${reruns} ${shot}`);
  const machine = useJson<Machine>(`${API}/machine`);
  // While a rerun runs (the run bar's: this page's or another's, found or started), the shot it
  // models again: its job's target, <profile>/<shot>.
  const [running, setRunning] = useState(false);
  const [rerunning, setRerunning] = useState<string | null>(null);
  const rerun = (job: Job) => setRerunning(job.target);
  if (model.error) return <Failed title="The profile's model could not be read">{model.error}</Failed>;
  if (!model.data) return <Loading what="Reading the profile's model…" height={560} />;
  const picked = shot;
  const index = model.data.shot_records.indexOf(picked);
  const held = withWaves.shown ?? [];
  // A shot without waves marked, once the shots with waves are listed.
  const waveless = (record: string) => withWaves.shown !== null && !held.includes(record);
  const named = (record: string) => (waveless(record) ? `${record} · no waves` : record);
  return (
    <>
      <Card className="modeled-profile-card">
        <UnitHead
          icon={<WavesIcon size={17} />}
          title={`${recordTitle(picked, model.data.shot_positions_m[index])}${waveless(picked) ? " · no waves" : ""}`}
          arrows={<UnitSteps keys={shots} shown={picked} onSelect={onShot} named={named} />}
        />
        {withWaves.error ? (
          <Failed title="The shots with waves could not be listed">{withWaves.error}</Failed>
        ) : !withWaves.shown ? (
          <Loading what="Listing the shots with waves…" height={480} />
        ) : held.includes(picked) ? (
          <Player key={`${picked} ${reruns}`} profile={profile} shot={picked} index={index} model={model.data} />
        ) : running && rerunning === `${profile}/${picked}` ? (
          <Empty title={`Rerunning ${picked}: waves show when done`} />
        ) : (
          <Empty title={`No waves for ${picked}. Rerun it.`} />
        )}
      </Card>
      {withWaves.shown && !held.includes(picked) && (
        <RunPanel
          key={picked}
          config={{ drawing: profile, record: picked }}
          kind="wavefield"
          target={`${profile}/${picked}`}
          missing={machine.data && machine.data.specfem2d === null ? ["SPECFEM2D"] : []}
          summary={
            <span>
              Run <b>{picked}</b> again for its waves. The records do not change.
            </span>
          }
          uncounted={(job: Job) => {
            const [jobProfile, jobShot] = job.target.split("/");
            return (
              <>
                Rerunning <b>{jobShot}</b>
                {jobProfile !== profile && ` of ${jobProfile}`}: SPECFEM2D reports no progress
              </>
            );
          }}
          whole={{ stop: "The shot stays without its waves", stopped: "nothing kept" }}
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
function Player({ profile, shot, index, model }: { profile: string; shot: string; index: number; model: ProfileModel }) {
  const axes = useJson<WavefieldAxes>(profileUrls.waves(profile, shot));
  if (axes.error) return <Failed title={`${shot}'s waves could not be read`}>{axes.error}</Failed>;
  if (!axes.data) return <Loading what={`Reading ${shot}'s waves…`} height={480} />;
  // Their box above them: what a drag does read where they are drawn as where it is chosen.
  return (
    <PlotBox>
      <Playing profile={profile} shot={shot} index={index} model={model} axes={axes.data} />
    </PlotBox>
  );
}

/** The frames of shot `shot`'s waves fetched so far (by their index, `count` of them): the one
 * `wanted` (the one shown) first, then the rest in order from it, one at a time, none twice; and
 * what stopped their fetching (null: nothing). */
function useFrames(profile: string, shot: string, count: number, wanted: number) {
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
        const answer = await fetchJson<WavefieldFrame>(profileUrls.frame(profile, shot, next), { signal: controller.signal });
        held.set(next, frameOf(answer));
        setFrames(new Map(held));
      }
    })().catch((error: unknown) => {
      if (!controller.signal.aborted) setFailure(messageOf(error));
    });
    return () => controller.abort();
  }, [profile, shot, count]);
  return { frames, failure };
}

/** The spacing of `values` (a grid's axis, equally spaced; 0 for one value). */
const spacing = (values: number[]) => (values.length > 1 ? Math.abs(values[values.length - 1] - values[0]) / (values.length - 1) : 0);

function Playing({
  profile,
  shot,
  index,
  model,
  axes,
}: {
  profile: string;
  shot: string;
  index: number;
  model: ProfileModel;
  axes: WavefieldAxes;
}) {
  const count = axes.frame_count;
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [component, setComponent] = useState<Component>("vertical");
  const [gain, setGain] = useState(1);
  const { frames, failure } = useFrames(profile, shot, count, frame);
  const plot = useSectionView(model.span_m, model.depth_m, {
    onScaleWheel: (factor) => setGain((now) => Math.min(MAX_GAIN, Math.max(MIN_GAIN, now * factor))),
  });
  const { handlers, cursorM, cursor, zoomBox } = useLooked(plot);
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
  const shown = frames.get(frame);
  const paintFrame = useMemo(
    () => (shown ? (pixels: Uint8ClampedArray) => paint(shown[component], gain, pixels) : null),
    [shown, component, gain],
  );

  // The grid over the section, each point a cell about it (x along the profile, depth: the elevation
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
  const surfaceM = model.drawn_surface_m;
  const timeS = axes.times_s[frame];
  // The receivers the shot's record left out (one at its point), marked and said under it.
  const leftOut = model.shot_left_out_receiver_indices[index];
  const leftOutNote = leftOutSaid(leftOut, model.receiver_positions_m);
  return (
    <div className="waves-stage">
      <div className="waves-view">
        <PlotHead title={`${shot} · its waves`} />
        <div className="modeled-profile-plot">
          <SectionPlot
            plot={plot}
            spanM={model.span_m}
            depthM={model.depth_m}
            label={`${shot}'s waves`}
            cursor={cursor}
            zoomBox={zoomBox}
            underIn="view"
            under={
              <GridCells
                x={sx(leftM)}
                y={sz(topM)}
                width={(rightM - leftM) * view.xPxPerM}
                height={(bottomM - topM) * view.zPxPerM}
                columns={columns}
                rows={rows}
                paint={paintFrame}
                className="waves-frame"
              />
            }
            pieces={[...model.interface_pieces_m, ...model.shape_pieces_m].flat().map((pointsM) => ({ pointsM }))}
            surfaceM={surfaceM}
            waterTable={drawnWaterTable(model.drawn_water_table_m, model.water_table_pieces)}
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
            readout={cursorM && [...placeReadout(cursorM), ...(pointed === null ? [] : [`Motion ${num(pointed, 2)}`])]}
            handlers={handlers}
          />
        </div>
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
            options={SPEEDS.map((one) => ({ value: String(one), label: `${one}×`, title: `${num(FRAMES_PER_S * one)} frames per second` }))}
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
            <p className="note">{`${frames.size} of ${count} frames loaded${shown ? "" : ": this one comes next"}`}</p>
          )
        )}
      </div>
      <div className="waves-record">
        <Gather profile={profile} file={shot} kind="shot" spectrum={false} timeS={timeS} />
        {leftOutNote && <p className="note">{leftOutNote}</p>}
      </div>
    </div>
  );
}
