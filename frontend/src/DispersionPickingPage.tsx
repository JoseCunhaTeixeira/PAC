import { useCallback, useEffect, useState } from "react";
import { API, fetchJson } from "./api";
import { PROCESSING_PLACE, useAddress } from "./components/address";
import {
  DispersionImageCanvas,
  type DispersionImage,
  type WindowPicks,
} from "./components/DispersionImageCanvas";
import { PICK_TOOLS } from "./components/dragTools";
import {
  ArrowLeftIcon,
  ArrowRightIcon,
  CheckIcon,
  CrosshairIcon,
  ImageIcon,
  RulerIcon,
  SparklesIcon,
  SpectrumIcon,
  StrataIcon,
  TrashIcon,
} from "./components/icons";
import {
  Badge,
  BoxTools,
  Callout,
  Card,
  Empty,
  Page,
  PlotBox,
  Segmented,
} from "./components/kit";
import type { DragTool } from "./components/plotBox";
import { RunSelect } from "./components/RunSelect";
import { PickedSection } from "./components/viz/PickedSection";
import {
  answered,
  digits,
  type Lasso,
  type LoadedWindow,
  nextMode,
  pickingCell,
  type PositionPicks,
  sameWindow,
  type WindowAt,
} from "./components/picking";
import {
  PositionRail,
  RailLegend,
  type RailCell,
  type RailTone,
} from "./components/PositionRail";
import { useStoredState } from "./components/stored";
import { railItems, useReceivers, useStageStates, xmidKey } from "./components/railStates";
import { useArrowKeys } from "./components/viz/cells";
import { useJson } from "./components/viz/useJson";
import { modeName, WAVE_TYPE, type ModeCount } from "./components/modes";

// The rail's parts' states in words, in the legend's order: a window's image's, its curve's (by
// its measures against their limits, or by hand).
const IMAGE_TONES: [RailTone, string][] = [
  ["pass", "within limits"],
  ["note", "beyond limits"],
  ["none", "not made"],
];
const CURVE_TONES: [RailTone, string][] = [
  ["pass", "within limits"],
  ["note", "beyond limits"],
  ["auto", "not measured"],
  ["hand", "picked by hand"],
  ["none", "not picked"],
];
// How a curve was picked, its badge.
const PICKED = { auto: "Automatic", hand: "By hand" } as const;
// None yet: the same list from one render to the next.
const NONE: never[] = [];

const messageOf = (err: unknown) => (err instanceof Error ? err.message : String(err));

export default function DispersionPickingPage() {
  // The run and the window: the address's, shared with the inversion pages.
  const [params, update] = useAddress(PROCESSING_PLACE);
  const folder = params.get("run") ?? "";
  const asked = params.get("xmid");
  const xmidM = asked === null || !Number.isFinite(Number(asked)) ? null : Number(asked);
  // The window asked: the card shows it once its image and picks are in.
  const at: WindowAt | null = folder !== "" && xmidM !== null ? { folder, xmidM } : null;
  // The window is the run's own: another run clears it.
  const chooseRun = useCallback((next: string) => update({ run: next, xmid: null }), [update]);
  const chooseWindow = (next: number) => update({ xmid: String(next) });

  // The run's windows, modes and picks by position, read again after every pick and deletion;
  // each its run's own (another run's late answer is none).
  const [pickCount, setPickCount] = useState(0);
  const run = folder ? encodeURIComponent(folder) : null;
  const xmids = useJson<number[]>(run && `${API}/xmids/${run}`);
  const modes = useJson<ModeCount[]>(run && `${API}/dispersion_image_modes/${run}`, pickCount);
  const positions = useJson<PositionPicks[]>(run && `${API}/dispersion_picks_by_position/${run}`, pickCount);
  const xmidsM = xmids.data ?? NONE;
  const modeCounts = modes.data ?? NONE;
  const positionPicks = positions.data ?? NONE;

  // The window's image and its picks, loaded together with the window they are of. While the
  // next window's load, the last one stays, dimmed, titled by its own position, nothing done on
  // it; a load that fails, said for its window.
  const [loaded, setLoaded] = useState<LoadedWindow | null>(null);
  const [failedLoad, setFailedLoad] = useState<{ at: WindowAt; message: string } | null>(null);
  useEffect(() => {
    if (folder === "" || xmidM === null) return;
    let cancelled = false;
    const path = `${encodeURIComponent(folder)}/${xmidM}`;
    Promise.all([
      fetchJson<DispersionImage>(`${API}/dispersion_images/${path}`),
      fetchJson<WindowPicks>(`${API}/dispersion_picks/${path}`),
    ]).then(
      ([image, picks]) => {
        if (!cancelled) setLoaded({ folder, xmidM, image, picks });
      },
      (err) => {
        if (!cancelled) setFailedLoad({ at: { folder, xmidM }, message: messageOf(err) });
      },
    );
    return () => {
      cancelled = true;
    };
  }, [folder, xmidM]);
  // The run's own window, the one asked or the last one while it loads.
  const shown = loaded !== null && loaded.folder === folder ? loaded : null;
  const current = shown !== null && sameWindow(shown, at);
  const loadError = failedLoad !== null && sameWindow(failedLoad.at, at) ? failedLoad.message : null;

  // The lasso, drawn on the window shown: dropped once another is asked.
  const [lasso, setLasso] = useState<Lasso | null>(null);
  if (lasso !== null && !sameWindow(lasso, at)) setLasso(null);
  const pendingPolygon = lasso?.polygon ?? null;
  // The lasso's mode, as typed (a number, 0 the fundamental mode); none while its field is
  // empty: the window's next free mode once its picks come or change.
  const [modeText, setModeText] = useState("0");
  const [modeOf, setModeOf] = useState<WindowPicks | null>(null);
  if (shown !== null && shown.picks !== modeOf) {
    setModeOf(shown.picks);
    setModeText(nextMode(shown.picks.curves));
  }
  const mode = modeText === "" ? null : Number(modeText);
  // What a drag on the image does, the lasso first (picking is the page's work); the zoom
  // itself stays from one position to the next.
  const [dragMode, setDragMode] = useStoredState<DragTool>(
    "pac.picking.drag",
    "lasso",
  );

  const [pseudoMode, setPseudoMode] = useStoredState<
    "frequency" | "wavelength"
  >("pac.picking.axis", "frequency");
  // Each window's checks, as Visualization shows them; again after every pick and deletion.
  const { states, loading: statesLoading, parts } = useStageStates(
    folder,
    "dispersion",
    pickCount,
  );
  // The line's receivers: a window's cell is their spacing wide, whatever the step.
  const { receiverPositionsM, loading: receiversLoading } = useReceivers(folder);

  const [actionError, setActionError] = useState<string | null>(null);
  const error = actionError ?? xmids.error ?? modes.error ?? positions.error;
  // The window's mode 0 being picked automatically.
  const [autoPicking, setAutoPicking] = useState(false);
  // The positions ("run|xmid") where the automatic picking found no curve, until one is picked.
  const [autoFailed, setAutoFailed] = useState<ReadonlySet<string>>(new Set());
  const failedHere = current && autoFailed.has(`${folder}|${xmidM}`);
  function pickedAt(here: WindowAt) {
    setAutoFailed((failed) => {
      const next = new Set(failed);
      next.delete(`${here.folder}|${here.xmidM}`);
      return next;
    });
  }

  // An answer's picks: shown where its window still is, the run's lists read again either way.
  function onAnswer(here: WindowAt, picks: WindowPicks) {
    setLoaded((now) => answered(now, here, picks));
    setPickCount((previousCount) => previousCount + 1);
  }

  // The window's modes picked automatically, as the assistant picks them: the run's windows
  // labelled together, its mode 0 replaced, its other modes picked by hand kept.
  function handleAutoPick() {
    if (!current) return;
    const here: WindowAt = { folder: shown.folder, xmidM: shown.xmidM };
    setAutoPicking(true);
    setActionError(null);
    fetch(`${API}/dispersion_images/${encodeURIComponent(here.folder)}/${here.xmidM}/pick/auto`, { method: "POST" })
      .then(async (res) => {
        // No mode found: said beside the image, to be picked by hand.
        if (res.status === 422) {
          setAutoFailed((failed) => new Set(failed).add(`${here.folder}|${here.xmidM}`));
          return null;
        }
        if (!res.ok) {
          const body = await res.json().catch(() => null);
          throw new Error(body?.detail ?? `HTTP ${res.status}`);
        }
        return res.json();
      })
      .then((data: WindowPicks | null) => {
        if (data === null) return;
        pickedAt(here);
        onAnswer(here, data);
      })
      .catch((err) => setActionError(messageOf(err)))
      .finally(() => setAutoPicking(false));
  }

  function handlePick() {
    if (!current || lasso === null || mode === null) return;
    const here: WindowAt = { folder: lasso.folder, xmidM: lasso.xmidM };
    setActionError(null);
    fetchJson<WindowPicks>(
      `${API}/dispersion_images/${encodeURIComponent(here.folder)}/${here.xmidM}/pick/lasso`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ polygon: lasso.polygon, mode }),
      },
    )
      .then((data) => {
        pickedAt(here);
        setLasso((now) => (now !== null && sameWindow(now, here) ? null : now));
        onAnswer(here, data);
      })
      .catch((err) => setActionError(messageOf(err)));
  }

  function handleDelete(curveMode: number) {
    if (!current) return;
    const here: WindowAt = { folder: shown.folder, xmidM: shown.xmidM };
    setActionError(null);
    fetchJson<WindowPicks>(
      `${API}/dispersion_images/${encodeURIComponent(here.folder)}/${here.xmidM}/pick/${curveMode}`,
      {
        method: "DELETE",
      },
    )
      .then((data) => onAnswer(here, data))
      .catch((err) => setActionError(messageOf(err)));
  }

  // ← and → step along the line, unless a field has the focus.
  useArrowKeys((direction) => {
    if (xmidsM.length === 0) return;
    const index = xmidM === null ? -1 : xmidsM.indexOf(xmidM);
    chooseWindow(xmidsM[direction > 0 ? Math.min(xmidsM.length - 1, index + 1) : Math.max(0, index - 1)]);
  });

  const picked = positionPicks.filter((position) => position.modes.length > 0);
  // Each window's cell, as its picks are now (see pickingCell).
  const cells: RailCell[] = positionPicks.map((position) => pickingCell(position, states.get(xmidKey(position.xmid_m))));
  // What the rail's colours say, each part's states present: the image's, the curve's.
  const imageTones = new Set(cells.flatMap((cell) => (cell.parts ? [cell.parts[0]] : [])));
  const curveTones = new Set(cells.map((cell) => (cell.parts ? cell.parts[1] : cell.tone)));
  // In Visualization's words where its legend has the state.
  const words = (title: string) => parts.find((part) => part.title === title)?.legend;
  const legend = [
    ...(imageTones.size ? [{ title: "Image", items: railItems(IMAGE_TONES, imageTones, words("Image")) }] : []),
    { title: "Curve", items: railItems(CURVE_TONES, curveTones, words("Curve")) },
  ];
  const index = xmidM === null ? -1 : xmidsM.indexOf(xmidM);

  return (
    <Page
      icon={<CrosshairIcon size={24} />}
      title="Dispersion picking"
      subtitle="Pick the curves on each dispersion image"
      art="picking"
      actions={<RunSelect folder={folder} onChange={chooseRun} />}
    >
      {error && <Callout tone="error">{error}</Callout>}
      {xmids.data && xmidsM.length === 0 && (
        <Callout tone="warn">This run has no window.</Callout>
      )}

      {folder && positionPicks.length > 0 && (
        <div className="stack">
          <Card
            icon={<RulerIcon size={17} />}
            title="Windows"
            hint="Click one, or ← →."
            aside={
              <RailLegend groups={legend} modes={picked.some((position) => position.modes.length > 1)}>
                <Badge
                  tone={
                    picked.length === positionPicks.length ? "ok" : "neutral"
                  }
                >
                  {picked.length}/{positionPicks.length} picked
                </Badge>
              </RailLegend>
            }
          >
            {/* Once the checks and the receivers are in, so that no cell changes colour or size
                as they come. */}
            {!statesLoading && !receiversLoading && (
              <PositionRail
                cells={cells}
                receiverPositionsM={receiverPositionsM}
                isActive={(x) => x === xmidM}
                onClick={chooseWindow}
              />
            )}
          </Card>

          {loadError && <Callout tone="error">{`The window's image did not load: ${loadError}`}</Callout>}
          {(at === null || shown === null) && !loadError && (
            <Empty
              icon={<CrosshairIcon size={22} />}
              title={at === null ? "Choose a window" : "Loading the window…"}
            />
          )}

          {at !== null && shown !== null && (
            <div className={`pick-grid${current ? "" : " pick-stale"}`} aria-busy={!current}>
              <PlotBox tool={dragMode} onTool={setDragMode}>
              <Card
                icon={<ImageIcon size={17} />}
                title={`xmid ${shown.xmidM.toFixed(2)} m`}
                hint={
                  dragMode === "lasso"
                    ? "Lasso a mode: the picker follows its ridge."
                    : dragMode === "zoom"
                      ? "Drag a box to zoom; the wheel zooms too."
                      : "Drag to move; the wheel zooms."
                }
                aside={
                  <>
                    <BoxTools options={PICK_TOOLS} />
                    <button
                      type="button"
                      className="secondary icon"
                      data-tip="Previous window (←)"
                      disabled={index <= 0}
                      onClick={() => chooseWindow(xmidsM[index - 1])}
                    >
                      <ArrowLeftIcon size={16} />
                    </button>
                    <button
                      type="button"
                      className="secondary icon"
                      data-tip="Next window (→)"
                      disabled={index < 0 || index >= xmidsM.length - 1}
                      onClick={() => chooseWindow(xmidsM[index + 1])}
                    >
                      <ArrowRightIcon size={16} />
                    </button>
                  </>
                }
              >
                <DispersionImageCanvas
                  image={shown.image}
                  picks={shown.picks}
                  pendingPolygon={pendingPolygon}
                  onLassoComplete={(polygon) => {
                    if (current) setLasso({ folder: shown.folder, xmidM: shown.xmidM, polygon });
                  }}
                  dragMode={dragMode}
                />
                <div className="pick-bar" aria-label="Pick a new curve">
                  <button
                    type="button"
                    className={`pick-step${pendingPolygon ? " done" : dragMode === "lasso" ? " current" : ""}`}
                    data-tip={
                      "Lasso a ridge\nDraw around one mode: the picker follows its ridge"
                    }
                    onClick={() => setDragMode("lasso")}
                  >
                    <i>{pendingPolygon ? <CheckIcon size={12} /> : 1}</i> Lasso
                    a ridge
                  </button>
                  <ArrowRightIcon size={14} />
                  <label
                    className={`pick-step${pendingPolygon && mode !== null ? " done" : pendingPolygon ? " current" : ""}`}
                    data-tip={`Its mode, a number\n0 for ${modeName(WAVE_TYPE, 0)}, the fundamental mode, 1 for ${modeName(WAVE_TYPE, 1)}, the next…`}
                  >
                    <i>
                      {pendingPolygon && mode !== null ? (
                        <CheckIcon size={12} />
                      ) : (
                        2
                      )}
                    </i>{" "}
                    Its mode {WAVE_TYPE}_
                    <input
                      value={modeText}
                      inputMode="numeric"
                      aria-label="Mode number"
                      onChange={(e) => setModeText(digits(e.target.value))}
                    />
                  </label>
                  <ArrowRightIcon size={14} />
                  <button
                    type="button"
                    onClick={handlePick}
                    disabled={!current || !pendingPolygon || mode === null}
                  >
                    <span className="pick-number">3</span> Pick
                  </button>
                  <button
                    type="button"
                    className="ghost"
                    onClick={() => setLasso(null)}
                    disabled={!pendingPolygon}
                  >
                    Clear lasso
                  </button>
                  {/* Apart from the lasso's steps, and wrapped with its "or". */}
                  <span className="pick-auto">
                    or
                    <button
                      type="button"
                      className="tinted"
                      onClick={handleAutoPick}
                      disabled={!current || autoPicking}
                      data-tip={`Labels the modes along the whole line, as PACo does: replaces this window's ${modeName(WAVE_TYPE, 0)}, keeps the modes you picked, adds ${modeName(WAVE_TYPE, 1)} and ${modeName(WAVE_TYPE, 2)} where the image holds them`}
                    >
                      <SparklesIcon size={14} /> {autoPicking ? "Picking…" : "Auto-pick modes"}
                    </button>
                  </span>
                </div>
                {/* Under the button that failed: nothing above it moves. */}
                {failedHere && (
                  <Callout tone="warn" title="Automatic picking failed for this position.">
                    Please review the dispersion image and pick the dispersion curve manually.
                  </Callout>
                )}
              </Card>
              </PlotBox>

              <Card icon={<SpectrumIcon size={17} />} title="Picked curves">
                {shown.picks.curves.length === 0 ? (
                  <p className="faint">None yet.</p>
                ) : (
                  <ul className="curve-list">
                    {shown.picks.curves.map((curve) => (
                      <li key={curve.mode}>
                        <span className="curve-dot" />
                        <strong>{modeName(curve.wave_type, curve.mode)}</strong>
                        <span className="faint">
                          {curve.frequencies_hz.length} point{curve.frequencies_hz.length === 1 ? "" : "s"}
                        </span>
                        <span className="curve-made">
                          <span className={`viz-origin ${shown.picks.picked_by[curve.mode] === "hand" ? "you" : "default"}`}>
                            {PICKED[shown.picks.picked_by[curve.mode]]}
                          </span>
                        </span>
                        <button
                          type="button"
                          className="danger icon"
                          data-tip={`Delete ${modeName(curve.wave_type, curve.mode)}`}
                          disabled={!current}
                          onClick={() => handleDelete(curve.mode)}
                        >
                          <TrashIcon size={15} />
                        </button>
                      </li>
                    ))}
                  </ul>
                )}
              </Card>
            </div>
          )}

          {modeCounts.length > 0 && (
            <Card
              icon={<StrataIcon size={17} />}
              title="Pseudo-sections"
              hint="Click a column to open its window."
              plots
              aside={
                <Segmented
                  size="sm"
                  label="Vertical axis"
                  value={pseudoMode}
                  onChange={setPseudoMode}
                  options={[
                    { value: "frequency", label: "Frequency" },
                    { value: "wavelength", label: "Wavelength" },
                  ]}
                />
              }
            >
              <div className="stack">
                {modeCounts.map((counted) => (
                  <PickedSection
                    key={counted.mode}
                    folder={folder}
                    mode={counted.mode}
                    count={counted.window_count}
                    windows={xmidsM.length}
                    axis={pseudoMode}
                    version={pickCount}
                    marker={xmidM ?? undefined}
                    onPick={(position) =>
                      chooseWindow(
                        xmidsM.reduce(
                          (best, x) =>
                            Math.abs(x - position) < Math.abs(best - position)
                              ? x
                              : best,
                          xmidsM[0],
                        ),
                      )
                    }
                    notSaved="Not saved yet: your next pick saves it, as Measure does on the run's card in Visualization."
                  />
                ))}
              </div>
            </Card>
          )}
        </div>
      )}
    </Page>
  );
}
