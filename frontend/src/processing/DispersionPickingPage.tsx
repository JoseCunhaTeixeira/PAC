import { useCallback, useEffect, useState } from "react";
import { API, fetchJson, messageOf, Refused } from "../api";
import { PROCESSING_PLACE, useAddress } from "../components/address";
import {
  DispersionImageCanvas,
} from "../plots/DispersionImageCanvas";
import { PICK_TOOLS } from "../kit/dragTools";
import {
  ArrowRightIcon,
  CheckIcon,
  CrosshairIcon,
  ImageIcon,
  RulerIcon,
  SparklesIcon,
  SpectrumIcon,
  StrataIcon,
  TrashIcon,
} from "../kit/icons";
import {
  Badge,
  BoxTools,
  Callout,
  Card,
  Empty,
  Failed,
  Loading,
  NumberInput,
  Page,
  PlotBox,
  Segmented,
  StepArrows,
} from "../kit/kit";
import { useArrowKeys } from "../kit/useArrowKeys";
import type { DragTool } from "../kit/plotBox";
import { RunSelect } from "./RunSelect";
import { PickedSection } from "./visualization/PickedSection";
import {
  answered,
  digits,
  type Lasso,
  type LoadedWindow,
  nextMode,
  pickingCell,
  sameWindow,
  type WindowAt,
  sameXmid,
  xmidIndex,
} from "./picking";
import {
  PositionRail,
  RailLegend,
  type RailCell,
  type RailTone,
} from "./PositionRail";
import { useStoredState } from "../kit/stored";
import { railItems, useReceivers, useRun, useStageStates, xmidKey } from "./railStates";
import { modeName, WAVE_TYPE } from "../plots/modes";
import type {
  SchemaDispersionImage as DispersionImage,
  SchemaLineRules as LineRules,
  SchemaWindowPicks as WindowPicks,
} from "../schema";
import { plural, useWrongCount, xmidText } from "../kit/numbers";
import { useJson } from "../kit/useJson";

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


// The longest wavelength Auto-pick keeps, as set on the page (NaN: no limit), kept for the tab.
const REACH_KEY = "pac.picking.reach";

/** Auto-pick, apart from the lasso's steps and wrapped with its "or": the window's modes picked
 * from the line's labels, up to the longest wavelength set beside it (sigpipe's until changed);
 * waiting while that field is wrong. */
function AutoPick({
  disabled,
  picking,
  onPick,
}: {
  disabled: boolean;
  picking: boolean;
  onPick: (rules: Partial<LineRules>) => void;
}) {
  const defaults = useJson<LineRules>(`${API}/dispersion/defaults`).data;
  const [kept, setKept] = useStoredState<number | null>(REACH_KEY, null);
  const reach = kept ?? (defaults ? (defaults.max_wavelength_in_window_lengths ?? Number.NaN) : null);
  const wrong = useWrongCount() > 0;
  // Only what was changed: sigpipe's defaults for the rest.
  const rules = kept === null ? {} : { max_wavelength_in_window_lengths: Number.isNaN(kept) ? null : kept };
  return (
    <span className="pick-auto">
      or
      <button
        type="button"
        className="tinted"
        onClick={() => onPick(rules)}
        disabled={disabled || picking || wrong}
        data-tip={`Labels the modes along the whole line, as PACo does: replaces this window's ${modeName(WAVE_TYPE, 0)}, keeps the modes you picked, adds ${modeName(WAVE_TYPE, 1)} and ${modeName(WAVE_TYPE, 2)} where the image holds them`}
      >
        <SparklesIcon size={14} /> {picking ? "Picking…" : "Auto-pick modes"}
      </button>
      {reach !== null && (
        <label className="pick-reach">
          λ ≤
          <NumberInput
            value={reach}
            onChange={setKept}
            gt={0}
            optional="any"
            unit="window lengths"
            title="Longest wavelength Auto-pick keeps; empty: any"
            aria-label="Longest wavelength Auto-pick keeps"
          />
          window lengths
        </label>
      )}
    </span>
  );
}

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

  // The run's windows, modes and picks by position, its modes and picks read again after every
  // pick and deletion.
  const [pickCount, setPickCount] = useState(0);
  const run = useRun(folder, pickCount);
  const { xmidsM, modeCounts, positionPicks } = run;

  // The window's image and its picks, loaded together with the window they are of. While the
  // next window's load, the last one stays, dimmed, titled by its own position, nothing done on
  // it; a load that fails, said for its window.
  const [loaded, setLoaded] = useState<LoadedWindow | null>(null);
  const [failedLoad, setFailedLoad] = useState<{ at: WindowAt; message: string } | null>(null);
  useEffect(() => {
    if (folder === "" || xmidM === null) return;
    let cancelled = false;
    const windowUrl = `${API}/dispersion/${encodeURIComponent(folder)}/windows/${xmidM}`;
    Promise.all([fetchJson<DispersionImage>(`${windowUrl}/image`), fetchJson<WindowPicks>(`${windowUrl}/picks`)]).then(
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
  const pendingPolygon = lasso?.vertices ?? null;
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

  // What a pick, an automatic picking or a deletion could not do, and why.
  const [actionError, setActionError] = useState<{ title: string; reason: string } | null>(null);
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

  // The window's modes picked automatically, as the agent picks them: the run's windows
  // labelled together by `rules` (sigpipe's defaults for what they leave out), its mode 0
  // replaced, its other modes picked by hand kept.
  function handleAutoPick(rules: Partial<LineRules>) {
    if (!current) return;
    const here: WindowAt = { folder: shown.folder, xmidM: shown.xmidM };
    setAutoPicking(true);
    setActionError(null);
    fetchJson<WindowPicks>(`${API}/dispersion/${encodeURIComponent(here.folder)}/windows/${here.xmidM}/picks/auto`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(rules),
    })
      .then((data) => {
        pickedAt(here);
        onAnswer(here, data);
      })
      .catch((err: unknown) => {
        // No mode found: said beside the image, to be picked by hand.
        if (err instanceof Refused && err.status === 422) setAutoFailed((failed) => new Set(failed).add(`${here.folder}|${here.xmidM}`));
        else setActionError({ title: "The window's curves were not picked automatically", reason: messageOf(err) });
      })
      .finally(() => setAutoPicking(false));
  }

  function handlePick() {
    if (!current || lasso === null || mode === null) return;
    const here: WindowAt = { folder: lasso.folder, xmidM: lasso.xmidM };
    setActionError(null);
    fetchJson<WindowPicks>(
      `${API}/dispersion/${encodeURIComponent(here.folder)}/windows/${here.xmidM}/picks/lasso`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lasso_vertices: lasso.vertices, mode }),
      },
    )
      .then((data) => {
        pickedAt(here);
        setLasso((now) => (now !== null && sameWindow(now, here) ? null : now));
        onAnswer(here, data);
      })
      .catch((err) => setActionError({ title: "The lassoed curve was not picked", reason: messageOf(err) }));
  }

  function handleDelete(curveMode: number) {
    if (!current) return;
    const here: WindowAt = { folder: shown.folder, xmidM: shown.xmidM };
    setActionError(null);
    fetchJson<WindowPicks>(
      `${API}/dispersion/${encodeURIComponent(here.folder)}/windows/${here.xmidM}/picks/${curveMode}`,
      {
        method: "DELETE",
      },
    )
      .then((data) => onAnswer(here, data))
      .catch((err) =>
        setActionError({ title: `${modeName(WAVE_TYPE, curveMode)}'s curve was not deleted`, reason: messageOf(err) }),
      );
  }

  // ← and → step along the line, unless a field has the focus.
  useArrowKeys((direction) => {
    if (xmidsM.length === 0) return;
    const index = xmidM === null ? -1 : xmidIndex(xmidsM, xmidM);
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
  const index = xmidM === null ? -1 : xmidIndex(xmidsM, xmidM);
  // The window `offset` away from the one shown, for the step arrows: its index, and its place.
  const stepTo = (offset: number) => {
    const at = index + offset;
    return index >= 0 && at >= 0 && at < xmidsM.length ? { key: String(at), name: xmidText(xmidsM[at]) } : null;
  };

  return (
    <Page
      icon={<CrosshairIcon size={24} />}
      title="Dispersion picking"
      subtitle="Pick the curves on each dispersion image"
      art="picking"
      actions={<RunSelect folder={folder} onChange={chooseRun} />}
    >
      {run.error && <Failed title="The run's windows and picks could not be read">{run.error}</Failed>}
      {actionError && <Failed title={actionError.title}>{actionError.reason}</Failed>}
      {run.windows.data && xmidsM.length === 0 && (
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
            {statesLoading || receiversLoading ? (
              <Loading what="Reading the windows' states…" height={57} />
            ) : (
              <PositionRail
                cells={cells}
                receiverPositionsM={receiverPositionsM}
                isActive={(x) => xmidM !== null && sameXmid(x, xmidM)}
                onClick={chooseWindow}
              />
            )}
          </Card>

          {loadError && <Failed title="The window's image and picks could not be read">{loadError}</Failed>}
          {at === null && <Empty icon={<CrosshairIcon size={22} />} title="Choose a window" />}
          {at !== null && shown === null && !loadError && <Loading what="Reading the window…" height={480} />}

          {at !== null && shown !== null && (
            <div className={`pick-grid${current ? "" : " pick-stale"}`} aria-busy={!current}>
              <PlotBox tool={dragMode} onTool={setDragMode}>
              <Card
                icon={<ImageIcon size={17} />}
                title={xmidText(shown.xmidM)}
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
                    <StepArrows before={stepTo(-1)} after={stepTo(1)} onSelect={(key) => chooseWindow(xmidsM[Number(key)])} />
                  </>
                }
              >
                <DispersionImageCanvas
                  image={shown.image}
                  picks={shown.picks}
                  pendingPolygon={pendingPolygon}
                  onLassoComplete={(polygon) => {
                    if (current) setLasso({ folder: shown.folder, xmidM: shown.xmidM, vertices: polygon });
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
                  <AutoPick disabled={!current} picking={autoPicking} onPick={handleAutoPick} />
                </div>
                {/* Under the button that failed: nothing above it moves. */}
                {failedHere && (
                  <Callout tone="warn" title="Auto-pick found no mode in this window">
                    Lasso the mode on the image to pick its curve by hand.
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
                          {plural(curve.frequencies_hz.length, "point")}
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
