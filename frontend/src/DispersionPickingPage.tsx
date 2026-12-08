import { useCallback, useEffect, useState } from "react";
import { API } from "./api";
import {
  DispersionImageCanvas,
  type DispersionImage,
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
import { useRunFromAddress } from "./components/runAddress";
import {
  PositionRail,
  RailLegend,
  type RailCell,
  type RailTone,
} from "./components/PositionRail";
import { useStoredState } from "./components/stored";
import { judged, railItems, useReceivers, useStageStates, xmidKey } from "./components/railStates";
import { num } from "./components/viz/format";
import type { PartState } from "./components/viz/types";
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
// The line of the hover naming the modes picked, which the page says as the picks are now.
const MODES_LINE = /^\d+ modes? picked: /;

// The mode the lasso picks, as typed: its number's digits alone.
function digits(raw: string): string {
  return raw.replace(/\D/g, "").slice(0, 2);
}

// The lowest mode the window has no curve of: the lasso's next, after a deletion too.
function nextMode(curves: { mode: number }[]): string {
  const taken = new Set(curves.map((curve) => curve.mode));
  let mode = 0;
  while (taken.has(mode)) mode += 1;
  return String(mode);
}

// A position's picks, and who made them: PACo's picker, automatically, or a person, by hand.
interface PositionPicks {
  xmid_m: number;
  modes: number[];
  picked_by?: "auto" | "hand" | null;
}

export default function DispersionPickingPage() {
  // The run and the position, kept when the page is left.
  const [folder, setFolder] = useStoredState("pac.picking.folder", "");

  const [xmidsM, setXmidsM] = useState<number[]>([]);
  const [xmidM, setXmidM] = useStoredState<number | null>(
    "pac.picking.xmid",
    null,
  );

  const [image, setImage] = useState<DispersionImage | null>(null);
  const [pendingPolygon, setPendingPolygon] = useState<
    [number, number][] | null
  >(null);
  // The lasso's mode, as typed (a number, 0 the fundamental mode); none while its field is empty.
  const [modeText, setModeText] = useState("0");
  const mode = modeText === "" ? null : Number(modeText);
  // What a drag on the image does, the lasso first (picking is the page's work); the zoom
  // itself stays from one position to the next.
  const [dragMode, setDragMode] = useStoredState<DragTool>(
    "pac.picking.drag",
    "lasso",
  );

  const [modeCounts, setModeCounts] = useState<ModeCount[]>([]);
  const [pseudoMode, setPseudoMode] = useStoredState<
    "frequency" | "wavelength"
  >("pac.picking.axis", "frequency");
  const [positionPicks, setPositionPicks] = useState<PositionPicks[]>([]);
  // Each window's checks, as Visualization shows them; again after every pick and deletion.
  const [picks, setPicks] = useState(0);
  const { states, loading: statesLoading, parts } = useStageStates(
    folder,
    "dispersion",
    picks,
  );
  // The line's receivers: a window's cell is their spacing wide, whatever the step.
  const { receiverPositionsM, loading: receiversLoading } = useReceivers(folder);

  const [error, setError] = useState<string | null>(null);
  // The window's mode 0 being picked automatically.
  const [autoPicking, setAutoPicking] = useState(false);
  // The positions ("run|xmid") where the automatic picking found no curve, until one is picked.
  const [autoFailed, setAutoFailed] = useState<ReadonlySet<string>>(new Set());
  const failedHere = xmidM !== null && autoFailed.has(`${folder}|${xmidM}`);
  function pickedAt(at: string) {
    setAutoFailed((failed) => {
      const next = new Set(failed);
      next.delete(at);
      return next;
    });
  }
  // Starts true so the first render after picking a folder shows "Loading…"
  // instead of flashing "No positions found" before the effect below runs.
  const [loadingXmids, setLoadingXmids] = useState(true);

  const refreshModes = useCallback(
    (folderName: string) => {
      fetch(`${API}/dispersion_image_modes/${encodeURIComponent(folderName)}`)
        .then(async (res) => {
          if (!res.ok) {
            const body = await res.json().catch(() => null);
            throw new Error(body?.detail ?? `HTTP ${res.status}`);
          }
          return res.json();
        })
        .then((data: ModeCount[]) => setModeCounts(data))
        .catch((err) =>
          setError(err instanceof Error ? err.message : String(err)),
        );
    },
    [],
  );

  const refreshPositionPicks = useCallback((folderName: string) => {
    fetch(
      `${API}/dispersion_picks_by_position/${encodeURIComponent(folderName)}`,
    )
      .then(async (res) => {
        if (!res.ok) {
          const body = await res.json().catch(() => null);
          throw new Error(body?.detail ?? `HTTP ${res.status}`);
        }
        return res.json();
      })
      .then((data: PositionPicks[]) => setPositionPicks(data))
      .catch((err) =>
        setError(err instanceof Error ? err.message : String(err)),
      );
  }, []);

  useEffect(() => {
    // The position is the run's own: choosing another run clears it (chooseRun).
    Promise.resolve().then(() => {
      setImage(null);
      setModeCounts([]);
      setPositionPicks([]);
    });
    if (!folder) {
      Promise.resolve().then(() => setXmidsM([]));
      return;
    }
    Promise.resolve().then(() => setLoadingXmids(true));
    fetch(`${API}/xmids/${encodeURIComponent(folder)}`)
      .then(async (res) => {
        if (!res.ok) {
          const body = await res.json().catch(() => null);
          throw new Error(body?.detail ?? `HTTP ${res.status}`);
        }
        return res.json();
      })
      .then((data: number[]) => setXmidsM(data))
      .catch((err) =>
        setError(err instanceof Error ? err.message : String(err)),
      )
      .finally(() => setLoadingXmids(false));
    refreshModes(folder);
    refreshPositionPicks(folder);
  }, [folder, refreshModes, refreshPositionPicks]);

  function loadImage(folderName: string, imageXmidM: number) {
    Promise.resolve().then(() => setError(null));
    fetch(
      `${API}/dispersion_images/${encodeURIComponent(folderName)}/${imageXmidM}`,
    )
      .then(async (res) => {
        if (!res.ok) {
          const body = await res.json().catch(() => null);
          throw new Error(body?.detail ?? `HTTP ${res.status}`);
        }
        return res.json();
      })
      .then((data: DispersionImage) => {
        setImage(data);
        setPendingPolygon(null);
        setModeText(nextMode(data.curves));
      })
      .catch((err) =>
        setError(err instanceof Error ? err.message : String(err)),
      );
  }

  useEffect(() => {
    if (folder && xmidM !== null) loadImage(folder, xmidM);
  }, [folder, xmidM]);

  // The window's modes picked automatically, as the assistant picks them: the run's windows
  // labelled together, its mode 0 replaced, its other modes picked by hand kept.
  function handleAutoPick() {
    if (folder === "" || xmidM === null) return;
    const at = `${folder}|${xmidM}`;
    setAutoPicking(true);
    setError(null);
    fetch(`${API}/dispersion_images/${encodeURIComponent(folder)}/${xmidM}/pick/auto`, { method: "POST" })
      .then(async (res) => {
        // No mode found: said beside the image, to be picked by hand.
        if (res.status === 422) {
          setAutoFailed((failed) => new Set(failed).add(at));
          return null;
        }
        if (!res.ok) {
          const body = await res.json().catch(() => null);
          throw new Error(body?.detail ?? `HTTP ${res.status}`);
        }
        return res.json();
      })
      .then((data: DispersionImage | null) => {
        if (data === null) return;
        pickedAt(at);
        setImage(data);
        setModeText(nextMode(data.curves));
        refreshModes(folder);
        refreshPositionPicks(folder);
        setPicks((n) => n + 1);
      })
      .catch((err) => setError(err instanceof Error ? err.message : String(err)))
      .finally(() => setAutoPicking(false));
  }

  function handlePick() {
    if (!pendingPolygon || mode === null || folder === "" || xmidM === null) return;
    const at = `${folder}|${xmidM}`;
    setError(null);
    fetch(
      `${API}/dispersion_images/${encodeURIComponent(folder)}/${xmidM}/pick/lasso`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ polygon: pendingPolygon, mode }),
      },
    )
      .then(async (res) => {
        if (!res.ok) {
          const body = await res.json().catch(() => null);
          throw new Error(body?.detail ?? `HTTP ${res.status}`);
        }
        return res.json();
      })
      .then((data: DispersionImage) => {
        pickedAt(at);
        setImage(data);
        setPendingPolygon(null);
        setModeText(nextMode(data.curves));
        refreshModes(folder);
        refreshPositionPicks(folder);
        setPicks((n) => n + 1);
      })
      .catch((err) =>
        setError(err instanceof Error ? err.message : String(err)),
      );
  }

  function handleDelete(curveMode: number) {
    if (folder === "" || xmidM === null) return;
    setError(null);
    fetch(
      `${API}/dispersion_images/${encodeURIComponent(folder)}/${xmidM}/pick/${curveMode}`,
      {
        method: "DELETE",
      },
    )
      .then(async (res) => {
        if (!res.ok) {
          const body = await res.json().catch(() => null);
          throw new Error(body?.detail ?? `HTTP ${res.status}`);
        }
        return res.json();
      })
      .then((data: DispersionImage) => {
        setImage(data);
        setModeText(nextMode(data.curves));
        refreshModes(folder);
        refreshPositionPicks(folder);
        setPicks((n) => n + 1);
      })
      .catch((err) =>
        setError(err instanceof Error ? err.message : String(err)),
      );
  }

  // ← and → step along the line, unless a field has the focus.
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      const target = event.target as HTMLElement | null;
      if (target && ["INPUT", "SELECT", "TEXTAREA"].includes(target.tagName))
        return;
      if (xmidsM.length === 0) return;
      event.preventDefault();
      const at = xmidM === null ? -1 : xmidsM.indexOf(xmidM);
      const next =
        event.key === "ArrowRight"
          ? Math.min(xmidsM.length - 1, at + 1)
          : Math.max(0, at - 1);
      setXmidM(xmidsM[next]);
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [xmidsM, xmidM, setXmidM]);

  const picked = positionPicks.filter((position) => position.modes.length > 0);
  // Each window's curve, as its picks are now: by hand the user's, an automatic one by its
  // measures against their limits, none without a curve; and, its image measured, its image
  // apart, above (as Visualization's line); the hover as Visualization's.
  const cells: RailCell[] = positionPicks.map((position) => {
    const state = states.get(xmidKey(position.xmid_m));
    const whole = judged(state);
    const hasCurve = position.modes.length > 0;
    const hand = hasCurve && position.picked_by === "hand";
    // A part's state against its limits, else none.
    const limits = (part: PartState | undefined) => (part === "pass" || part === "note" ? part : undefined);
    const curve: RailTone = !hasCurve ? "none" : hand ? "hand" : (limits(state?.parts.at(-1)) ?? "auto");
    const image: RailTone | undefined =
      state && state.parts.length > 1 ? (limits(state.parts[0]) ?? "none") : undefined;
    const tone: RailTone = image === undefined ? curve : hand ? "hand" : (whole ?? curve);
    // The hover as Visualization's (its image, then its curve, apart), its curve and its modes
    // as the picks are now.
    const lines = state
      ? state.hover.filter((line) => !MODES_LINE.test(line))
      : [
          `xmid ${num(position.xmid_m, 4)} m`,
          hasCurve ? (hand ? "Curve: picked by hand" : "Curve: picked automatically") : "Curve: not picked",
        ];
    const at = lines.findIndex((line) => line.startsWith("Curve"));
    const now = !hasCurve ? "Curve: not picked" : hand ? "Curve: picked by hand" : undefined;
    if (now !== undefined && at >= 0) lines[at] = now;
    const n = position.modes.length;
    if (hasCurve)
      lines.splice(
        at >= 0 ? at + 1 : lines.length,
        0,
        `${n} mode${n > 1 ? "s" : ""} picked: ${position.modes.map((mode) => modeName(WAVE_TYPE, mode)).join(", ")}`,
      );
    return {
      xmidM: position.xmid_m,
      tone,
      title: lines.join("\n"),
      parts: image === undefined ? undefined : [image, curve],
      modes: position.modes,
    };
  });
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
  const chooseRun = useCallback(
    (next: string) => {
      setXmidM(null);
      setFolder(next);
    },
    [setFolder, setXmidM],
  );
  // A run named in the address, as the assistant's answers link it.
  useRunFromAddress((run) => {
    if (run !== folder) chooseRun(run);
  });

  return (
    <Page
      icon={<CrosshairIcon size={24} />}
      title="Dispersion picking"
      subtitle="Pick the curves on each dispersion image"
      art="picking"
      actions={<RunSelect folder={folder} onChange={chooseRun} />}
    >
      {error && <Callout tone="error">{error}</Callout>}
      {folder && !loadingXmids && xmidsM.length === 0 && (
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
                onClick={setXmidM}
              />
            )}
          </Card>

          {!image && (
            <Empty
              icon={<CrosshairIcon size={22} />}
              title="Choose a window"
            />
          )}

          {image && xmidM !== null && (
            <div className="pick-grid">
              <PlotBox tool={dragMode} onTool={setDragMode}>
              <Card
                icon={<ImageIcon size={17} />}
                title={`xmid ${xmidM.toFixed(2)} m`}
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
                      onClick={() => setXmidM(xmidsM[index - 1])}
                    >
                      <ArrowLeftIcon size={16} />
                    </button>
                    <button
                      type="button"
                      className="secondary icon"
                      data-tip="Next window (→)"
                      disabled={index < 0 || index >= xmidsM.length - 1}
                      onClick={() => setXmidM(xmidsM[index + 1])}
                    >
                      <ArrowRightIcon size={16} />
                    </button>
                  </>
                }
              >
                <DispersionImageCanvas
                  image={image}
                  pendingPolygon={pendingPolygon}
                  onLassoComplete={setPendingPolygon}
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
                    disabled={!pendingPolygon || mode === null}
                  >
                    <span className="pick-number">3</span> Pick
                  </button>
                  <button
                    type="button"
                    className="ghost"
                    onClick={() => setPendingPolygon(null)}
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
                      disabled={autoPicking}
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
                {image.curves.length === 0 ? (
                  <p className="faint">None yet.</p>
                ) : (
                  <ul className="curve-list">
                    {image.curves.map((curve) => (
                      <li key={curve.mode}>
                        <span className="curve-dot" />
                        <strong>{modeName(curve.wave_type, curve.mode)}</strong>
                        <span className="faint">
                          {curve.frequencies_hz.length} point{curve.frequencies_hz.length === 1 ? "" : "s"}
                        </span>
                        {curve.picked_by && (
                          <span className="curve-made">
                            <span className={`viz-origin ${curve.picked_by === "hand" ? "you" : "default"}`}>
                              {PICKED[curve.picked_by]}
                            </span>
                          </span>
                        )}
                        <button
                          type="button"
                          className="danger icon"
                          data-tip={`Delete ${modeName(curve.wave_type, curve.mode)}`}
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
                    version={picks}
                    marker={xmidM ?? undefined}
                    onPick={(position) =>
                      setXmidM(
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
