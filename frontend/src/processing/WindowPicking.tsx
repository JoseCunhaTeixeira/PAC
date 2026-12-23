import { useEffect, useRef, useState } from "react";
import { API, fetchJson, messageOf, Refused } from "../api";
import { DispersionImageCanvas } from "../plots/DispersionImageCanvas";
import { DRAG_TOOLS, PICK_TOOLS } from "../kit/dragTools";
import { ArrowRightIcon, CheckIcon, ImageIcon, LassoIcon, SparklesIcon, SpectrumIcon, TrashIcon } from "../kit/icons";
import { AskInPlace, Callout, Card, Failed, Loading, NumberInput, PlotBox, StepArrows } from "../kit/kit";
import { useArrowKeys } from "../kit/useArrowKeys";
import { bringIntoView } from "../components/stayPut";
import type { DragTool } from "../kit/plotBox";
import { answered, digits, type Lasso, type LoadedWindow, nextMode, sameWindow, type WindowAt, xmidIndex } from "./picking";
import { useStoredState } from "../kit/stored";
import { modeName, WAVE_TYPE } from "../plots/modes";
import type {
  SchemaDispersionImage as DispersionImage,
  SchemaPicking as Picking,
  SchemaWindowPicks as WindowPicks,
} from "../schema";
import { plural, useWrongCount, xmidText } from "../kit/numbers";
import { useJson } from "../kit/useJson";

// How a curve was picked, its badge.
const PICKED = { auto: "Automatic", hand: "By hand" } as const;


// The longest wavelength Auto-pick keeps, as set on the page (NaN: no limit), kept for the tab.
const REACH_KEY = "pac.picking.reach";

/** Auto-pick, apart from the lasso's steps and wrapped with its "or": the window's mode 0 picked
 * by sigpipe's tracker as the workflow picks it (the image's peaks along the ridge, as a lasso
 * picks them), up to the longest wavelength set beside it (sigpipe's until changed, at least a
 * window length: the user's); waiting while that field is wrong. */
function AutoPick({
  disabled,
  picking,
  onPick,
}: {
  disabled: boolean;
  picking: boolean;
  onPick: (picking: Partial<Picking>) => void;
}) {
  const defaults = useJson<Picking>(`${API}/dispersion/defaults`).data;
  const [kept, setKept] = useStoredState<number | null>(REACH_KEY, null);
  const reach = kept ?? (defaults ? (defaults.max_wavelength_in_window_lengths ?? Number.NaN) : null);
  const wrong = useWrongCount() > 0;
  // Only what was changed: sigpipe's defaults for the rest.
  const changed = kept === null ? {} : { max_wavelength_in_window_lengths: Number.isNaN(kept) ? null : kept };
  return (
    <span className="pick-auto">
      <span className="pick-or">or</span>
      <span className="pick-auto-row">
        <button
          type="button"
          className="tinted"
          onClick={() => onPick(changed)}
          disabled={disabled || picking || wrong}
          data-tip={`Pick ${modeName(WAVE_TYPE, 0)} on this window's image\nReplaces the current one, keeps your other picks`}
        >
          <SparklesIcon size={14} /> {picking ? "Picking…" : `Auto-pick ${modeName(WAVE_TYPE, 0)}`}
        </button>
        {/* Its line kept, hidden, until sigpipe's default is in: nothing under it moves as it
            comes (on a phone, the picked curves a finger aims at). */}
        <label className={reach === null ? "pick-reach waiting" : "pick-reach"}>
          λ ≤
          <NumberInput
            value={reach ?? Number.NaN}
            onChange={setKept}
            min={1}
            optional="any"
            unit="window lengths"
            title={"Longest wavelength to pick\nEmpty means any"}
            aria-label="Longest wavelength Auto-pick keeps"
          />
          window lengths
        </label>
      </span>
    </span>
  );
}

/** A run's window picked, as the Dispersion picking page and the assistant's picking popup pick
 * it: its image with the arrows to the windows `xmidsM` (← → too); beside it, above its picked
 * curves (each deletable), the lasso's steps (its mode, Pick, Clear lasso) and Auto-pick (the
 * user's: on the right, over the list). `onWindow` asks
 * another window; `onPicked` runs after each pick, Auto-pick and deletion. While `frozen` (a job
 * holds the run), its window seen, nothing on it changed: no lasso, its controls greyed. Read
 * again at each `version`, its picks alone at each `picksVersion` (another tab's picks). */
export function WindowPicking({
  folder,
  xmidM,
  xmidsM,
  onWindow,
  onPicked,
  frozen = false,
  version = 0,
  picksVersion = 0,
  maxImageHeightPx,
}: {
  folder: string;
  xmidM: number;
  xmidsM: number[];
  onWindow: (xmidM: number) => void;
  onPicked: () => void;
  frozen?: boolean;
  version?: unknown;
  picksVersion?: unknown;
  /** The image's height at most, where the picking must fit its room (a popup). */
  maxImageHeightPx?: number;
}) {
  // The window asked: the card shows it once its image and picks are in.
  const at: WindowAt = { folder, xmidM };

  // The window's image and its picks, loaded together with the window they are of. While the
  // next window's load, the last one stays, dimmed, titled by its own position, nothing done on
  // it; a load that fails, said for its window.
  const [loaded, setLoaded] = useState<LoadedWindow | null>(null);
  const [failedLoad, setFailedLoad] = useState<{ at: WindowAt; message: string } | null>(null);
  // How many times this page changed the picks (a pick, Auto-pick, a deletion): a read asked
  // before one of them answers older picks, the changed ones kept.
  const picksChanges = useRef(0);
  useEffect(() => {
    let cancelled = false;
    const here = { folder, xmidM };
    const asked = picksChanges.current;
    const windowUrl = `${API}/dispersion/${encodeURIComponent(folder)}/windows/${xmidM}`;
    Promise.all([fetchJson<DispersionImage>(`${windowUrl}/image`), fetchJson<WindowPicks>(`${windowUrl}/picks`)]).then(
      ([image, picks]) => {
        if (cancelled) return;
        const changed = picksChanges.current !== asked;
        setLoaded((now) => ({ ...here, image, picks: changed && now !== null && sameWindow(now, here) ? now.picks : picks }));
      },
      (err) => {
        if (!cancelled) setFailedLoad({ at: here, message: messageOf(err) });
      },
    );
    return () => {
      cancelled = true;
    };
  }, [folder, xmidM, version]);
  // The picks alone read again at each `picksVersion`, the image kept.
  const picksReadAt = useRef(picksVersion);
  useEffect(() => {
    if (picksReadAt.current === picksVersion) return;
    picksReadAt.current = picksVersion;
    let cancelled = false;
    const here = { folder, xmidM };
    const asked = picksChanges.current;
    fetchJson<WindowPicks>(`${API}/dispersion/${encodeURIComponent(folder)}/windows/${xmidM}/picks`).then(
      (picks) => {
        if (!cancelled && picksChanges.current === asked) setLoaded((now) => answered(now, here, picks));
      },
      (err) => {
        if (!cancelled) setFailedLoad({ at: here, message: messageOf(err) });
      },
    );
    return () => {
      cancelled = true;
    };
  }, [folder, xmidM, picksVersion]);
  // The run's own window, the one asked or the last one while it loads.
  const shown = loaded !== null && loaded.folder === folder ? loaded : null;
  const current = shown !== null && sameWindow(shown, at);
  const loadError = failedLoad !== null && sameWindow(failedLoad.at, at) ? failedLoad.message : null;

  // The lasso, drawn on the window shown: dropped once another is asked.
  const [lasso, setLasso] = useState<Lasso | null>(null);
  if (lasso !== null && !sameWindow(lasso, at)) setLasso(null);
  const pendingPolygon = lasso?.vertices ?? null;
  // The lasso's mode, as typed (a number, 0 the fundamental mode); none while its field is
  // empty: the window's next free mode once its picks come or their modes change, kept over a
  // read that changes none.
  const [modeText, setModeText] = useState("0");
  const modesShown =
    shown === null ? null : `${shown.folder}|${shown.xmidM}|${shown.picks.curves.map((curve) => curve.mode).sort((a, b) => a - b).join(",")}`;
  const [modeOf, setModeOf] = useState<string | null>(null);
  if (shown !== null && modesShown !== modeOf) {
    setModeOf(modesShown);
    setModeText(nextMode(shown.picks.curves));
  }
  const mode = modeText === "" ? null : Number(modeText);
  // What a drag on the image does, the lasso first (picking is the page's work); the zoom
  // itself stays from one position to the next.
  const [dragMode, setDragMode] = useStoredState<DragTool>(
    "pac.picking.drag@2",
    "lasso",
  );
  // Frozen: no lasso, the pointer in its place.
  const tool = frozen && dragMode === "lasso" ? "select" : dragMode;

  // What a pick, an automatic picking or a deletion could not do, and why: its window's, said
  // under what failed (a pick's under the pick bar, a deletion's under the curves), gone with it.
  const [actionError, setActionError] = useState<{
    at: WindowAt;
    of: "pick" | "curves";
    title: string;
    reason: string;
  } | null>(null);
  const failed = actionError !== null && sameWindow(actionError.at, at) ? actionError : null;
  // Brought into view as it comes, by the least scroll: under Pick, it may be below the window.
  const failedBox = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (failed !== null && failedBox.current !== null) bringIntoView(failedBox.current);
  }, [failed]);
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
    picksChanges.current += 1;
    setLoaded((now) => answered(now, here, picks));
    onPicked();
  }

  // The window's mode 0 picked automatically, as the workflow picks it: by sigpipe's tracker with
  // `picking` (sigpipe's defaults for what it leaves out), its own mode 0 replaced, its other
  // curves kept.
  function handleAutoPick(picking: Partial<Picking>) {
    if (!current) return;
    const here: WindowAt = { folder: shown.folder, xmidM: shown.xmidM };
    setAutoPicking(true);
    setActionError(null);
    fetchJson<WindowPicks>(`${API}/dispersion/${encodeURIComponent(here.folder)}/windows/${here.xmidM}/picks/auto`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(picking),
    })
      .then((data) => {
        pickedAt(here);
        onAnswer(here, data);
      })
      .catch((err: unknown) => {
        // No mode found: said beside the image, to be picked by hand.
        if (err instanceof Refused && err.status === 422) setAutoFailed((failed) => new Set(failed).add(`${here.folder}|${here.xmidM}`));
        else setActionError({ at: here, of: "pick", title: "Auto-pick failed", reason: messageOf(err) });
      })
      .finally(() => setAutoPicking(false));
  }

  // A lasso's pick being saved: Pick off meanwhile, a second click picking nothing.
  const [lassoPicking, setLassoPicking] = useState(false);
  // The curve whose deletion is asked: its window's, its mode.
  const [deleting, setDeleting] = useState<(WindowAt & { mode: number }) | null>(null);
  function handlePick() {
    if (!current || lasso === null || mode === null || lassoPicking) return;
    const here: WindowAt = { folder: lasso.folder, xmidM: lasso.xmidM };
    setActionError(null);
    setLassoPicking(true);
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
      .catch((err) =>
        setActionError({ at: here, of: "pick", title: "The lassoed curve was not picked", reason: messageOf(err) }),
      )
      .finally(() => setLassoPicking(false));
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
        setActionError({
          at: here,
          of: "curves",
          title: `${modeName(WAVE_TYPE, curveMode)}'s curve was not deleted`,
          reason: messageOf(err),
        }),
      );
  }

  // ← and → step along the profile, unless a field has the focus.
  useArrowKeys((direction) => {
    if (xmidsM.length === 0) return;
    const index = xmidIndex(xmidsM, xmidM);
    onWindow(xmidsM[direction > 0 ? Math.min(xmidsM.length - 1, index + 1) : Math.max(0, index - 1)]);
  });

  const index = xmidIndex(xmidsM, xmidM);
  // The window `offset` away from the one shown, for the step arrows: its index, and its place.
  const stepTo = (offset: number) => {
    const at = index + offset;
    return index >= 0 && at >= 0 && at < xmidsM.length ? { key: String(at), name: xmidText(xmidsM[at]) } : null;
  };

  return (
    <>
      {loadError && <Failed title="Image and picks could not be read">{loadError}</Failed>}
      {shown === null && !loadError && <Loading what="Reading the window…" height={480} />}
      {shown !== null && (
        <div className={`pick-grid${current ? "" : " pick-stale"}`} aria-busy={!current}>
          <PlotBox tool={tool} onTool={setDragMode}>
          <Card
            icon={<ImageIcon size={17} />}
            title={xmidText(shown.xmidM)}
            plots
            tools={frozen ? DRAG_TOOLS : PICK_TOOLS}
            arrows={<StepArrows before={stepTo(-1)} after={stepTo(1)} onSelect={(key) => onWindow(xmidsM[Number(key)])} />}
          >
            <DispersionImageCanvas
              image={shown.image}
              picks={shown.picks}
              pendingPolygon={pendingPolygon}
              onLassoComplete={
                frozen
                  ? undefined
                  : (polygon) => {
                      if (current) setLasso({ folder: shown.folder, xmidM: shown.xmidM, vertices: polygon });
                    }
              }
              dragMode={tool}
              maxHeightPx={maxImageHeightPx}
            />
          </Card>
          </PlotBox>

          <div className="stack pick-side">
          <Card icon={<LassoIcon size={17} />} title="Pick a new curve">
            <fieldset className="frozen" disabled={frozen}>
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
                data-tip={`Mode number\n0 is ${modeName(WAVE_TYPE, 0)}, the fundamental mode. 1 is ${modeName(WAVE_TYPE, 1)}, the next`}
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
              <span className="pick-row">
                <button
                  type="button"
                  onClick={handlePick}
                  disabled={!current || !pendingPolygon || mode === null || lassoPicking}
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
              </span>
              <AutoPick disabled={!current} picking={autoPicking} onPick={handleAutoPick} />
            </div>
            </fieldset>
            {/* Under the button that failed: nothing above it moves. */}
            {failed?.of === "pick" && (
              <div ref={failedBox}>
                <Failed title={failed.title}>{failed.reason}</Failed>
              </div>
            )}
            {failedHere && (
              <Callout tone="warn" title={`Auto-pick found no ${modeName(WAVE_TYPE, 0)}`}>
                Lasso a mode on the image to pick it by hand.
              </Callout>
            )}
          </Card>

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
                    {/* Asked first, over its bin, for this window's curve alone; gone while a job
                        holds the run. */}
                    <AskInPlace
                      asked={!frozen && deleting?.mode === curve.mode && sameWindow(deleting, shown)}
                      question="Delete this curve?"
                      removeLabel="Delete it"
                      onKeep={() => setDeleting(null)}
                      onRemove={() => {
                        setDeleting(null);
                        handleDelete(curve.mode);
                      }}
                    >
                      <button
                        type="button"
                        className="danger icon"
                        aria-label={`Delete ${modeName(curve.wave_type, curve.mode)}`}
                        data-tip={`Delete ${modeName(curve.wave_type, curve.mode)}`}
                        disabled={!current || frozen}
                        onClick={() => setDeleting({ folder: shown.folder, xmidM: shown.xmidM, mode: curve.mode })}
                      >
                        <TrashIcon size={15} />
                      </button>
                    </AskInPlace>
                  </li>
                ))}
              </ul>
            )}
            {failed?.of === "curves" && (
              <div ref={failedBox}>
                <Failed title={failed.title}>{failed.reason}</Failed>
              </div>
            )}
          </Card>
          </div>
        </div>
      )}
    </>
  );
}
