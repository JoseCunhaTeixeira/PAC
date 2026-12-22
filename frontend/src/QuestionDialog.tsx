import { useId, useState } from "react";
import { API } from "./api";
import { CheckIcon, CrossIcon } from "./kit/icons";
import { Badge, Callout, Failed, Segmented } from "./kit/kit";
import { useModal } from "./kit/modal";
import { useTouchScreen } from "./kit/media";
import { xmidText } from "./kit/numbers";
import { useStoredState } from "./kit/stored";
import { useJson } from "./kit/useJson";
import { CURVE_COLORS } from "./plots/modes";
import { axisTicks } from "./plots/useZoom";
import { sameXmid } from "./processing/picking";
import { PickingPopup } from "./processing/PickingPopup";
import { useRun } from "./processing/railStates";
import { holdSaid, holdTone, useRunHold } from "./components/runHold";
import { PickedSection } from "./processing/visualization/PickedSection";
import { type Answer, answerText, leftOutPlaces, loweredChip, NO_CURVE, noPictureTip, PICKED_BY_YOU, windowCheck } from "./question";
import "./QuestionDialog.css";
import type {
  SchemaDispersionCurve as DispersionCurve,
  SchemaPicture as Picture,
  SchemaQuestion as Question,
  SchemaWindowCurves as WindowCurves,
} from "./schema";

// The pictures' widths (px), as the size control names them, and their height to their width.
const PICTURE_WIDTHS_PX = { S: 96, M: 140, L: 200 } as const;
type PictureSize = keyof typeof PICTURE_WIDTHS_PX;
const PICTURE_ASPECT = 0.75;
// The room left of a picture's frame and under it for its ticks' values, and a tick's length (px).
const TICKS_LEFT_PX = 28;
const TICKS_BELOW_PX = 14;
const TICK_PX = 3;
// A window's frame at the picks around its picture: its button's padding and border (px).
const FRAME_PX = 10;
// The ticks kept at a picture's extents: within this fraction of its range past them.
const EXTENT_MARGIN = 1e-6;

/** A window's curves among a run's (`curves`, by window; null while read: none), by its middle
 * `xmidM`. */
function curvesOf(curves: readonly WindowCurves[] | null, xmidM: number): DispersionCurve[] {
  return curves?.find((window) => sameXmid(window.xmid_m, xmidM))?.curves ?? [];
}

/** A picture's address: a file of its question's session folder (PACo's). */
function pictureUrl(question: Question, picture: Picture): string {
  return `${API}/agent/pictures/${[...question.session.split("/"), ...picture.file.split("/")].map(encodeURIComponent).join("/")}`;
}

/** A dispersion image's picture (PACo's: its image alone) in a frame drawn here, ticked from its
 * extents, frequency along and velocity up; a window's `curves` over it, in the image's colours. */
function PictureFrame({ url, picture, widthPx, curves = [] }: { url: string; picture: Picture; widthPx: number; curves?: DispersionCurve[] }) {
  const heightPx = Math.round(widthPx * PICTURE_ASPECT);
  const { min_frequency_hz: lowHz, max_frequency_hz: highHz } = picture;
  const { min_velocity_m_per_s: slowMPerS, max_velocity_m_per_s: fastMPerS } = picture;
  const xOf = (frequencyHz: number) => ((frequencyHz - lowHz) / (highHz - lowHz)) * widthPx;
  const yOf = (velocityMPerS: number) => ((fastMPerS - velocityMPerS) / (fastMPerS - slowMPerS)) * heightPx;
  const inside = (value: number, low: number, high: number) => {
    const marginOf = (high - low) * EXTENT_MARGIN;
    return value >= low - marginOf && value <= high + marginOf;
  };
  const across = axisTicks(lowHz, highHz, widthPx, "across");
  const up = axisTicks(slowMPerS, fastMPerS, heightPx, "up");
  return (
    <svg className="question-picture" width={TICKS_LEFT_PX + widthPx + 1} height={heightPx + TICKS_BELOW_PX + 1}>
      <g transform={`translate(${TICKS_LEFT_PX} 0.5)`}>
        <image href={url} width={widthPx} height={heightPx} preserveAspectRatio="none" />
        {curves.map((curve, i) => (
          <polyline
            key={curve.mode}
            data-mode={curve.mode}
            stroke={CURVE_COLORS[i % CURVE_COLORS.length]}
            points={curve.frequencies_hz.map((frequencyHz, k) => `${xOf(frequencyHz)},${yOf(curve.velocities_m_per_s[k])}`).join(" ")}
          />
        ))}
        <rect className="question-picture-frame" width={widthPx} height={heightPx} />
        {across.values
          .filter((value) => inside(value, lowHz, highHz))
          .map((value) => (
            <g key={`f${value}`} transform={`translate(${xOf(value)} ${heightPx})`}>
              <line y2={TICK_PX} />
              <text y={TICK_PX + 9} textAnchor="middle">
                {across.label(value)}
              </text>
            </g>
          ))}
        {up.values
          .filter((value) => inside(value, slowMPerS, fastMPerS))
          .map((value) => (
            <g key={`v${value}`} transform={`translate(0 ${yOf(value)})`}>
              <line x2={-TICK_PX} />
              <text x={-TICK_PX - 2} dy="0.32em" textAnchor="end">
                {up.label(value)}
              </text>
            </g>
          ))}
      </g>
    </svg>
  );
}

/** Where a row has no picture: hatched, as big as a picture with its ticks; `tip` says why. */
function NoPicture({ widthPx, error, picks }: { widthPx: number; error: string | null | undefined; picks: boolean }) {
  // A window that failed drawn apart from a place no window fits.
  const failed = Boolean(error) || picks;
  return (
    <div className={failed ? "question-none failed" : "question-none"} data-tip={noPictureTip(error, picks)}>
      <span style={{ width: widthPx, height: Math.round(widthPx * PICTURE_ASPECT) }} />
    </div>
  );
}

/** A set's table: a row per value, its pictures at the places along the profile, the row labels and
 * the places sticky; a click on a row selects it (`onSelect`; without it, read-only, the row
 * `kept` marked). */
function SetTable({
  question,
  widthPx,
  selected,
  onSelect,
  kept = null,
}: {
  question: Question;
  widthPx: number;
  selected: number | null;
  onSelect?: (row: number) => void;
  kept?: number | null;
}) {
  const group = useId();
  return (
    <div className="question-table-wrap">
      <table className={onSelect ? "question-table" : "question-table read-only"}>
        <thead>
          <tr>
            <th scope="col">Row</th>
            {question.places_m.map((xmidM) => (
              <th key={xmidM} scope="col">
                {xmidText(xmidM)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {question.rows.map((row, index) => (
            <tr
              key={index}
              className={selected === index ? "selected" : undefined}
              onClick={onSelect && (() => onSelect(index))}
            >
              <th scope="row">
                <label className="question-row">
                  <input
                    type="radio"
                    name={group}
                    checked={selected === index}
                    disabled={!onSelect}
                    onChange={() => onSelect?.(index)}
                    aria-label={answerText({ kind: "row", number: index + 1, label: row.label })}
                  />
                  <span className="question-row-number">{index + 1}</span>
                  <span className="question-row-text">
                    <strong>{row.label}</strong>
                    {row.detail && <small>{row.detail}</small>}
                    {/* What keeping it changes in the cleaning, where the rows' cleanings differ. */}
                    {row.cleaning && <small className="question-row-cleaning">{row.cleaning}</small>}
                  </span>
                  {kept === index && <Badge tone="ok">Kept</Badge>}
                </label>
              </th>
              {row.pictures.map((picture, place) => (
                <td key={place}>
                  {picture ? (
                    <>
                      <PictureFrame url={pictureUrl(question, picture)} picture={picture} widthPx={widthPx} />
                      {/* A window off its column (an even length's, half a spacing): its own middle. */}
                      {!sameXmid(picture.xmid_m, question.places_m[place]) && (
                        <small className="question-own-place">{xmidText(picture.xmid_m)}</small>
                      )}
                    </>
                  ) : (
                    <NoPicture widthPx={widthPx} error={row.errors?.[place]} picks={false} />
                  )}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** The picks' question: the profile's picked pseudo-sections (a column's click picks the nearest of
 * the `pickable` windows, those with an image, by hand), then every window's picture along the
 * profile with its `curves` as picked now (read again at each `version`), and its check: PACo's,
 * badged Refused or Marked, said on its hover, or yours where you picked it by hand here
 * (`pickedHere`, by place: picked by you while its mode 0 is picked), no curve where its mode 0
 * is gone (`curveless`); the windows' head counts them. A click on a picture leaves its window
 * out, or takes it back, All and None every one (`onLeaveAllOut`); one with no curve stays out. */
function Picks({
  question,
  widthPx,
  pickable,
  leftOut,
  pickedHere,
  curves,
  curveless,
  onLeaveOut,
  onLeaveAllOut,
  onPickByHand,
  version,
}: {
  question: Question;
  widthPx: number;
  pickable: number[];
  leftOut: ReadonlySet<number>;
  pickedHere: ReadonlySet<number>;
  curves: { data: WindowCurves[] | null; error: string | null };
  curveless: ReadonlySet<number>;
  onLeaveOut: (place: number) => void;
  onLeaveAllOut: (out: boolean) => void;
  onPickByHand: (xmidM: number) => void;
  version: number;
}) {
  const touch = useTouchScreen();
  const run = question.run ?? "";
  const [row] = question.rows;
  const { xmidsM, modeCounts } = useRun(run, version);
  const [axis, setAxis] = useStoredState<"frequency" | "wavelength">("pac.picking.axis", "frequency");
  const nearest = (positionM: number) =>
    pickable.reduce((best, xmidM) => (Math.abs(xmidM - positionM) < Math.abs(best - positionM) ? xmidM : best), pickable[0]);
  const curvesAt = (xmidM: number) => curvesOf(curves.data, xmidM);
  // A window's check as it stands: no curve once its mode 0 is gone (PACo's where it found none),
  // yours where you picked it by hand here, else PACo's.
  const judgedAt = (xmidM: number, place: number) => {
    const pacos = question.windows.find((state) => sameXmid(state.xmid_m, xmidM));
    if (curveless.has(place)) return pacos?.marks.some((mark) => mark.check === "no_curve") ? pacos : NO_CURVE;
    return pickedHere.has(place) ? PICKED_BY_YOU : pacos;
  };
  const checks = question.places_m.map((xmidM, place) => windowCheck(judgedAt(xmidM, place)));
  const counts = (["Refused", "Marked"] as const).map((badge) => ({ badge, count: checks.filter((check) => check.badge === badge).length }));
  const head = [row.detail, ...counts.filter(({ count }) => count > 0).map(({ badge, count }) => `${count} ${badge.toLowerCase()}`)].join(", ");
  return (
    <>
      <section className="question-section">
        <div className="question-section-head">
          <h3>Picked along the profile</h3>
          <Segmented
            size="sm"
            label="Vertical axis"
            value={axis}
            onChange={setAxis}
            options={[
              { value: "frequency", label: "Frequency" },
              { value: "wavelength", label: "Wavelength" },
            ]}
          />
        </div>
        {modeCounts.length === 0 && <p className="faint">No window has a curve.</p>}
        {modeCounts.map((counted) => (
          <PickedSection
            key={counted.mode}
            folder={run}
            mode={counted.mode}
            count={counted.window_count}
            windows={xmidsM.length}
            axis={axis}
            version={version}
            onPick={(positionM) => {
              if (pickable.length > 0) onPickByHand(nearest(positionM));
            }}
            notSaved="Not saved yet. Your next pick saves it."
          />
        ))}
      </section>
      {curves.error && <Failed title="The curves could not be read">{curves.error}</Failed>}
      <div className="question-section-head">
        <h3>Windows</h3>
        <span className="question-windows-count faint">{head}</span>
        <span className="rail-actions">
          <button type="button" className="ghost" data-tip="Every window in" onClick={() => onLeaveAllOut(false)}>
            All
          </button>
          <button type="button" className="ghost" data-tip="Every window left out" onClick={() => onLeaveAllOut(true)}>
            None
          </button>
        </span>
      </div>
      {/* Even columns, each a frame wide at least, its caption wrapping under it. */}
      <div
        className="question-windows"
        style={{ gridTemplateColumns: `repeat(auto-fill, minmax(${TICKS_LEFT_PX + widthPx + 1 + FRAME_PX}px, 1fr))` }}
      >
        {question.places_m.map((xmidM, place) => {
          const picture = row.pictures[place];
          const out = leftOut.has(place);
          const { badge, lines } = checks[place];
          const clicking = curveless.has(place)
            ? ["Left out", "Pick it by hand to invert it"]
            : out
              ? ["Left out", touch ? "Tap to invert it again" : "Click to invert it again"]
              : [touch ? "Tap to leave it out" : "Click to leave it out"];
          return (
            <figure key={xmidM} className={out ? "question-window left-out" : "question-window"}>
              {picture ? (
                <button
                  type="button"
                  className="question-window-picture"
                  aria-pressed={out}
                  aria-disabled={curveless.has(place) || undefined}
                  aria-label={xmidText(xmidM)}
                  data-xmid-m={xmidM}
                  data-tip={[...lines, ...clicking].join("\n")}
                  onClick={() => {
                    if (!curveless.has(place)) onLeaveOut(place);
                  }}
                >
                  <PictureFrame url={pictureUrl(question, picture)} picture={picture} widthPx={widthPx} curves={curvesAt(xmidM)} />
                  {badge !== null && (
                    <span className="question-window-badge">
                      <Badge tone={badge === "Refused" ? "bad" : "warn"}>{badge}</Badge>
                    </span>
                  )}
                  {out && <span className="question-left-out">Left out</span>}
                </button>
              ) : (
                <NoPicture widthPx={widthPx} error={row.errors?.[place]} picks />
              )}
              <figcaption>
                <span>{xmidText(xmidM)}</span>
                {picture && (
                  <button type="button" className="ghost" onClick={() => onPickByHand(xmidM)}>
                    Pick by hand
                  </button>
                )}
              </figcaption>
            </figure>
          );
        })}
      </div>
    </>
  );
}

/** The choosing page: the assistant's `question` over the chat while `open`, a set's rows to keep
 * one, or the picks to leave windows out and invert, and a remark typed at any step, sent alone in
 * place of the choice; Close and Escape (`onClose`) leave the row selected, the windows left out
 * and the remark as they are, until an answer, which `onAnswer` is given (the chat sends it as the
 * user's message, with the question it answers). The
 * picks start from the windows the question leaves out (yours and those PACo refused), the user's
 * clicks over them kept in the tab while those stand; a window picked by hand in the popup is the
 * user's from then on, and back in. Without `onAnswer`, a set as it was asked, read-only: the row
 * kept (`kept`, a run's history's) marked, nothing to send. */
export function QuestionDialog({
  question,
  open,
  onClose,
  onAnswer,
  kept = null,
}: {
  question: Question;
  open: boolean;
  onClose: () => void;
  onAnswer?: (answer: Answer) => void;
  kept?: number | null;
}) {
  const touch = useTouchScreen();
  const readOnly = onAnswer === undefined;
  const modal = useModal(open, onClose);
  const titleId = useId();
  const [size, setSize] = useStoredState<PictureSize>("pac.assistant.pictures", "M");
  // The row selected, kept while the page closes as its answer runs: a stop finds it again.
  const [selected, setSelected] = useStoredState<number | null>(
    `pac.assistant.selected.${question.session}.${question.number}`,
    null,
  );
  const [clicked, setClicked] = useStoredState<Record<number, boolean>>(
    `pac.assistant.left-out.${question.run ?? ""}.${question.left_out_m.join(",")}`,
    {},
  );
  const [pickedHere, setPickedHere] = useStoredState<number[]>(`pac.assistant.picked-here.${question.session}.${question.number}`, []);
  const [typed, setTyped] = useState("");
  // The window picked by hand in the popup, and the picks made there, counted.
  const [pickingAt, setPickingAt] = useState<number | null>(null);
  const [pickCount, setPickCount] = useState(0);

  const set = question.kind === "set";
  const lowered = question.lowered ? loweredChip(question.lowered) : null;
  const [row] = question.rows;
  // At the picks: the run's curves as picked now, read again after each pick in the popup; a
  // window with an image and no mode 0 among them (once read) has nothing to invert: left out.
  const curves = useJson<WindowCurves[]>(
    set || question.run === null ? null : `${API}/dispersion/${encodeURIComponent(question.run)}/curves`,
    pickCount,
  );
  const curveless = new Set(
    question.places_m.flatMap((xmidM, place) =>
      curves.data !== null && row.pictures[place] && !curvesOf(curves.data, xmidM).some((curve) => curve.mode === 0) ? [place] : [],
    ),
  );
  const clickedOut = leftOutPlaces(question.places_m, question.left_out_m, clicked);
  const leftOut = new Set(question.places_m.flatMap((_, place) => (clickedOut.has(place) || curveless.has(place) ? [place] : [])));
  // No window with mode 0 picked left in: nothing to invert, which PACo refuses.
  const nothingToInvert = question.places_m.every(
    (xmidM, place) => leftOut.has(place) || (curves.data !== null && !curvesOf(curves.data, xmidM).some((curve) => curve.mode === 0)),
  );
  // The remark typed, sent alone; else the choice: a set's row, or the picks inverted.
  const answer: Answer | null =
    typed.trim() !== ""
      ? { kind: "typed", text: typed }
      : set
        ? selected === null
          ? null
          : { kind: "row", number: selected + 1, label: question.rows[selected].label }
        : { kind: "invert", leftOutM: [...leftOut].map((place) => question.places_m[place]) };
  // The button says what it sends: a set's row computing the profile reads Compute.
  const sending = answer?.kind === "typed" ? "Send" : set ? (question.computes_profile ? "Compute" : "Send") : "Invert";
  // At the picks, while open: a job holding the run (computing it, inverting it) holds Invert back.
  const hold = useRunHold(!set && !readOnly && open && question.run !== null ? question.run : "");
  const held = hold !== null && answer?.kind !== "typed";
  const pickable = set ? [] : question.places_m.filter((_, place) => row.pictures[place] !== null);

  function leaveOut(place: number) {
    setClicked((previous) => ({ ...previous, [place]: !leftOut.has(place) }));
  }

  // Every window left out, or every one in (those with no curve stay out).
  function leaveAllOut(out: boolean) {
    setClicked(Object.fromEntries(question.places_m.map((_, place) => [place, out])));
  }

  // A pick in the popup: its window's curve the user's (PACo's checks no longer judge it), in.
  function pickedByHand() {
    setPickCount((previousCount) => previousCount + 1);
    const place = question.places_m.findIndex((placeM) => pickingAt !== null && sameXmid(placeM, pickingAt));
    if (place < 0) return;
    setPickedHere((previous) => (previous.includes(place) ? previous : [...previous, place]));
    setClicked((previous) => ({ ...previous, [place]: false }));
  }

  return (
    <>
      <dialog {...modal} className="modal question-dialog" aria-labelledby={titleId}>
        <header className="modal-head">
          <div className="question-head">
            <div className="question-title">
              <Badge tone="accent">
                Step {question.step_number} of {question.step_count}
              </Badge>
              <h2 id={titleId}>{question.title}</h2>
            </div>
            <p>
              {readOnly
                ? "As it was asked. The row kept is marked."
                : set
                  ? "Keep one row for the whole profile. Its images run along the profile, left to right."
                  : touch
                    ? "Tap a window to leave it out. Pick by hand to change its curve."
                    : "Click a window to leave it out. Pick by hand to change its curve."}
            </p>
            {/* The steps kept, each a way back to it (a remark, sent as the user sends it), then
                the step asked. */}
            <div className="chips question-steps">
              {question.kept.map((kept) =>
                readOnly ? (
                  <span key={kept.title} className="chip">
                    <CheckIcon size={12} /> {kept.title}: {kept.label}
                  </span>
                ) : (
                  <button
                    key={kept.title}
                    type="button"
                    className="chip"
                    data-tip="Go back to this step"
                    onClick={() => setTyped(`Go back to the ${kept.title} step`)}
                  >
                    <CheckIcon size={12} /> {kept.title}: {kept.label}
                  </button>
                ),
              )}
              {Object.entries(question.given ?? {}).map(([name, value]) => (
                <span key={name} className="chip" data-tip="Your setting, over every row">
                  {name} {typeof value === "string" ? value : JSON.stringify(value)}
                </span>
              ))}
              {lowered && (
                <span className="chip" data-tip={lowered.tip}>
                  {lowered.text}
                </span>
              )}
              <span className="question-step-now" aria-current="step">
                {question.title}
              </span>
            </div>
          </div>
          <button type="button" className="ghost modal-close" aria-label="Close" onClick={onClose}>
            <CrossIcon size={16} />
          </button>
        </header>
        <div className={set ? "modal-body question-body question-body-set" : "modal-body question-body"}>
          <div className="question-tools">
            <span className="faint">Frequency (Hz) along, phase velocity (m/s) up.</span>
            <Segmented
              size="sm"
              label="Image size"
              value={size}
              onChange={setSize}
              options={[
                { value: "S", label: "S" },
                { value: "M", label: "M" },
                { value: "L", label: "L" },
              ]}
            />
          </div>
          {hold !== null && <Callout tone={holdTone(hold)}>{holdSaid(hold)}</Callout>}
          {set ? (
            <SetTable
              question={question}
              widthPx={PICTURE_WIDTHS_PX[size]}
              selected={readOnly ? kept : selected}
              onSelect={readOnly ? undefined : setSelected}
              kept={readOnly ? kept : null}
            />
          ) : (
            <Picks
              question={question}
              widthPx={PICTURE_WIDTHS_PX[size]}
              pickable={pickable}
              leftOut={leftOut}
              pickedHere={new Set(pickedHere)}
              curves={curves}
              curveless={curveless}
              onLeaveOut={leaveOut}
              onLeaveAllOut={leaveAllOut}
              onPickByHand={setPickingAt}
              version={pickCount}
            />
          )}
        </div>
        {!readOnly && (
          <form
            className="modal-foot question-foot"
            onSubmit={(event) => {
              event.preventDefault();
              if (answer !== null && !held) onAnswer?.(answer);
            }}
          >
            {/* The kit's field, its text taken as typed (TextField's waits for a blur and drops its
                draft on Escape): the text stays when the page closes. */}
            <label className="field question-other">
              <span
                className="field-label"
                data-tip="Sent alone, in place of your choice"
                data-tip-place="above"
              >
                Remark
              </span>
              <span className="field-control">
                <input
                  value={typed}
                  onChange={(event) => setTyped(event.target.value)}
                  placeholder={set ? "Go back a step, other values, more places…" : "Pick again below a frequency, go back a step…"}
                  spellCheck={false}
                />
              </span>
            </label>
            <button
              type="submit"
              disabled={answer === null || held || (answer.kind === "invert" && nothingToInvert)}
              data-tip={answer?.kind === "invert" && nothingToInvert ? "Every window left out" : undefined}
            >
              {sending}
            </button>
          </form>
        )}
      </dialog>
      {question.run !== null && (
        <PickingPopup
          run={question.run}
          xmidM={pickingAt}
          xmidsM={pickable}
          onWindow={setPickingAt}
          onPicked={pickedByHand}
          onClose={() => setPickingAt(null)}
        />
      )}
    </>
  );
}
