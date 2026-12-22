import { createContext, useCallback, useContext, useEffect, useId, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type InputHTMLAttributes, type ReactNode } from "react";
import { DRAG_TOOLS } from "./dragTools";
import { AlertCircleIcon, AlertIcon, ArrowLeftIcon, ArrowRightIcon, CheckIcon, InfoIcon, MinusIcon, PlusIcon } from "./icons";
import { useTouchScreen } from "./media";
import { boundsOf, num, tipOf, useNumberDraft, WrongNumbers } from "./numbers";
import { PageArt, type ArtKind } from "./PageArt";
import { topModal } from "./modal";
import { usePageTitle } from "./pageTitle";
import { PlotBoxContext, type SectionScale, usePlotBox, usePlotBoxState, type DragTool } from "./plotBox";
import type { Readout } from "./tips";
import { useArrowKeys } from "./useArrowKeys";
import "./kit.css";

// PAC's page kit: a page and its header, cards, fields, a segmented control, callouts, stat tiles,
// and what a page shows while a load is not in: nothing there (Empty), loading (Loading), failed
// (Failed). Every page is built from them, so that they look and read alike.

export function Page({
  icon,
  title,
  subtitle,
  actions,
  art,
  children,
}: {
  icon?: ReactNode;
  title: string;
  subtitle?: ReactNode;
  /** Under the header: what the page shows (a profile, a run). */
  actions?: ReactNode;
  /** The header's small artwork. */
  art?: ArtKind;
  children?: ReactNode;
}) {
  usePageTitle(title);
  // The page's wrong number fields: its run bar waits until none is left.
  return (
    <NumberChecks>
      <div className="page">
        <PageHero icon={icon} title={title} subtitle={subtitle} art={art} />
        {actions && <div className="page-toolbar">{actions}</div>}
        {children}
      </div>
    </NumberChecks>
  );
}

/** The number fields in `children` checked together: what waits on them (a run bar, Auto-pick)
 * waits until none is wrong. A page holds them (Page); a popup over a page of another kind, its
 * own. */
export function NumberChecks({ children }: { children: ReactNode }) {
  const [wrong, setWrong] = useState<ReadonlySet<string>>(new Set());
  const mark = useCallback(
    (id: string, is: boolean) =>
      setWrong((ids) => {
        if (ids.has(id) === is) return ids;
        const next = new Set(ids);
        if (is) next.add(id);
        else next.delete(id);
        return next;
      }),
    [],
  );
  const numbers = useMemo(() => ({ count: wrong.size, mark }), [wrong, mark]);
  return <WrongNumbers.Provider value={numbers}>{children}</WrongNumbers.Provider>;
}

/** A page's header: its icon, title and subtitle, its small artwork, and in it what a page of its
 * own layout keeps there (`children`: the AI agent's status and conversations). */
export function PageHero({
  icon,
  title,
  subtitle,
  art,
  className = "",
  children,
}: {
  icon?: ReactNode;
  title: string;
  subtitle?: ReactNode;
  art?: ArtKind;
  className?: string;
  children?: ReactNode;
}) {
  return (
    <header className={`page-hero ${className}`.trim()}>
      <div className="page-hero-text">
        {icon && <div className="page-icon">{icon}</div>}
        <div>
          <h1>{title}</h1>
          {subtitle && <p className="page-sub">{subtitle}</p>}
        </div>
      </div>
      {art && (
        <div className="page-hero-art">
          <PageArt kind={art} />
        </div>
      )}
      {children}
    </header>
  );
}

export function Card({
  title,
  icon,
  hint,
  aside,
  arrows,
  plots = false,
  tools = DRAG_TOOLS,
  step,
  className = "",
  children,
}: {
  title?: ReactNode;
  icon?: ReactNode;
  /** A line under the title: what the card sets or shows. */
  hint?: ReactNode;
  /** On its head: a control, a count; at the title's right, or, in a card of plots, on the next
   * line, at the right. */
  aside?: ReactNode;
  /** The arrows to the units before and after (StepArrows): on the title's line, at its right, in
   * a card of plots too (the user's). */
  arrows?: ReactNode;
  /** It holds plots: its head a plot's: its title alone on its line, but for `arrows`; on the
   * next, at the right, `aside`, then the tools of its plots, in a box of their own, or in the one
   * it stands in (a page's, which sets what a drag does). Untitled, its head is that line alone. */
  plots?: boolean;
  /** What a drag does in its plots: null where a rail holds it; false: no tools in its head, each
   * of its plots with its own. */
  tools?: SegmentOption<DragTool>[] | null | false;
  /** The card's number in a workflow. */
  step?: number;
  className?: string;
  children?: ReactNode;
}) {
  const box = usePlotBox();
  const titled = (
    <div className="card-title" data-tip={typeof hint === "string" ? hint : undefined}>
      {step !== undefined ? <span className="card-step">{step}</span> : icon && <span className="card-icon">{icon}</span>}
      <div>
        {title && <h2>{title}</h2>}
        {hint && typeof hint !== "string" && <p className="card-hint">{hint}</p>}
      </div>
    </div>
  );
  const card = (
    <section className={`card ${className}`.trim()}>
      {plots ? (
        <div className="card-head plot-head">
          {(title || icon || arrows || step !== undefined) && (
            <div className="title-line">
              {titled}
              {arrows}
            </div>
          )}
          <div className="plot-tools">
            {aside}
            {tools !== false && <BoxTools options={tools} />}
          </div>
        </div>
      ) : (
        (title || aside || arrows) && (
          <div className="card-head">
            {titled}
            {(aside || arrows) && (
              <div className="card-aside">
                {aside}
                {arrows}
              </div>
            )}
          </div>
        )
      )}
      {children}
    </section>
  );
  return plots && tools !== false && !box ? <PlotBox>{card}</PlotBox> : card;
}

/** Plots sharing their tools (BoxTools, in the box): what a left drag does, the pointer at
 * first, or the page's (`tool`, changed by `onTool`). */
export function PlotBox({
  tool,
  onTool,
  children,
}: {
  tool?: DragTool;
  onTool?: (tool: DragTool) => void;
  children?: ReactNode;
}) {
  const box = usePlotBoxState(tool, onTool);
  return <PlotBoxContext.Provider value={box}>{children}</PlotBoxContext.Provider>;
}

/** The tools of the box it is in: the true scale's switch of its x–z sections, what a drag does
 * in all its plots (`options`; null where a page's rail holds them) and, under them while one is
 * zoomed, the way back to their full views. */
export function BoxTools({ options = DRAG_TOOLS }: { options?: SegmentOption<DragTool>[] | null }) {
  const box = usePlotBox();
  if (!box) return null;
  return (
    <div className="box-tools">
      {box.scales.length > 0 && <ScaleSwitch scales={box.scales} />}
      {options && <Segmented size="sm" label="What a drag does" value={box.tool} onChange={box.setTool} options={options} />}
      {box.zoomed && (
        <button type="button" className="box-reset" onClick={box.reset}>
          Reset zoom
        </button>
      )}
    </div>
  );
}

/** The true scale's switch of a box's x–z sections, one for all: pressed, a metre down is drawn
 * as long as a metre across; beside its name, the vertical exaggeration as shown (the first
 * section's). */
function ScaleSwitch({ scales }: { scales: readonly SectionScale[] }) {
  const trueScale = scales.every((scale) => scale.trueScale);
  return (
    <div className="segmented sm scale-switch">
      <button
        type="button"
        aria-pressed={trueScale}
        className={trueScale ? "active" : ""}
        data-tip="Vertical exaggeration"
        onClick={() => scales.forEach((scale) => scale.setTrueScale(!trueScale))}
      >
        True scale{" "}
        <span className="scale-exaggeration">{`${num(scales[0].exaggeration, 2)}×`}</span>
      </button>
    </div>
  );
}

/** Fields in columns at least `min` wide; `fit`: the columns stretched over the line (no empty
 * one after the last field), for a line of fields to read as one. */
export function Fields({ children, min = 170, fit = false }: { children: ReactNode; min?: number; fit?: boolean }) {
  return (
    <div className="fields" style={{ gridTemplateColumns: `repeat(${fit ? "auto-fit" : "auto-fill"}, minmax(${min}px, 1fr))` }}>
      {children}
    </div>
  );
}

/** A number typed freely, in a table or a line (NumberField in a card): a field wrong (left
 * empty, beyond its bounds) turns red and says why on hover; the run bar waits for it (see
 * numbers.ts). */
export function NumberInput({
  value,
  onChange,
  min,
  max,
  gt,
  lt,
  optional,
  unit,
  whole,
  takenOnLeave,
  title,
  onFocus,
  onBlur,
  onKeyDown,
  ...rest
}: {
  value: number;
  onChange: (value: number) => void;
  /** What the number means, on hover and focus (its bounds follow it). */
  title: string;
  /** Its bounds: inclusive, or strict (most often a pair's other value, which moves). */
  min?: number;
  max?: number;
  gt?: number;
  lt?: number;
  /** May be left empty (NaN): the word shown then, such as "auto". */
  optional?: string;
  /** The value's unit, for its hover's bounds and its issues. */
  unit?: string;
  /** A count: a fraction is wrong. */
  whole?: boolean;
  /** Taken once the field is left or Enter pressed, not as it is typed (see useNumberDraft). */
  takenOnLeave?: boolean;
} & Omit<InputHTMLAttributes<HTMLInputElement>, "value" | "onChange" | "min" | "max" | "type" | "title">) {
  const { input, issue } = useNumberDraft({ value, onChange, min, max, gt, lt, optional, unit, whole, takenOnLeave });
  // What it means, then its bounds.
  const tip = tipOf(title, boundsOf({ min, max, gt, lt }, unit));
  return (
    <input
      {...rest}
      {...input}
      className={[rest.className, input.className].filter(Boolean).join(" ") || undefined}
      placeholder={optional ?? rest.placeholder}
      data-tip={issue ?? tip}
      data-tip-tone={issue ? "danger" : undefined}
      onFocus={(e) => {
        input.onFocus();
        onFocus?.(e);
      }}
      onBlur={(e) => {
        input.onBlur();
        onBlur?.(e);
      }}
      onKeyDown={(e) => {
        input.onKeyDown(e);
        onKeyDown?.(e);
      }}
    />
  );
}

export function NumberField({
  label,
  unit,
  value,
  onChange,
  min,
  max,
  gt,
  lt,
  step = 1,
  hint,
  title,
  disabled = false,
  optional,
  whole,
  warning,
  takenOnLeave,
  error,
}: {
  label: ReactNode;
  unit?: string;
  value: number;
  onChange: (value: number) => void;
  /** Its bounds: inclusive, or strict (most often a pair's other value, which moves). */
  min?: number;
  max?: number;
  gt?: number;
  lt?: number;
  step?: number;
  /** A short read-out under the field (the length in metres). */
  hint?: ReactNode;
  /** What the field means, on hover and focus (its bounds follow it). */
  title: string;
  disabled?: boolean;
  /** May be left empty (NaN): the word shown then, such as "auto". */
  optional?: string;
  /** A count (samples, steps, an order): a fraction is wrong. */
  whole?: boolean;
  /** A caution the value calls for (a high Vp/Vs), written as a hover's tip (its first line the
   * title): a sign by the field's name, its text on hover (WarningSign). */
  warning?: string;
  /** Taken once the field is left or Enter pressed, not as it is typed (see useNumberDraft). */
  takenOnLeave?: boolean;
  /** Why the server refused the value, under the field while it has no issue of its own. */
  error?: string | null;
}) {
  // Wrong (left empty, beyond its bounds): red, and why under it, in place of its hint.
  const { input, issue } = useNumberDraft({ value, onChange, min, max, gt, lt, optional, unit, whole, takenOnLeave });
  // What the field means, then its bounds, a side a line ("≥ 0 s", "≤ 2.999 s"); right by what
  // is hovered: over its name, under its box.
  const tip = tipOf(title, boundsOf({ min, max, gt, lt }, unit));
  // The input named by its label alone, not by the sign or the texts the label also holds.
  const named = useId();
  const refused = issue ?? error ?? null;
  return (
    <label className="field">
      <span className="field-label" id={named} data-tip={tip} data-tip-place="above">
        {label}
      </span>
      <WarningSign warning={warning} />
      <span className="field-control" data-tip={tip}>
        <input
          {...input}
          step={step}
          disabled={disabled}
          aria-labelledby={named}
          className={refused ? "invalid" : undefined}
          aria-invalid={refused ? true : undefined}
        />
        {unit && <span className="field-unit">{unit}</span>}
      </span>
      {refused && <FieldError>{refused}</FieldError>}
      {hint && !refused && <span className="field-hint">{hint}</span>}
    </label>
  );
}

/** A caution a field's value calls for (`warning`, written as a hover's tip: its first line the
 * title), one way for every field: a sign at the right end of the field's name, its text on hover
 * and on a keyboard's focus (TipLayer). It stands over the name's row: nothing in the field's box
 * moves when it comes or goes. */
export function WarningSign({ warning }: { warning: string | undefined }) {
  return warning ? (
    <span className="field-sign field-warning" role="img" aria-label="Warning" tabIndex={0} data-tip={warning}>
      <AlertIcon size={15} />
    </span>
  ) : null;
}

/** Why a field's value is wrong, or was refused, under it. */
export function FieldError({ children }: { children: ReactNode }) {
  return (
    <span className="field-error" role="alert">
      <AlertCircleIcon size={13} />
      {children}
    </span>
  );
}

/** The server's reasons for refusing what has no field of its own (a part, a whole), each shown
 * as a field's issue, one under the other; nothing where there are none. */
export function Refusals({ reasons }: { reasons: readonly string[] }) {
  if (reasons.length === 0) return null;
  return (
    <ul className="refusals" role="alert">
      {reasons.map((reason) => (
        <li key={reason} className="field-error">
          <AlertCircleIcon size={13} />
          {reason}
        </li>
      ))}
    </ul>
  );
}

/** A text typed freely, in a table or a line (TextField in a card): taken once the field is left
 * or Enter pressed, its spaces trimmed (left empty, or Escape pressed, the text put back). */
export function TextInput({
  value,
  onChange,
  title,
  ...rest
}: {
  value: string;
  onChange: (value: string) => void;
  /** What the text means, on hover and focus. */
  title: string;
} & Omit<InputHTMLAttributes<HTMLInputElement>, "value" | "onChange" | "title" | "onBlur" | "onKeyDown">) {
  // The text typed and the value it goes with: set aside once the value changes elsewhere.
  const [draft, setDraft] = useState<{ text: string; value: string } | null>(null);
  const text = draft !== null && draft.value === value ? draft.text : value;
  const take = () => {
    const taken = text.trim();
    if (taken && taken !== value) onChange(taken);
    setDraft(null);
  };
  return (
    <input
      {...rest}
      value={text}
      spellCheck={false}
      data-tip={title}
      onChange={(event) => setDraft({ text: event.target.value, value })}
      onBlur={take}
      onKeyDown={(event) => {
        if (event.key === "Enter") take();
        else if (event.key === "Escape") setDraft(null);
      }}
    />
  );
}

/** A text typed freely in a card (see TextInput); `error`: why the server refused it, under it. */
export function TextField({
  label,
  value,
  onChange,
  title,
  placeholder,
  error,
}: {
  label: ReactNode;
  value: string;
  onChange: (value: string) => void;
  /** What the field means, on hover and focus. */
  title: string;
  placeholder?: string;
  error?: string | null;
}) {
  const named = useId();
  return (
    <label className="field">
      <span className="field-label" id={named} data-tip={title} data-tip-place="above">
        {label}
      </span>
      <span className="field-control">
        <TextInput
          value={value}
          onChange={onChange}
          title={title}
          placeholder={placeholder}
          aria-labelledby={named}
          className={error ? "invalid" : undefined}
          aria-invalid={error ? true : undefined}
        />
      </span>
      {error && <FieldError>{error}</FieldError>}
    </label>
  );
}

/** A setting on or off, as a chip: on in the accent; `title` what it means, on hover. */
export function Toggle({
  label,
  checked,
  onChange,
  title,
  disabled = false,
}: {
  label: ReactNode;
  checked: boolean;
  onChange: (checked: boolean) => void;
  /** What the setting means, on hover and focus. */
  title: string;
  disabled?: boolean;
}) {
  return (
    <label className={`chip${checked ? " on" : ""}`} data-tip={title}>
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(event) => onChange(event.target.checked)} />
      {label}
    </label>
  );
}

export function SelectField({
  label,
  value,
  onChange,
  children,
  title,
  hint,
  icon,
  disabled = false,
}: {
  label?: ReactNode;
  value: string;
  onChange: (value: string) => void;
  children: ReactNode;
  /** What the choice means, on hover and focus; none for a selector of what the page shows or
   * edits (its profile, run, drawing). */
  title?: string;
  hint?: ReactNode;
  icon?: ReactNode;
  disabled?: boolean;
}) {
  return (
    <label className="field">
      {label && (
        <span className="field-label" data-tip={title} data-tip-place="above">
          {label}
        </span>
      )}
      <span className={"field-control select" + (icon ? " with-icon" : "")} data-tip={title}>
        {icon && <span className="field-icon">{icon}</span>}
        <select value={value} onChange={(e) => onChange(e.target.value)} disabled={disabled}>
          {children}
        </select>
      </span>
      {hint && <span className="field-hint">{hint}</span>}
    </label>
  );
}

export interface SegmentOption<T extends string> {
  value: T;
  label: ReactNode;
  /** Its name, where its label is an icon (for a screen reader; no hover). */
  name?: string;
  /** Its hover. */
  title?: string;
}

export function Segmented<T extends string>({
  value,
  options,
  onChange,
  label,
  size = "md",
  after,
}: {
  value: T;
  options: SegmentOption<T>[];
  onChange: (value: T) => void;
  label?: string;
  size?: "sm" | "md";
  /** Inside the box, after the options: what explains them (an info). */
  after?: ReactNode;
}) {
  return (
    <div className={`segmented ${size}${after ? " with-after" : ""}`} role="group" aria-label={label}>
      {options.map((option) => (
        <button
          key={option.value}
          type="button"
          data-tip={option.title}
          aria-label={option.name}
          aria-pressed={value === option.value}
          className={value === option.value ? "active" : ""}
          onClick={() => onChange(option.value)}
        >
          {option.label}
        </button>
      ))}
      {after && <span className="segmented-after">{after}</span>}
    </div>
  );
}

/** A tab of `Tabs`: its value, what it shows (`label`: words, an icon, a count) and its hover. */
export interface Tab<T extends string> {
  value: T;
  label: ReactNode;
  title?: string;
}

/** Views to choose one of, as tabs: one markup and one meaning for a screen reader (a tablist
 * named `label`, each a tab, the chosen one selected), the bar's look its `className` and each
 * tab's `tabClassName` (the chosen one "active" too). */
export function Tabs<T extends string>({
  label,
  value,
  tabs,
  onChange,
  className,
  tabClassName = "",
}: {
  label: string;
  value: T;
  tabs: Tab<T>[];
  onChange: (value: T) => void;
  className: string;
  tabClassName?: string;
}) {
  return (
    <div className={className} role="tablist" aria-label={label}>
      {tabs.map((tab) => (
        <button
          key={tab.value}
          type="button"
          role="tab"
          aria-selected={tab.value === value}
          className={[tabClassName, tab.value === value ? "active" : ""].filter(Boolean).join(" ") || undefined}
          data-tip={tab.title}
          onClick={() => onChange(tab.value)}
        >
          {tab.label}
        </button>
      ))}
    </div>
  );
}

/** A choice of a few under its name, as a field: `title` what it means, on hover; `warning` a
 * caution the value calls for, a sign by its name and its text on hover (as NumberField's). */
export function SegmentedField<T extends string>({
  label,
  value,
  options,
  onChange,
  title,
  warning,
}: {
  label: string;
  value: T;
  options: SegmentOption<T>[];
  onChange: (value: T) => void;
  /** What the choice means, on hover and focus. */
  title: string;
  warning?: string;
}) {
  return (
    <div className="field">
      <span className="field-label" data-tip={title} data-tip-place="above">
        {label}
      </span>
      <WarningSign warning={warning} />
      <Segmented label={label} value={value} options={options} onChange={onChange} />
    </div>
  );
}

export type Tone = "info" | "warn" | "error" | "success";

const TONE_ICONS: Record<Tone, ReactNode> = {
  info: <InfoIcon size={17} />,
  warn: <AlertIcon size={17} />,
  error: <AlertIcon size={17} />,
  success: <CheckIcon size={17} />,
};

/** A question on the page kept, as a popup is closed, by Escape (`onKeep`): not while a popup
 * is over the page, whose Escape is its own. */
function useKeptOnEscape(onKeep: () => void) {
  useEffect(() => {
    const keep = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.defaultPrevented && topModal() === null) onKeep();
    };
    window.addEventListener("keydown", keep);
    return () => window.removeEventListener("keydown", keep);
  }, [onKeep]);
}

/** A removal asked over what asked it (`children`: a bin, or a field chosen in): once `asked`, Keep it
 * (`keepLabel`, `onKeep`; Escape and a press elsewhere too) over it, so a second click there keeps,
 * and beside it the removing button (`removeLabel`, `onRemove`), `question` beyond them; what the
 * removal erases (`erases`), where it needs saying, under them. In a warning's colours, over what is
 * around, which stays in place. */
export function AskInPlace({
  asked,
  children,
  ...ask
}: {
  asked: boolean;
  question: string;
  keepLabel?: string;
  removeLabel: string;
  erases?: ReactNode;
  onKeep: () => void;
  onRemove: () => void;
  children: ReactNode;
}) {
  return (
    <div className="ask-in-place">
      {children}
      {asked && <AskInPlaceBox {...ask} />}
    </div>
  );
}

// The room an asked removal keeps from the edge of what would hide it.
const ASKED_MARGIN_PX = 8;
// The least width its question is given beside the buttons; with less room on the bin's left, the
// box reaches right.
const ASKED_QUESTION_PX = 100;

/** An AskInPlace's box, once asked: Keep it over the control that asked (`children`'s select, else its first
 * element: the bin), the box reaching left of it (Keep it the last button), or right where it has no
 * room on its left (Keep it the first, the question under the buttons); as wide as its words, within
 * the room on that side up to the edge of what would hide it (a list scrolled in its box) or of the
 * page. */
function AskInPlaceBox({
  question,
  keepLabel = "Keep it",
  removeLabel,
  erases,
  onKeep,
  onRemove,
}: {
  question: string;
  keepLabel?: string;
  removeLabel: string;
  erases?: ReactNode;
  onKeep: () => void;
  onRemove: () => void;
}) {
  useKeptOnEscape(onKeep);
  const box = useRef<HTMLDivElement>(null);
  const buttons = useRef<HTMLSpanElement>(null);
  const [reach, setReach] = useState<{ side: "left" | "right"; style: CSSProperties } | null>(null);
  useLayoutEffect(() => {
    const measure = () => {
      const place = box.current?.parentElement;
      const control = place?.querySelector("select") ?? place?.firstElementChild;
      if (!place || !control || !buttons.current) return;
      let edge = place.parentElement;
      while (edge && edge.tagName !== "MAIN" && getComputedStyle(edge).overflowX === "visible") edge = edge.parentElement;
      const edges = edge ? edge.getBoundingClientRect() : { left: 0, right: document.documentElement.clientWidth };
      const [at, asker] = [place.getBoundingClientRect(), control.getBoundingClientRect()];
      const leftPx = asker.right - edges.left - ASKED_MARGIN_PX;
      const rightPx = edges.right - asker.left - ASKED_MARGIN_PX;
      const left = leftPx >= buttons.current.getBoundingClientRect().width + ASKED_QUESTION_PX || leftPx >= rightPx;
      setReach({
        side: left ? "left" : "right",
        style: {
          "--ask-room": `${left ? leftPx : rightPx}px`,
          "--ask-centre": `${asker.top + asker.height / 2 - at.top}px`,
          "--ask-inset": `${left ? at.right - asker.right : asker.left - at.left}px`,
        } as CSSProperties,
      });
    };
    measure();
    window.addEventListener("resize", measure);
    return () => window.removeEventListener("resize", measure);
  }, []);
  // A press elsewhere keeps.
  useEffect(() => {
    const pressed = (event: PointerEvent) => {
      if (!box.current?.contains(event.target as Node)) onKeep();
    };
    document.addEventListener("pointerdown", pressed, true);
    return () => document.removeEventListener("pointerdown", pressed, true);
  }, [onKeep]);
  const side = reach?.side ?? "left";
  const keep = (
    <button
      key="keep"
      type="button"
      className="secondary"
      // A double click on the bin asks: its second click, landing here, leaves the question asked.
      onClick={(event) => {
        if (event.detail < 2) onKeep();
      }}
    >
      {keepLabel}
    </button>
  );
  const remove = (
    <button key="remove" type="button" className="danger" onClick={onRemove}>
      {removeLabel}
    </button>
  );
  return (
    <div
      ref={box}
      className="ask-in-place-box"
      data-reach={side}
      role="group"
      aria-label={question}
      style={reach?.style}
    >
      <strong>{question}</strong>
      <span ref={buttons} className="ask-in-place-buttons">
        {side === "left" ? [remove, keep] : [keep, remove]}
      </span>
      {erases && <p>{erases}</p>}
    </div>
  );
}

/** A message of `tone`: its `title` on a line of its own, its body (`children`) under it, and
 * an `action` (a button) on its right, the row centred on it. */
export function Callout({
  tone = "info",
  title,
  action,
  children,
}: {
  tone?: Tone;
  title?: ReactNode;
  action?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <div className={`callout ${tone}`} role={tone === "error" ? "alert" : undefined}>
      <span className="callout-icon">{TONE_ICONS[tone]}</span>
      <div className="callout-text">
        {title && <strong className="callout-title">{title}</strong>}
        {children && <div className="callout-body">{children}</div>}
      </div>
      {action && <div className="callout-action">{action}</div>}
    </div>
  );
}

export function Stats({ children }: { children: ReactNode }) {
  return <div className="stats">{children}</div>;
}

export function Stat({ label, value, sub, icon }: { label: ReactNode; value: ReactNode; sub?: ReactNode; icon?: ReactNode }) {
  return (
    <div className="stat">
      <div className="stat-label">
        {icon}
        {label}
      </div>
      <div className="stat-value">{value}</div>
      {sub && <div className="stat-sub">{sub}</div>}
    </div>
  );
}

/** Nothing there to show: what is missing or to do (`title`; a page's, with its `icon`, large; a
 * panel's, a sentence alone, quiet), and what to do about it (`children`). */
export function Empty({ icon, title, children }: { icon?: ReactNode; title: ReactNode; children?: ReactNode }) {
  return (
    <div className="empty">
      {icon && <div className="empty-icon">{icon}</div>}
      <strong>{title}</strong>
      {children && <div className="empty-body">{children}</div>}
    </div>
  );
}

/** What loads (`what`, as a screen reader says it: "Reading the profile…"), drawn as a skeleton of
 * the room it will take (`height`, px), so that nothing moves once it is in. */
export function Loading({ what, height, style }: { what: string; height: number; style?: CSSProperties }) {
  return <div className="skeleton" role="status" aria-label={what} style={{ height, ...style }} />;
}

/** What failed (`title`: what could not be read or done) and why (`children`: its reason, as the
 * server or the browser said it); on its right, what to do with it (`action`: dismiss it). */
export function Failed({ title, action, children }: { title: string; action?: ReactNode; children: ReactNode }) {
  return (
    <Callout tone="error" title={title} action={action}>
      {children}
    </Callout>
  );
}

/** A badge's tones: a state's (ok within limits, warn beyond them, bad refused or failed, accent a
 * pick by hand: theme.ts's STATE_TOKENS), the app's accent, a warning, an error, or none. */
export type BadgeTone = "neutral" | "accent" | "ok" | "warn" | "bad";

export function Badge({ tone = "neutral", children, title }: { tone?: BadgeTone; children: ReactNode; title?: string }) {
  return (
    <span className={`badge ${tone}`} data-tip={title}>
      {children}
    </span>
  );
}

/** A plot's head, as every plot's and every card of plots': its title alone on its line; on the
 * next, at the right, its switches (`children`), then its box's tools (none outside a box). */
export function PlotHead({ title, children }: { title?: ReactNode; children?: ReactNode }) {
  return (
    <div className="plot-head">
      <p className="plot-title">{title}</p>
      <div className="plot-tools">
        {children}
        <BoxTools />
      </div>
    </div>
  );
}

/** Where a plot drawn as one panel of a larger one (a profile beside its uncertainty, the chains'
 * small multiples) sends what the pointer reads: to the larger plot's foot. */
const PlotFootContext = createContext<((panel: string, readout: Readout | null) => void) | null>(null);

/** A plot as every plot of PAC stands, the same room above and below each: its drawing
 * (`children`), then its foot: its legend on the left, what the pointer reads on the right
 * (`readout`'s parts joined by "; "; empty off the plot, its line kept, so nothing moves). A plot
 * inside another is one of its panels: it has no foot of its own, what it reads shows in the
 * other's. The profile plots say what the pointer is on in a hover beside it (`reads` false):
 * their foot is their legend alone. Its figure takes `style` (the colours its drawing and its
 * legend share). */
export function Plot({
  legend,
  readout = null,
  reads = true,
  className = "",
  style,
  children,
}: {
  legend?: ReactNode;
  readout?: Readout | null;
  reads?: boolean;
  className?: string;
  style?: CSSProperties;
  children: ReactNode;
}) {
  const outer = useContext(PlotFootContext);
  const panel = useId();
  useEffect(() => {
    if (!outer) return;
    outer(panel, readout);
    return () => outer(panel, null);
  }, [outer, panel, readout]);
  // What the panel under the pointer reads; a panel the pointer leaves clears only its own.
  const [read, setRead] = useState<{ panel: string; readout: Readout } | null>(null);
  const report = useCallback(
    (from: string, next: Readout | null) =>
      setRead((current) => (next ? { panel: from, readout: next } : current?.panel === from ? null : current)),
    [],
  );
  if (outer) return <>{children}</>;
  const shown = readout ?? read?.readout ?? null;
  return (
    <figure className={`plot ${className}`.trim()} style={style}>
      <PlotFootContext.Provider value={report}>{children}</PlotFootContext.Provider>
      <figcaption className="plot-foot">
        <div className="plot-legend">{legend}</div>
        {reads && (
          <output className="plot-readout" aria-live="off">
            {shown?.join("; ")}
          </output>
        )}
      </figcaption>
    </figure>
  );
}

/** A unit before and after the one shown, a click away: its key, and its name on the arrow's
 * hover. */
export interface Step {
  key: string;
  name: string;
}

/** − and + change a plot's own scale (a record's traces, the waves' motion) by this factor. */
export const SCALE_STEP = 1.25;

/** A plot's own scale by − and + on a touch screen, as Ctrl and the wheel change it with a mouse
 * (`onScale` its factor: above 1 up); nothing elsewhere. A group as the tools' beside it: its buttons
 * theirs in size. */
export function ScaleSteps({ onScale }: { onScale: (factor: number) => void }) {
  if (!useTouchScreen()) return null;
  return (
    <div className="segmented sm scale-steps" role="group" aria-label="Scale">
      <button type="button" aria-label="Scale down" onClick={() => onScale(1 / SCALE_STEP)}>
        <MinusIcon size={14} />
      </button>
      <button type="button" aria-label="Scale up" onClick={() => onScale(SCALE_STEP)}>
        <PlusIcon size={14} />
      </button>
    </div>
  );
}

/** The arrows to the units before and after (← and → too, as the page steps them). */
export function StepArrows({
  before,
  after,
  onSelect,
}: {
  before: Step | null;
  after: Step | null;
  onSelect: (key: string) => void;
}) {
  return (
    <span className="step-arrows">
      <button
        type="button"
        className="secondary icon"
        aria-label="Previous"
        disabled={!before}
        data-tip={before ? `Previous (←)\n${before.name}` : undefined}
        onClick={() => before && onSelect(before.key)}
      >
        <ArrowLeftIcon size={16} />
      </button>
      <button
        type="button"
        className="secondary icon"
        aria-label="Next"
        disabled={!after}
        data-tip={after ? `Next (→)\n${after.name}` : undefined}
        onClick={() => after && onSelect(after.key)}
      >
        <ArrowRightIcon size={16} />
      </button>
    </span>
  );
}

/** The arrows from `shown` to the units before and after it among `keys` (each one's name
 * `named`, its key by default), ← and → stepping to them too: a unit's card's (UnitHead's). */
export function UnitSteps({
  keys,
  shown,
  onSelect,
  named = (key) => key,
}: {
  keys: readonly string[];
  shown: string;
  onSelect: (key: string) => void;
  named?: (key: string) => string;
}) {
  const index = keys.indexOf(shown);
  const step = (offset: -1 | 1): Step | null => {
    const next = index < 0 ? undefined : keys[index + offset];
    return next === undefined ? null : { key: next, name: named(next) };
  };
  useArrowKeys((direction) => {
    const next = step(direction);
    if (next) onSelect(next.key);
  });
  return <StepArrows before={step(-1)} after={step(1)} onSelect={onSelect} />;
}

/** A unit's card's head, as both apps' Visualization pages show it: its icon and its title at
 * the left (its badges, `children`, after them), its `arrows` (StepArrows, UnitSteps) at the
 * right, on one line. */
export function UnitHead({
  icon,
  title,
  arrows,
  children,
}: {
  icon?: ReactNode;
  title?: ReactNode;
  arrows: ReactNode;
  children?: ReactNode;
}) {
  return (
    <div className="viz-unit-head">
      <div className="viz-unit-title">
        {icon && <span className="card-icon">{icon}</span>}
        {title !== undefined && <strong>{title}</strong>}
        {children}
      </div>
      {arrows}
    </div>
  );
}
