import type { ReactNode } from "react";
import { BoxTools, Callout, Segmented } from "../kit";
import {
  capitalized,
  measured,
  metricLabel,
  metricLimit,
  metricTip,
  metricValue,
  objectTitle,
  ORIGIN_LABELS,
  STATUS_LABELS,
} from "./format";
import type { Mark, Measure, PartState, SetBy, Sentence, Setting, StageKey, Status } from "./types";
import type { SavedFigure } from "./runFigures";
import "./viz.css";

// The pieces every panel of Visualization says things with: a state's badge, a card's
// sentences, the settings a stage ran with, and folded under a card, its measures against their
// limits.

const MARK_ICONS: Record<Mark, string> = { pass: "✓", warn: "!", fail: "✕", info: "i" };
// A setting's parameters apart, as the run card's tiles say them: a line each.
export const SEP = " · ";

export function StatusBadge({ status }: { status: Status }) {
  return <span className={`viz-badge ${status}`}>{STATUS_LABELS[status]}</span>;
}

// A part's state in words.
const PART_WORDS: Record<PartState, string> = {
  pass: "within limits",
  note: "beyond limits",
  fail: "failed",
  hand: "picked by hand",
  none: "not made",
};
const NONE_WORDS: Record<string, string> = { image: "not made", curve: "not picked" };

/** One of a unit's parts said apart (a window's image, its curve): its state, in its colour
 * (indigo by hand). */
export function PartBadge({ part }: { part: { label: string; state: PartState } }) {
  const word = part.state === "none" ? (NONE_WORDS[part.label] ?? PART_WORDS.none) : PART_WORDS[part.state];
  return <span className={`viz-badge ${part.state}`}>{`${part.label} ${word}`}</span>;
}

export function Sentences({ sentences }: { sentences: Sentence[] }) {
  return (
    <ul className="viz-sentences">
      {sentences.map((sentence, i) => (
        <li key={i} data-tip={sentence.detail || undefined}>
          <span className={`viz-mark ${sentence.mark}`}>{MARK_ICONS[sentence.mark]}</span>
          <span>{sentence.text}</span>
        </li>
      ))}
    </ul>
  );
}

/** Who set a setting, a tag. */
export function OriginTag({ origin }: { origin: SetBy }) {
  return <span className={`viz-origin ${origin}`}>{ORIGIN_LABELS[origin]}</span>;
}

/** Settings as a definition list: each its value and who set it, its other parameters a line
 * each, then why. */
export function SettingsList({ settings }: { settings: Setting[] }) {
  return (
    <dl className="viz-settings">
      {settings.map((setting) => (
        <div key={setting.key} style={{ display: "contents" }}>
          <dt>{setting.label}</dt>
          <dd>
            <b>{setting.value}</b>
            {setting.origin && <OriginTag origin={setting.origin} />}
            {setting.detail
              .split(SEP)
              .filter(Boolean)
              .map((line) => (
                <span key={line} className="viz-why">
                  {line}
                </span>
              ))}
            {setting.why && <span className="viz-why">{capitalized(setting.why)}.</span>}
          </dd>
        </div>
      ))}
    </dl>
  );
}

/** The figures a run or a window saved, each linking to itself, in a fold; nothing without
 * any. */
export function SavedFigures({ figures }: { figures: SavedFigure[] }) {
  if (figures.length === 0) return null;
  return (
    <Fold title="Saved figures">
      <div className="viz-figures">
        {figures.map(({ name, url }) => (
          <a key={name} href={url} target="_blank" rel="noreferrer" title={name}>
            <img src={url} alt={name} loading="lazy" />
          </a>
        ))}
      </div>
    </Fold>
  );
}

export function Fold({
  title,
  children,
  open,
  onToggle,
}: {
  title: ReactNode;
  children: ReactNode;
  open?: boolean;
  onToggle?: (open: boolean) => void;
}) {
  return (
    <details
      className="viz-fold"
      open={open}
      onToggle={onToggle ? (e) => onToggle((e.currentTarget as HTMLDetailsElement).open) : undefined}
    >
      <summary>{title}</summary>
      {children}
    </details>
  );
}

interface MetricRow {
  label: string;
  tip: string;
  value: string;
  limit: string;
  /** Against its limit: within it, or beyond it; null when reported only, or not measured. */
  state: "pass" | "beyond" | null;
}

/** Measures as rows, a measure held between a floor and a ceiling (the acceptance between 20
 * and 30 %) in one row, its band as its limit. */
function metricRows(metrics: Measure[]): MetricRow[] {
  const state = (judged: boolean, passed: boolean): MetricRow["state"] =>
    !judged ? null : passed ? "pass" : "beyond";
  const rows: MetricRow[] = [];
  const merged = new Set<number>();
  metrics.forEach((metric, i) => {
    if (merged.has(i)) return;
    const j = metrics.findIndex(
      (other, k) =>
        k > i &&
        other.name === metric.name &&
        other.value === metric.value &&
        other.threshold != null &&
        metric.threshold != null &&
        other.bound != null &&
        metric.bound != null &&
        other.bound !== metric.bound,
    );
    const label = metricLabel(metric.name);
    const tip = metricTip(metric.name);
    if (j >= 0) {
      merged.add(j);
      const [low, high] = metric.bound === "min" ? [metric, metrics[j]] : [metrics[j], metric];
      rows.push({
        label,
        tip,
        value: metricValue(metric),
        limit: band(low, high),
        state: state(measured(metric), low.passed && high.passed),
      });
      return;
    }
    rows.push({
      label,
      tip,
      value: metricValue(metric),
      limit: metricLimit(metric),
      state: state(metric.threshold != null && metric.bound != null && measured(metric), metric.passed),
    });
  });
  return rows;
}

/** A floor and a ceiling as one band: "20 to 30 %". */
function band(low: Measure, high: Measure): string {
  const from = metricValue(low, low.threshold);
  const to = metricValue(high, high.threshold);
  const unit = / (\S+)$/.exec(to)?.[1];
  return `${unit && from.endsWith(` ${unit}`) ? from.slice(0, -unit.length - 1) : from} to ${to}`;
}

/** Measures by the thing they describe (a record's signal, its spectrum), in the order
 * measured. */
function byObject(metrics: Measure[]): [string, Measure[]][] {
  const objects = new Map<string, Measure[]>();
  for (const metric of metrics) objects.set(metric.of, [...(objects.get(metric.of) ?? []), metric]);
  return [...objects];
}

/** Measures against their limits: each its name, what it is on the name's hover, its value
 * and its limit; one beyond its limit in the colour of a unit beyond its limits. */
function MetricTable({ metrics, title }: { metrics: Measure[]; title?: string }) {
  // The same columns in every table, their values aligned from one to the next.
  return (
    <div className="viz-table-wrap">
      <table className="viz-table viz-measures">
        <colgroup>
          <col />
          <col className="viz-col-num" />
          <col className="viz-col-limit" />
        </colgroup>
        <thead>
          <tr>
            <th>{title ?? "Measure"}</th>
            <th className="num">Value</th>
            <th className="num">Limit</th>
          </tr>
        </thead>
        <tbody>
          {metricRows(metrics).map((row, i) => (
            <tr key={i} className={row.state ?? undefined}>
              <td>
                <span className={row.tip ? "viz-term" : undefined} data-tip={row.tip || undefined}>
                  {row.label}
                </span>
              </td>
              <td className="num">
                {row.value} {row.state === "pass" ? "✓" : ""}
              </td>
              <td className="num">{row.limit}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** A card's measures against their limits, folded: a table for each thing they describe (a
 * record's signal, its spectrum), titled when there are several; nothing without any. */
export function MeasureTables({ measures, stage }: { measures: Measure[]; stage?: StageKey }) {
  if (measures.length === 0) return null;
  const objects = byObject(measures);
  return (
    <Fold title="Measures and limits">
      <div className="viz-measure-tables">
        {objects.map(([of, metrics]) => (
          <MetricTable key={of} metrics={metrics} title={objects.length > 1 ? objectTitle(of, stage) : undefined} />
        ))}
      </div>
    </Fold>
  );
}

/** A section's lateral smoothing, off or on, named above it as a card's other switches. */
export function SmoothingSwitch({ on, onChange }: { on: boolean; onChange: (on: boolean) => void }) {
  return (
    <div className="viz-field">
      Lateral smoothing
      <Segmented
        size="sm"
        label="Lateral smoothing"
        value={on ? "on" : "off"}
        onChange={(one) => onChange(one === "on")}
        options={[
          { value: "off", label: "Off" },
          { value: "on", label: "On" },
        ]}
      />
    </div>
  );
}

/** A plot's head, in its PlotBox: its title, and on the right its switches (`children`) then
 * the box's tools. */
export function PlotHead({ title, children }: { title?: ReactNode; children?: ReactNode }) {
  return (
    <div className="viz-row viz-plot-head boxed">
      {title !== undefined && <p className="viz-plot-title">{title}</p>}
      <span className="viz-plot-tools">
        {children}
        <BoxTools />
      </span>
    </div>
  );
}

export function Skeleton({ height, style }: { height: number; style?: React.CSSProperties }) {
  return <div className="viz-skeleton" style={{ height, ...style }} />;
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="viz-empty">{children}</div>;
}

export function ErrorBox({ message }: { message: string }) {
  return <Callout tone="error">{message}</Callout>;
}
