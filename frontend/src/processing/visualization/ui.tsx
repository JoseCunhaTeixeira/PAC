import type { ReactNode } from "react";
import { Badge, Toggle, type BadgeTone } from "../../kit/kit";
import { capitalized } from "../../kit/tips";
import {
  measured,
  metricLabel,
  metricLimit,
  metricTip,
  metricValue,
  objectTitle,
  ORIGIN_LABELS,
  runDate,
  stackTitle,
  STATUS_LABELS,
} from "./format";
import type { SavedFigure } from "./runFigures";
import "./viz.css";
import type {
  SchemaEvent as Event,
  SchemaMark as Mark,
  SchemaMeasure as Measure,
  SchemaPartState as PartState,
  SchemaSentence as Sentence,
  SchemaSetBy as SetBy,
  SchemaSetting as Setting,
  SchemaStackMeasures as StackMeasures,
  SchemaStageKey as StageKey,
  SchemaStatus as Status,
} from "../../schema";

// The pieces every panel of Visualization says things with: a state's badge, a card's
// sentences, the settings a stage ran with, and folded under a card, its measures against their
// limits.

const MARK_ICONS: Record<Mark, string> = { pass: "✓", warn: "!", fail: "✕", info: "i" };

// A unit's state, and each of its parts', in the kit's badges' tones: within limits, beyond them,
// failed, by hand (the app's indigo), none.
const STATE_TONES: Record<PartState, BadgeTone> = { pass: "ok", note: "note", fail: "bad", hand: "accent", none: "neutral" };

export function StatusBadge({ status }: { status: Status }) {
  return <Badge tone={STATE_TONES[status]}>{STATUS_LABELS[status]}</Badge>;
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
  return <Badge tone={STATE_TONES[part.state]}>{`${part.label} ${word}`}</Badge>;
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
            {setting.details.map((line) => (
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

/** A window's history, oldest first, in a fold: when (a date not known said so), what was done
 * and who did it; nothing without any. */
export function History({ events }: { events: Event[] }) {
  if (events.length === 0) return null;
  return (
    <Fold title="History">
      <dl className="viz-settings">
        {events.map((event, index) => (
          <div key={index} style={{ display: "contents" }}>
            <dt>{event.at ? runDate(event.at) : "Date not known"}</dt>
            <dd>
              {event.text} <OriginTag origin={event.who} />
            </dd>
          </div>
        ))}
      </dl>
    </Fold>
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
          <a key={name} href={url} target="_blank" rel="noreferrer" data-tip={name}>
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

/** Measures by the thing they describe (a record's signal, its spectrum; "" where not said), in
 * the order measured. */
function byObject(metrics: Measure[]): [string, Measure[]][] {
  const objects = new Map<string, Measure[]>();
  for (const metric of metrics) {
    const of = metric.of ?? "";
    objects.set(of, [...(objects.get(of) ?? []), metric]);
  }
  return [...objects];
}

/** Measures against their limits: each its name, what it is on the name's hover, its value
 * and its limit; one beyond its limit in the colour of a unit beyond its limits. */
function MetricTable({ metrics, title }: { metrics: Measure[]; title?: string }) {
  // The same columns in every table, their values aligned from one to the next.
  return (
    <div className="table-wrap">
      <table className="viz-measures">
        <colgroup>
          <col />
          <col className="viz-col-num" />
          <col className="viz-col-limit" />
        </colgroup>
        <thead>
          <tr>
            <th>{title ?? "Check"}</th>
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
 * record's signal, its spectrum), titled when there are several, a window's stacks of
 * correlations' each apart, by its virtual shot; nothing without any. */
export function MeasureTables({
  measures,
  stacks = [],
  stage,
}: {
  measures: Measure[];
  stacks?: StackMeasures[];
  stage?: StageKey;
}) {
  const title = (of: string) => (of ? objectTitle(of, stage) : "Check");
  const tables = [
    ...byObject(measures).map(([of, metrics]): [string, Measure[]] => [title(of), metrics]),
    ...stacks.flatMap((stack) =>
      byObject(stack.measures).map(([of, metrics]): [string, Measure[]] => [
        stackTitle(stack.virtual_source?.x_m, title(of)),
        metrics,
      ]),
    ),
  ];
  if (tables.length === 0) return null;
  return (
    <Fold title="Checks">
      <div className="viz-measure-tables">
        {tables.map(([name, metrics], i) => (
          <MetricTable key={`${i} ${name}`} metrics={metrics} title={tables.length > 1 ? name : undefined} />
        ))}
      </div>
    </Fold>
  );
}

/** A section's lateral smoothing, on or off, as a card's other switches. */
export function SmoothingSwitch({ on, onChange }: { on: boolean; onChange: (on: boolean) => void }) {
  return (
    <Toggle
      label="Lateral smoothing"
      checked={on}
      onChange={onChange}
      title={"Lateral smoothing\nEach window takes the median with its neighbors, then a blur"}
    />
  );
}
