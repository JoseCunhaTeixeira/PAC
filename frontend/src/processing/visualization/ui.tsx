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
  STATUS_LABELS,
} from "./format";
import type { SavedFigure } from "./runFigures";
import "./viz.css";
import type {
  SchemaFact as Fact,
  SchemaMeasure as Measure,
  SchemaSetting as Setting,
  SchemaStageKey as StageKey,
  SchemaStatus as Status,
} from "../../schema";

// The pieces every panel of Visualization says things with: a state's badge, the settings a
// stage ran with, and folded under a card, its Checks: its measures against their limits, and its
// facts beside them.

// A unit's state, and each of its parts', in the kit's badges' tones: within limits, beyond them,
// refused (red), failed (orange: an error, not a judgment), none.
const STATE_TONES: Record<Status, BadgeTone> = { pass: "ok", note: "note", refused: "bad", failed: "warn", hand: "accent", none: "neutral" };

/** A state's badge, `why` its hover: why a check refused it or it failed, or whose it is. */
export function StatusBadge({ status, why = "" }: { status: Status; why?: string }) {
  return (
    <Badge tone={STATE_TONES[status]} title={why || undefined}>
      {STATUS_LABELS[status]}
    </Badge>
  );
}

/** Settings as a definition list: each its value, its other parameters a line each, then why
 * where something says it. */
export function SettingsList({ settings }: { settings: Setting[] }) {
  return (
    <dl className="viz-settings">
      {settings.map((setting) => (
        <div key={setting.key} style={{ display: "contents" }}>
          <dt>{setting.label}</dt>
          <dd>
            <b>{setting.value}</b>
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

/** Facts as rows: each its label, a few words on its hover where it has them, its value, and no
 * limit. */
function factRows(facts: Fact[]): MetricRow[] {
  return facts.map((fact) => ({ label: fact.label, tip: fact.tip, value: fact.value, limit: "", state: null }));
}

/** A card's rows by the thing they describe (a record's signal, its spectrum; "" where not
 * said), in the order measured, the things only facts describe after: each thing's facts, then
 * its measures. */
function byObject(metrics: Measure[], facts: Fact[]): [string, MetricRow[]][] {
  const objects = new Map<string, { facts: Fact[]; metrics: Measure[] }>();
  const rowsOf = (of: string) => {
    const found = objects.get(of) ?? { facts: [], metrics: [] };
    objects.set(of, found);
    return found;
  };
  for (const metric of metrics) rowsOf(metric.of ?? "").metrics.push(metric);
  for (const fact of facts) rowsOf(fact.of).facts.push(fact);
  return [...objects].map(([of, rows]) => [of, [...factRows(rows.facts), ...metricRows(rows.metrics)]]);
}

/** A table of rows: each its name, what it is on the name's hover, its value and its limit; a
 * measure beyond its limit in the colour of a unit beyond its limits. */
function MetricTable({ rows, title }: { rows: MetricRow[]; title?: string }) {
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
          {rows.map((row, i) => (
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

/** A card's Checks, folded: its measures against their limits and its facts, a table for each
 * thing they describe, titled when there are several; nothing without any. */
export function MeasureTables({ measures, facts = [], stage }: { measures: Measure[]; facts?: Fact[]; stage?: StageKey }) {
  const title = (of: string) => (of ? objectTitle(of, stage) : "Check");
  const tables = byObject(measures, facts).map(([of, rows]): [string, MetricRow[]] => [title(of), rows]);
  if (tables.length === 0) return null;
  return (
    <Fold title="Checks">
      <div className="viz-measure-tables">
        {tables.map(([name, rows], i) => (
          <MetricTable key={`${i} ${name}`} rows={rows} title={tables.length > 1 ? name : undefined} />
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
