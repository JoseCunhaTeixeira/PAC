import { measured, metricLabel, metricLimit, metricTip, metricValue, NO_LIMIT } from "./format";
import type { SchemaFact as Fact, SchemaLevel as Level, SchemaMeasure as Measure } from "../../schema";

// A card's Checks as rows: its facts and its measures, each at its level (neutral, information,
// a warning, an error), by the thing they describe; ui.tsx draws them as tables.

export interface MetricRow {
  label: string;
  tip: string;
  value: string;
  limit: string;
  /** Its level: a measure within its limit (pass, neutral) or beyond one, a limit for
   * information (info) or any other (warning); a fact's own; null, neutral (reported only, not
   * measured, a fact said). */
  state: "pass" | Exclude<Level, "neutral"> | null;
}

/** A card's rows of Checks: its facts, each at its level, then its measures against their
 * limits, those whose limit is information named in `information`. */
export function checkRows(metrics: Measure[], facts: Fact[], information: string[]): MetricRow[] {
  return [...factRows(facts), ...metricRows(metrics, information)];
}

/** Measures as rows, a measure held between a floor and a ceiling (the acceptance between 20
 * and 30 %) in one row, its band as its limit; a limit for information (`information`) said so,
 * a yes or no one as that alone. */
function metricRows(metrics: Measure[], information: string[]): MetricRow[] {
  const limitOf = (metric: Measure, limit: string) =>
    !information.includes(metric.name) || metric.threshold == null || metric.bound == null
      ? limit
      : metric.kind === "boolean"
        ? "for information"
        : `${limit} · for information`;
  const state = (metric: Measure, judged: boolean, passed: boolean): MetricRow["state"] =>
    !judged ? null : passed ? "pass" : information.includes(metric.name) ? "info" : "warning";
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
        limit: limitOf(metric, band(low, high)),
        state: state(metric, measured(metric), low.passed && high.passed),
      });
      return;
    }
    rows.push({
      label,
      tip,
      value: metricValue(metric),
      limit: limitOf(metric, metricLimit(metric)),
      state: state(metric, metric.threshold != null && metric.bound != null && measured(metric), metric.passed),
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

/** Facts as rows: each its label, a few words on its hover where it has them, its value, no
 * limit (as a measure reported only), and its level. */
function factRows(facts: Fact[]): MetricRow[] {
  return facts.map((fact) => ({
    label: fact.label,
    tip: fact.tip,
    value: fact.value,
    limit: NO_LIMIT,
    state: fact.level === "neutral" ? null : fact.level,
  }));
}

/** A card's rows by the thing they describe (a record's signal, its spectrum; "" where not
 * said), in the order measured, the things only facts describe after: each thing's facts, then
 * its measures. */
export function byObject(metrics: Measure[], facts: Fact[], information: string[]): [string, MetricRow[]][] {
  const objects = new Map<string, { facts: Fact[]; metrics: Measure[] }>();
  const rowsOf = (of: string) => {
    const found = objects.get(of) ?? { facts: [], metrics: [] };
    objects.set(of, found);
    return found;
  };
  for (const metric of metrics) rowsOf(metric.of ?? "").metrics.push(metric);
  for (const fact of facts) rowsOf(fact.of).facts.push(fact);
  return [...objects].map(([of, rows]) => [of, checkRows(rows.metrics, rows.facts, information)]);
}
