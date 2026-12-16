import type { ReactNode } from "react";
import { Badge, Toggle, type BadgeTone } from "../../kit/kit";
import { capitalized } from "../../kit/tips";
import { STATE_TOKENS } from "../../theme";
import { objectTitle, STATUS_LABELS } from "./format";
import { byObject, type MetricRow } from "./rows";
import type { SavedFigure } from "./runFigures";
import "./viz.css";
import type {
  SchemaFact as Fact,
  SchemaMeasure as Measure,
  SchemaSetting as Setting,
  SchemaStageKey as StageKey,
  SchemaStatus as Status,
  SchemaWho as Who,
} from "../../schema";

// The pieces every panel of Visualization says things with: a state's badge, the settings a
// stage ran with, and folded under a card, its Checks: its measures against their limits, and its
// facts beside them, each row at its level.

/** A unit's state, or one of its parts', in the kit's badges' tones: its token's (theme.ts's
 * STATE_TOKENS), none neutral. */
function stateTone(status: Status): BadgeTone {
  const token = STATE_TOKENS[status];
  return token === "none" ? "neutral" : token;
}

/** Who made or decided something: PACo, or the user, in the colour of what is theirs (a curve
 * picked by hand's); `title` its hover. */
export function WhoBadge({ who, title }: { who: Who; title?: string }) {
  return who === "paco" ? (
    <Badge title={title}>PACo</Badge>
  ) : (
    <Badge tone={stateTone("hand")} title={title}>
      User
    </Badge>
  );
}

/** A state's badge, `why` its hover: why a check refused it or it failed, or whose it is. */
export function StatusBadge({ status, why = "" }: { status: Status; why?: string }) {
  return (
    <Badge tone={stateTone(status)} title={why || undefined}>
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


/** A table of rows: each its name, what it is on the name's hover, its value and its limit, in
 * its level's colour (viz.css). */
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
export function MeasureTables({
  measures,
  facts = [],
  information = [],
  stage,
}: {
  measures: Measure[];
  facts?: Fact[];
  /** The measures whose limit is information, by name (the card's). */
  information?: string[];
  stage?: StageKey;
}) {
  const title = (of: string) => (of ? objectTitle(of, stage) : "Check");
  const tables = byObject(measures, facts, information).map(([of, rows]): [string, MetricRow[]] => [title(of), rows]);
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
