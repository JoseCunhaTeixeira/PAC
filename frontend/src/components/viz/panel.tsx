import type { ReactNode } from "react";
import {
  ArrowLeftIcon,
  ArrowRightIcon,
  DepthIcon,
  ImageIcon,
  OutcropIcon,
  PulseIcon,
} from "../icons";
import { neighbours } from "./cells";
import { MeasureCallout } from "./Measure";
import {
  Empty,
  ErrorBox,
  Fold,
  MeasureTables,
  PartBadge,
  Sentences,
  SettingsList,
  Skeleton,
  StatusBadge,
} from "./ui";
import type {
  SchemaCard as Card,
  SchemaCell as Cell,
  SchemaOverview as Overview,
  SchemaSentence as Sentence,
  SchemaStageKey as StageKey,
} from "../../schema";

// What every stage's panel is made of: its summary, and the selected unit's card, with its
// neighbours a click away. A card's badges say its state; it shows the unit, then, folded, what
// it says, the settings it ran with and its measures against their limits.

/** The stage along the line in a line. */
export function StageHead({ overview, error }: { overview: Overview | null; error: string | null }) {
  if (error) return <ErrorBox message={error} />;
  if (!overview) return <Skeleton height={54} />;
  return (
    <div className="viz-stage-head">
      <p className="viz-summary">{overview.summary}</p>
    </div>
  );
}

// A window's card's icon, as its stage's pages show it.
const STAGE_ICONS: Record<StageKey, ReactNode> = {
  records: <PulseIcon size={17} />,
  dispersion: <ImageIcon size={17} />,
  inversion: <DepthIcon size={17} />,
  petro: <OutcropIcon size={17} />,
};

/** A unit before and after the one shown, a click away: its key, and its name on the arrow's
 * hover. */
export interface Step {
  key: string;
  name: string;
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
    <span className="viz-nav">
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

const step = (cell: Cell | null): Step | null => (cell ? { key: cell.key, name: cell.hover[0] } : null);

export function UnitCard({
  card,
  error,
  selected,
  loading = false,
  lead = [],
  cells,
  onSelect,
  children,
  details,
  stage,
}: {
  card: Card | null;
  error: string | null;
  /** The unit selected, which the arrows step from: while its card loads, the last one shown
   * stays in its place, faded (`loading`), so the page does not move. */
  selected: string | null;
  loading?: boolean;
  /** Sentences said before the card's own (the window's shots). */
  lead?: Sentence[];
  cells: Cell[];
  onSelect: (key: string) => void;
  children?: ReactNode;
  details?: ReactNode;
  /** The stage the card is of: its icon, its measures' titles. */
  stage?: StageKey;
}) {
  const { before, after } = neighbours(cells, selected ?? card?.key ?? null);
  const arrows = <StepArrows before={step(before)} after={step(after)} onSelect={onSelect} />;
  if (error) {
    return (
      <section className="viz-card">
        <div className="viz-unit-head">{arrows}</div>
        <ErrorBox message={error} />
      </section>
    );
  }
  if (!card) {
    return (
      <section className="viz-card">
        <Skeleton height={22} style={{ width: "40%", marginBottom: 14 }} />
        <Skeleton height={16} style={{ marginBottom: 8 }} />
        <Skeleton height={16} style={{ width: "80%", marginBottom: 8 }} />
        <Skeleton height={16} style={{ width: "65%" }} />
      </section>
    );
  }
  // Folded under the unit, what it says: its first sentence (how it was made), what it was made
  // from (`lead`), then the rest; the measures in their tables, the sentences say what they do
  // not.
  const [made, ...rest] = card.sentences;
  const said = [...(made ? [made] : []), ...lead, ...rest];
  return (
    <section className={`viz-card${loading ? " viz-stale" : ""}`}>
      <div className="viz-unit-head">
        {stage && <span className="card-icon">{STAGE_ICONS[stage]}</span>}
        <strong>{card.title}</strong>
        {card.parts.length
          ? // Its parts said apart (a window's image, its curve): a badge each.
            card.parts.map((part) => <PartBadge key={part.label} part={part} />)
          : card.status !== "none" && <StatusBadge status={card.status} />}
        {arrows}
      </div>
      {children}
      {said.length > 0 && (
        <Fold title="Details">
          <Sentences sentences={said} />
        </Fold>
      )}
      {card.settings.length > 0 && (
        <Fold title="Settings">
          <SettingsList settings={card.settings} />
        </Fold>
      )}
      {/* Its measures, or in their place, without its report, the run's Measure. */}
      {card.no_report ? (
        <MeasureCallout>
          <strong>No report</strong>
        </MeasureCallout>
      ) : (
        <MeasureTables measures={card.measures} stage={stage} />
      )}
      {details}
    </section>
  );
}

export function NoRun({ children }: { children: ReactNode }) {
  return (
    <section className="viz-card">
      <Empty>{children}</Empty>
    </section>
  );
}
