import type { ReactNode } from "react";
import { DepthIcon, ImageIcon, OutcropIcon, PulseIcon } from "../../kit/icons";
import { Card, Failed, Loading, StepArrows, type Step } from "../../kit/kit";
import { neighbours } from "./cells";
import { MeasureCallout } from "./Measure";
import {
  Fold,
  MeasureTables,
  PartBadge,
  Sentences,
  SettingsList,
  StatusBadge,
} from "./ui";
import type {
  SchemaCard as UnitCardData,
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
  if (error) return <Failed title="The stage along the line could not be read">{error}</Failed>;
  if (!overview) return <Loading what="Reading the stage along the line…" height={54} />;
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
  card: UnitCardData | null;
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
      <Card>
        <div className="viz-unit-head plot-head">
          <div className="viz-unit-title" />
          <div className="plot-tools">{arrows}</div>
        </div>
        <Failed title="Its card could not be read">{error}</Failed>
      </Card>
    );
  }
  if (!card) {
    // The room of a card's title and its first lines.
    return (
      <Card>
        <Loading what="Reading its card…" height={100} />
      </Card>
    );
  }
  // Folded under the unit, what it says: its first sentence (how it was made), what it was made
  // from (`lead`), then the rest; the measures in their tables, the sentences say what they do
  // not.
  const [made, ...rest] = card.sentences;
  const said = [...(made ? [made] : []), ...lead, ...rest];
  return (
    <Card className={loading ? "stale" : ""}>
      {/* Its head a plot's: its title and badges alone on their line, its arrows under them. */}
      <div className="viz-unit-head plot-head">
        <div className="viz-unit-title">
          {stage && <span className="card-icon">{STAGE_ICONS[stage]}</span>}
          <strong>{card.title}</strong>
          {card.parts.length
            ? // Its parts said apart (a window's image, its curve): a badge each.
              card.parts.map((part) => <PartBadge key={part.label} part={part} />)
            : card.status !== "none" && <StatusBadge status={card.status} />}
        </div>
        <div className="plot-tools">{arrows}</div>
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
        <MeasureTables measures={card.measures} stacks={card.stacks} stage={stage} />
      )}
      {details}
    </Card>
  );
}
