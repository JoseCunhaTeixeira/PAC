import type { ReactNode } from "react";
import { DepthIcon, ImageIcon, OutcropIcon, PulseIcon } from "../../kit/icons";
import { Card, Failed, Loading, StepArrows, type Step, UnitHead } from "../../kit/kit";
import { neighbours } from "./cells";
import { MeasureCallout } from "./Measure";
import { Fold, MeasureTables, SettingsList, StatusBadge } from "./ui";
import type {
  SchemaDispersionCard,
  SchemaInversionCard,
  SchemaPetroCard,
  SchemaRecordCard,
  SchemaCell as Cell,
  SchemaFact as Fact,
  SchemaOverview as Overview,
  SchemaStageKey as StageKey,
} from "../../schema";

/** Any stage's unit card: what every one holds (its state, title, facts, measures, settings). */
type UnitCardData = SchemaRecordCard | SchemaDispersionCard | SchemaInversionCard | SchemaPetroCard;

// What every stage's panel is made of: its summary, and the selected unit's card, with its
// neighbours a click away. A card's badges say its state; it shows the unit, then, folded, the
// settings it ran with and its Checks: its measures against their limits, and its facts.

/** The stage along the profile in a line. */
export function StageHead({ overview, error }: { overview: Overview | null; error: string | null }) {
  if (error) return <Failed title="The overview could not be read">{error}</Failed>;
  if (!overview) return <Loading what="Reading the overview…" height={54} />;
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
  facts = [],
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
  /** Facts beside the card's own (the window's shots). */
  facts?: Fact[];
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
        <UnitHead arrows={arrows} />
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
  return (
    <Card className={loading ? "stale" : ""}>
      {/* Its head: its title and badges, the arrows to the units before and after at their right,
          on one line (the user's). */}
      <UnitHead icon={stage && STAGE_ICONS[stage]} title={card.title} arrows={arrows}>
        {card.status !== "none" && <StatusBadge status={card.status} why={card.why} />}
      </UnitHead>
      {children}
      {card.settings.length > 0 && (
        <Fold title="Settings">
          <SettingsList settings={card.settings} />
        </Fold>
      )}
      {/* Its measures and facts; without its report, what its files hold, and the run's Measure. */}
      <MeasureTables
        measures={card.measures}
        facts={[...card.facts, ...facts]}
        information={card.information}
        stage={stage}
      />
      {card.no_report && (
        <MeasureCallout>
          <strong>No report</strong>
        </MeasureCallout>
      )}
      {details}
    </Card>
  );
}
