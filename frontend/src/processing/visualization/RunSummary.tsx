import { runDate, runEnded, runState } from "./format";
import { FolderIcon } from "../../kit/icons";
import { Badge, Callout, Card } from "../../kit/kit";
import { capitalized } from "../../kit/tips";
import { MeasureCallout } from "./Measure";
import { TriedLengths } from "./TriedLengths";
import { Fold, OriginTag } from "./ui";
import type { SchemaRunCard as RunCard, SchemaSetting as Setting } from "../../schema";
import { plural } from "../../kit/numbers";

// A run at a glance, for someone who does not know how it was made: being computed (its windows
// shown as they finish), or how it ended where it did not complete (its finished windows kept);
// its settings in a strip, in the order its records went through them, each with who set it, and
// folded under them why the workflow chose those it chose and the window lengths it tried; its
// units saved without their report and the line's products not saved, and the job that measures
// and saves them (once it ends).

function Tile({ setting }: { setting: Setting }) {
  return (
    <div className="viz-tile">
      <div className="viz-tile-label">{setting.label}</div>
      <div className="viz-tile-value">{setting.value}</div>
      {setting.details.map((line) => (
        <div key={line} className="viz-tile-sub">
          {line}
        </div>
      ))}
      {setting.origin && <OriginTag origin={setting.origin} />}
    </div>
  );
}

/** Why the workflow chose the settings it chose, a line a tile that says it, in a fold; nothing in
 * a run it did not make. */
function Reasons({ settings }: { settings: Setting[] }) {
  const chosen = settings.filter((one) => one.origin === "workflow" && one.why);
  if (chosen.length === 0) return null;
  return (
    <Fold title="Why">
      <dl className="viz-settings">
        {chosen.map((one) => (
          <div key={one.key} style={{ display: "contents" }}>
            <dt>{one.label}</dt>
            <dd>{capitalized(one.why)}.</dd>
          </div>
        ))}
      </dl>
    </Fold>
  );
}

/** `names` in a sentence: "a", "a and b", "a, b and c". */
function listed(names: string[]): string {
  return names.length > 1 ? `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}` : names[0];
}

/** What the run lacks until it is measured: its units saved without their report (`count`),
 * the line's products not saved (`unsaved`). */
function lacking(count: number, unsaved: string[]): string {
  const said = [
    ...(count > 0 ? [`${plural(count, "unit")} without a report`] : []),
    ...(unsaved.length > 0 ? [`the line's ${listed(unsaved)} not saved`] : []),
  ].join(", ");
  return said.charAt(0).toUpperCase() + said.slice(1);
}

export function RunSummary({ card }: { card: RunCard }) {
  const state = runState(card.being_computed, card.ended);
  const ended = card.being_computed ? null : runEnded(card.ended, card.error);
  return (
    <Card>
      <div className="viz-run-title">
        <span className="card-icon">
          <FolderIcon size={17} />
        </span>
        <strong>{card.profile}</strong>
        <Badge title="Processing mode">{card.mode}</Badge>
        {card.started_at && <Badge title="When the run began">{runDate(card.started_at)}</Badge>}
        {state && (
          <Badge
            tone={card.being_computed ? "accent" : card.ended === "failed" ? "bad" : "warn"}
            title={card.being_computed ? "Computed now, by PAC or another program" : "How the run ended"}
          >
            {state}
          </Badge>
        )}
      </div>
      {card.being_computed && (
        <Callout>
          Being computed. Its windows show here as they finish. Picking, measuring and inversion wait for its end.
        </Callout>
      )}
      {ended && <Callout tone={card.ended === "failed" ? "error" : "warn"}>{ended}</Callout>}
      {!card.being_computed && (card.unmeasured_count > 0 || card.unsaved.length > 0) && (
        <MeasureCallout>
          <strong>{lacking(card.unmeasured_count, card.unsaved)}.</strong>
        </MeasureCallout>
      )}
      {card.settings.length > 0 && (
        <div className="viz-tiles">
          {card.settings.map((one) => (
            <Tile key={one.key} setting={one} />
          ))}
        </div>
      )}
      <Reasons settings={card.settings} />
      <TriedLengths folder={card.folder} lengths={card.tried_lengths} />
    </Card>
  );
}
