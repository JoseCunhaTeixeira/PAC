import { useState } from "react";
import { runDate, runEnded, runState } from "./format";
import { API } from "../../api";
import { FolderIcon } from "../../kit/icons";
import { Badge, Callout, Card, Failed } from "../../kit/kit";
import { capitalized } from "../../kit/tips";
import { useJson } from "../../kit/useJson";
import { QuestionDialog } from "../../QuestionDialog";
import { keptRow } from "../../question";
import { MeasureCallout } from "./Measure";
import { Fold } from "./ui";
import type {
  SchemaChoice as Choice,
  SchemaHistoryLine as HistoryLine,
  SchemaQuestion as Question,
  SchemaRunCard as RunCard,
  SchemaSetting as Setting,
} from "../../schema";
import { plural } from "../../kit/numbers";

// A run at a glance, for someone who does not know how it was made: being computed (its windows
// shown as they finish), or how it ended where it did not complete (its finished windows kept);
// its settings in a strip, in the order its records went through them; its units saved without
// their report and the line's products not saved, and the job that measures and saves them (once
// it ends). A PACo run says so, what was done (its session, then your changes on PAC's pages) and
// why these settings.

// A moment of a PACo run's history, by its kind.
const HISTORY_KINDS: Record<string, string> = {
  cleaning: "Cleaning",
  step: "Step",
  given: "Your settings",
  line: "Line",
  picks: "Picks",
  inversion: "Inversion",
  models: "Models",
  pac: "On PAC's pages",
};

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
    </div>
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

/** A PACo run's history, a line a moment: when, what, said; a step's line opens its set as it
 * was asked, read-only, the row kept marked. */
function History({ lines }: { lines: HistoryLine[] }) {
  const [opened, setOpened] = useState<HistoryLine | null>(null);
  const asked = useJson<Question>(
    opened?.question ? `${API}/agent/questions/${opened.question.split("/").map(encodeURIComponent).join("/")}` : null,
  );
  return (
    <>
      <ol className="viz-history">
        {lines.map((line, index) => (
          <li key={index}>
            <span className="viz-history-at">{runDate(line.at)}</span>
            <span className="viz-history-kind">{HISTORY_KINDS[line.kind] ?? line.kind}</span>
            {line.question ? (
              <button type="button" className="ghost" onClick={() => setOpened(line)} data-tip="Its set, as it was asked">
                {line.said}
              </button>
            ) : (
              <span>{line.said}</span>
            )}
          </li>
        ))}
      </ol>
      {opened && asked.error && <Failed title="The set could not be read">{asked.error}</Failed>}
      {opened && asked.data && (
        <QuestionDialog
          key={opened.question}
          question={asked.data}
          open
          onClose={() => setOpened(null)}
          kept={keptRow(asked.data, opened.said)}
        />
      )}
    </>
  );
}

/** The line's settings PACo ran it with, each its value and why: the row kept at a step, or
 * yours. */
function Reasons({ reasons }: { reasons: Choice[] }) {
  return (
    <div className="table-wrap">
      <table className="viz-reasons">
        <thead>
          <tr>
            <th>Setting</th>
            <th className="num">Value</th>
            <th>Why</th>
          </tr>
        </thead>
        <tbody>
          {reasons.map((one) => (
            <tr key={one.setting}>
              <td>{one.setting}</td>
              <td className="num">{one.value}</td>
              <td>{capitalized(one.why)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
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
        {card.made_by === "paco" && <Badge title="Made with PACo">PACo</Badge>}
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
      {card.history.length > 0 && (
        <Fold title="What was done">
          <History lines={card.history} />
        </Fold>
      )}
      {card.reasons.length > 0 && (
        <Fold title="Why these settings">
          <Reasons reasons={card.reasons} />
        </Fold>
      )}
    </Card>
  );
}
