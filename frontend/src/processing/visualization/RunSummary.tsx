import { useState } from "react";
import { runDate, runEnded, runState } from "../../components/runs";
import { API } from "../../api";
import { FolderIcon } from "../../kit/icons";
import { Badge, Callout, Card, Failed } from "../../kit/kit";
import { useJson } from "../../kit/useJson";
import { QuestionDialog } from "../../QuestionDialog";
import { keptRow } from "../../question";
import { MeasureCallout } from "./Measure";
import { holdSaid, holdTone } from "../../components/runHold";
import { Fold, WhoBadge } from "./ui";
import type {
  SchemaHistoryLine as HistoryLine,
  SchemaQuestion as Question,
  SchemaRunCard as RunCard,
  SchemaRunHolder as RunHolder,
  SchemaSetting as Setting,
} from "../../schema";
import { plural } from "../../kit/numbers";

// A run at a glance, for someone who does not know how it was made: being computed (its windows
// shown as they finish), or how it ended where it did not complete (its finished windows kept);
// its settings in a strip, in the order its records went through them; its units saved without
// their report and the profile's products not saved, and the job that measures and saves them (once
// it ends). Who made it, PACo or the user, and its history: when, where, who and what (PACo's
// session where PACo made it, its profile computed else, then the changes made on PAC's pages).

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
 * the profile's products not saved (`unsaved`). */
function lacking(count: number, unsaved: string[]): string {
  const said = [
    ...(count > 0 ? [`${plural(count, "unit")} without a report`] : []),
    ...(unsaved.length > 0 ? [`the profile's ${listed(unsaved)} not saved`] : []),
  ].join(", ");
  return said.charAt(0).toUpperCase() + said.slice(1);
}

/** A run's history, a row a moment: when, where, who and what; a step's row opens its set as it
 * was asked, read-only, the row kept marked. */
function History({ lines }: { lines: HistoryLine[] }) {
  const [opened, setOpened] = useState<HistoryLine | null>(null);
  const asked = useJson<Question>(
    opened?.question ? `${API}/agent/questions/${opened.question.split("/").map(encodeURIComponent).join("/")}` : null,
  );
  return (
    <>
      <div className="table-wrap">
        <table className="viz-history">
          <thead>
            <tr>
              <th>When</th>
              <th>Where</th>
              <th>Who</th>
              <th>What</th>
            </tr>
          </thead>
          <tbody>
            {lines.map((line, index) => (
              <tr key={index}>
                <td className="viz-history-at">{runDate(line.at)}</td>
                <td>{line.where}</td>
                <td>{line.who && <WhoBadge who={line.who} />}</td>
                <td>
                  {line.said}
                  {line.question && (
                    // Opening while its set is read: the click seen at once.
                    <button
                      type="button"
                      className="secondary"
                      disabled={opened === line && asked.loading}
                      aria-busy={opened === line && asked.loading}
                      onClick={() => setOpened(line)}
                    >
                      {opened === line && asked.loading ? "Opening…" : "See the set"}
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {opened && asked.error && <Failed title="The set could not be read">{asked.error}</Failed>}
      {opened && asked.data && (
        <QuestionDialog
          key={opened.question}
          question={asked.data}
          open
          onClose={() => setOpened(null)}
          kept={keptRow(asked.data, opened)}
        />
      )}
    </>
  );
}

/** The run's card: who made it, its state, `holder` what holds it (its card's computing first),
 * its Measure where it lacks reports, its settings and its history. */
export function RunSummary({ card, holder }: { card: RunCard; holder: RunHolder | null }) {
  const state = runState(card.being_computed, card.ended);
  const ended = card.being_computed ? null : runEnded(card.ended, card.error);
  return (
    <Card>
      <div className="viz-run-title">
        <span className="card-icon">
          <FolderIcon size={17} />
        </span>
        <strong>{card.profile}</strong>
        {card.made_by && (
          <WhoBadge who={card.made_by} title={card.made_by === "paco" ? "Made with PACo" : "Made on PAC's pages"} />
        )}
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
      {holder !== null && (
        <Callout tone={holdTone(holder)}>{holdSaid(holder, { meanwhile: holder === "computing" ? "Its windows show here as they finish." : undefined })}</Callout>
      )}
      {ended && <Callout tone={card.ended === "failed" ? "error" : "warn"}>{ended}</Callout>}
      {/* Measured by nothing while a job holds it: its own Measure still followed. */}
      {(holder === null || holder === "measuring") && (card.unmeasured_count > 0 || card.unsaved.length > 0) && (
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
        <Fold title="History">
          <History lines={card.history} />
        </Fold>
      )}
    </Card>
  );
}
