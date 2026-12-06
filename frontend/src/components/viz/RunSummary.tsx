import { runDate } from "./format";
import { FolderIcon } from "../icons";
import { MeasureCallout } from "./Measure";
import type { RunCard, Setting } from "./types";
import { OriginTag, SEP } from "./ui";

// A run at a glance, for someone who does not know how it was made: its settings in a strip, in
// the order its records went through them, each with who set it; its units saved without their
// report and the line's products not saved, and the job that measures and saves them.

function Tile({ setting }: { setting: Setting }) {
  return (
    <div className="viz-tile">
      <div className="viz-tile-label">{setting.label}</div>
      <div className="viz-tile-value">{setting.value}</div>
      {setting.detail
        .split(SEP)
        .filter(Boolean)
        .map((line) => (
          <div key={line} className="viz-tile-sub">
            {line}
          </div>
        ))}
      {setting.origin && <OriginTag origin={setting.origin} />}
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
    ...(count > 0 ? [`${count} ${count === 1 ? "unit" : "units"} without a report`] : []),
    ...(unsaved.length > 0 ? [`the line's ${listed(unsaved)} not saved`] : []),
  ].join(", ");
  return said.charAt(0).toUpperCase() + said.slice(1);
}

export function RunSummary({ card }: { card: RunCard }) {
  return (
    <section className="viz-card">
      <div className="viz-run-title">
        <span className="card-icon">
          <FolderIcon size={17} />
        </span>
        <strong>{card.profile}</strong>
        {card.mode && (
          <span className="viz-chip" data-tip={"Processing mode"}>
            {card.mode}
          </span>
        )}
        {card.started_at && <span className="viz-chip">{runDate(card.started_at)}</span>}
        {card.run_id === null && <span className="viz-chip">older layout: no run.json</span>}
      </div>
      {(card.unmeasured > 0 || card.unsaved.length > 0) && (
        <MeasureCallout>
          <strong>{lacking(card.unmeasured, card.unsaved)}.</strong>
        </MeasureCallout>
      )}
      {card.settings.length > 0 && (
        <div className="viz-tiles">
          {card.settings.map((one) => (
            <Tile key={one.key} setting={one} />
          ))}
        </div>
      )}
    </section>
  );
}
