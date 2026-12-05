import { runDate } from "./format";
import { FolderIcon } from "../icons";
import type { RunCard, Setting } from "./types";
import { OriginTag, SEP } from "./ui";

// A run at a glance, for someone who does not know how it was made: its settings in a strip, in
// the order its records went through them, each with who set it.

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
