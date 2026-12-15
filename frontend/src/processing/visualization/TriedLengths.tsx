import { API } from "../../api";
import { Badge } from "../../kit/kit";
import { num, plural } from "../../kit/numbers";
import { Fold } from "./ui";
import type { SchemaTriedLengthView as TriedLength } from "../../schema";

// The window lengths PACo's workflow tried for a run, on its card, in a fold closed at first: a
// row a length, the trial windows that passed of those compared, the one the run kept marked, and
// a few of its images along the line, each said passed or not, loaded once the fold is open.

/** The image the workflow saved of the window at `xmidM` at `count` receivers, in run `folder`. */
const trialUrl = (folder: string, count: number, xmidM: number) =>
  `${API}/visualization/${encodeURIComponent(folder)}/trials/${count}/${xmidM}`;

export function TriedLengths({ folder, lengths }: { folder: string; lengths: TriedLength[] }) {
  if (lengths.length === 0) return null;
  return (
    <Fold title="Window lengths tried">
      <div className="viz-lengths">
        {lengths.map((length) => (
          <div key={length.window_receiver_count} className="viz-length">
            <div className="viz-length-head">
              <b>{plural(length.window_receiver_count, "receiver")}</b>
              <span data-tip="Trial windows whose fundamental-mode curve passed its checks">
                {length.passed_count} of {plural(length.compared_count, "window")} passed
              </span>
              {length.kept && <Badge tone="accent">Kept</Badge>}
            </div>
            {length.images.length > 0 && (
              <div className="viz-figures">
                {length.images.map((image) => {
                  const url = trialUrl(folder, length.window_receiver_count, image.xmid_m);
                  const at = `xmid ${num(image.xmid_m)} m`;
                  return (
                    <div key={image.xmid_m}>
                      <a href={url} target="_blank" rel="noreferrer">
                        <img src={url} alt={`Dispersion image at ${at}`} loading="lazy" />
                      </a>
                      <span className={`viz-length-caption${image.passed ? " clean" : ""}`}>
                        {at} · {image.passed ? "passed" : "not passed"}
                      </span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        ))}
      </div>
    </Fold>
  );
}
