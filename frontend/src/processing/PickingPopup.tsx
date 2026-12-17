import { useId } from "react";
import { CrossIcon } from "../kit/icons";
import { Callout, NumberChecks } from "../kit/kit";
import { useModal } from "../kit/modal";
import { xmidText } from "../kit/numbers";
import { WindowPicking } from "./WindowPicking";
import { holdSaid, useRunHold } from "./runHold";
import "./PickingPopup.css";

/** A run's window picked by hand in a popup over the page (the assistant's choosing page), with
 * the Dispersion picking page's own window part, its fields checked as on that page: open while
 * `xmidM` names a window of `run`, its
 * arrows (and ← →) stepping along `xmidsM` (`onWindow`); `onPicked` after each pick, Auto-pick
 * and deletion; frozen while a job holds the run, as the picking page. Close and Escape close it
 * alone. */
export function PickingPopup({
  run,
  xmidM,
  xmidsM,
  onWindow,
  onPicked,
  onClose,
}: {
  run: string;
  xmidM: number | null;
  xmidsM: number[];
  onWindow: (xmidM: number) => void;
  onPicked: () => void;
  onClose: () => void;
}) {
  const modal = useModal(xmidM !== null, onClose);
  const titleId = useId();
  // Asked while it is open.
  const hold = useRunHold(xmidM !== null ? run : "");
  return (
    <dialog {...modal} className="modal picking-popup" aria-labelledby={titleId}>
      {xmidM !== null && (
        <>
          <header className="modal-head">
            <div>
              <h2 id={titleId}>{xmidText(xmidM)}</h2>
              <p>Lasso a ridge and pick it, or Auto-pick. ← → for the next windows.</p>
            </div>
            <button type="button" className="ghost modal-close" aria-label="Close" onClick={onClose}>
              <CrossIcon size={16} />
            </button>
          </header>
          <div className="modal-body stack">
            {hold !== null && <Callout>{holdSaid(hold)}</Callout>}
            {/* Its own fields' checks: the chat's page holds none. */}
            <NumberChecks>
              <WindowPicking
                folder={run}
                xmidM={xmidM}
                xmidsM={xmidsM}
                onWindow={onWindow}
                onPicked={onPicked}
                frozen={hold !== null}
                version={hold !== null}
              />
            </NumberChecks>
          </div>
        </>
      )}
    </dialog>
  );
}
