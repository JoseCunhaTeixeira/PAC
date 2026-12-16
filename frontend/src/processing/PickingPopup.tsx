import { useId } from "react";
import { CrossIcon } from "../kit/icons";
import { useModal } from "../kit/modal";
import { xmidText } from "../kit/numbers";
import { WindowPicking } from "./WindowPicking";
import "./PickingPopup.css";

/** A run's window picked by hand in a popup over the page (the assistant's choosing page), with
 * the Dispersion picking page's own window part: open while `xmidM` names a window of `run`, its
 * arrows (and ← →) stepping along `xmidsM` (`onWindow`); `onPicked` after each pick, Auto-pick
 * and deletion. Close and Escape close it alone. */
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
            <WindowPicking folder={run} xmidM={xmidM} xmidsM={xmidsM} onWindow={onWindow} onPicked={onPicked} />
          </div>
        </>
      )}
    </dialog>
  );
}
