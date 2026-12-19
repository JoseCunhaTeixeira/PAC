import { useEffect, useId, useState } from "react";
import { CrossIcon } from "../kit/icons";
import { NumberChecks } from "../kit/kit";
import { ModalLayer, useModal } from "../kit/modal";
import { WindowPicking } from "./WindowPicking";
import { holdSaid, useRunHold } from "../components/runHold";
import "./PickingPopup.css";

// The popup around its image (px): its margins, head, the image's title and tools, its legend,
// the pick bar on two lines and the paddings. The image takes the window's height less this, its
// picking all in view.
const AROUND_IMAGE_PX = 480;

/** The window's height, followed as it is resized. */
function useWindowHeight(): number {
  const [heightPx, setHeightPx] = useState(window.innerHeight);
  useEffect(() => {
    const resized = () => setHeightPx(window.innerHeight);
    window.addEventListener("resize", resized);
    return () => window.removeEventListener("resize", resized);
  }, []);
  return heightPx;
}

/** A run's window picked by hand in a popup over the page (the assistant's choosing page), with
 * the Dispersion picking page's own window part, its fields checked as on that page: open while
 * `xmidM` names a window of `run`, its
 * arrows (and ← →) stepping along `xmidsM` (`onWindow`); `onPicked` after each pick, Auto-pick
 * and deletion; frozen while a job holds the run, as the picking page, its head saying what holds
 * it. Its image as tall as the window leaves room for, the picking in view. Close and Escape
 * close it alone. */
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
  const windowHeightPx = useWindowHeight();
  return (
    <dialog {...modal} className="modal picking-popup" aria-labelledby={titleId}>
      {xmidM !== null && (
        <ModalLayer value={modal.ref}>
          <header className="modal-head">
            <div>
              {/* The window named once, by the image's title beside its arrows. */}
              <h2 id={titleId}>Pick by hand</h2>
              {/* Held: what holds it, where the hint stood, the picking kept in view. */}
              {hold !== null ? (
                <p className="picking-held">{holdSaid(hold)}</p>
              ) : (
                <p>Lasso a ridge and pick it, or Auto-pick. ← → for the next windows.</p>
              )}
            </div>
            <button type="button" className="ghost modal-close" aria-label="Close" onClick={onClose}>
              <CrossIcon size={16} />
            </button>
          </header>
          <div className="modal-body stack">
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
                maxImageHeightPx={windowHeightPx - AROUND_IMAGE_PX}
              />
            </NumberChecks>
          </div>
        </ModalLayer>
      )}
    </dialog>
  );
}
