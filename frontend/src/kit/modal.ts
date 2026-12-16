import { type SyntheticEvent, useEffect, useRef } from "react";

/** A modal <dialog>'s props: shown over the page (showModal) while `open`, closed otherwise;
 * `onClose` told when it closes, by Escape or by `open`, and not when a dialog over it closes. */
export function useModal(open: boolean, onClose: () => void) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) dialog.showModal();
    else if (!open && dialog.open) dialog.close();
  }, [open]);
  return {
    ref,
    // React passes a dialog's close on to the dialogs around it in its tree: its own alone.
    onClose: (event: SyntheticEvent<HTMLDialogElement>) => {
      if (event.target === event.currentTarget) onClose();
    },
  };
}
