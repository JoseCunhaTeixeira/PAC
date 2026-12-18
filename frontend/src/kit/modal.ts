import { createContext, type RefObject, type SyntheticEvent, useEffect, useRef } from "react";

// The modal dialogs in the order they were shown, the last over the others.
const shown: HTMLDialogElement[] = [];

/** The modal dialog shown over all others, or null where none is. */
export function topModal(): HTMLDialogElement | null {
  return shown.findLast((dialog) => dialog.isConnected && dialog.matches(":modal")) ?? null;
}

/** The modal dialog a component is drawn in, null on the page: a dialog whose content steps by
 * the arrow keys gives its ref (useArrowKeys steps the top one alone). */
export const ModalLayer = createContext<RefObject<HTMLDialogElement | null> | null>(null);

/** A modal <dialog>'s props: shown over the page (showModal) while `open`, closed otherwise;
 * `onClose` told when it closes, by Escape or by `open`, and not when a dialog over it closes. */
export function useModal(open: boolean, onClose: () => void) {
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (open && !dialog.open) {
      dialog.showModal();
      // On top of those still shown.
      const under = shown.filter((one) => one !== dialog && one.isConnected && one.matches(":modal"));
      shown.splice(0, shown.length, ...under, dialog);
    } else if (!open && dialog.open) dialog.close();
  }, [open]);
  return {
    ref,
    // React passes a dialog's close on to the dialogs around it in its tree: its own alone.
    onClose: (event: SyntheticEvent<HTMLDialogElement>) => {
      if (event.target === event.currentTarget) onClose();
    },
  };
}
