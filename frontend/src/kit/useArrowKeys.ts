import { useContext, useEffect, useEffectEvent } from "react";
import { ModalLayer, topModal } from "./modal";

/** ← and → call `step` with -1 and 1, but in a form's fields, with a modifier held, or under a
 * modal dialog shown over the component's own layer (the page beneath stays as it is). */
export function useArrowKeys(step: (direction: -1 | 1) => void) {
  const layer = useContext(ModalLayer);
  const onKey = useEffectEvent((event: KeyboardEvent) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const target = event.target as HTMLElement | null;
    if (target?.closest("input, select, textarea, [contenteditable='true']")) return;
    if (topModal() !== (layer?.current ?? null)) return;
    event.preventDefault();
    step(event.key === "ArrowLeft" ? -1 : 1);
  });
  useEffect(() => {
    const listen = (event: KeyboardEvent) => onKey(event);
    window.addEventListener("keydown", listen);
    return () => window.removeEventListener("keydown", listen);
  }, []);
}
