import { useEffect, useEffectEvent } from "react";

/** ← and → call `step` with -1 and 1, but in a form's fields or with a modifier held. */
export function useArrowKeys(step: (direction: -1 | 1) => void) {
  const onStep = useEffectEvent(step);
  useEffect(() => {
    function onKey(event: KeyboardEvent) {
      if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      const target = event.target as HTMLElement | null;
      if (target?.closest("input, select, textarea, [contenteditable='true']")) return;
      event.preventDefault();
      onStep(event.key === "ArrowLeft" ? -1 : 1);
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
}
