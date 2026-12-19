import { useEffect, useEffectEvent, useRef } from "react";

/** `ask` for `input` (null: nothing to ask), `waitMs` after it last changed, one at a time: an
 * input given while one is asked waits for its answer, the latest alone asked then, those between
 * never. `ask` is given too what waits to be asked after it (`waiting`; null: nothing), for its
 * answer to know whether the input it answers is still the latest. */
export function useAskedInTurn<Input>(
  input: Input | null,
  ask: (input: Input, waiting: () => Input | null) => Promise<unknown>,
  waitMs = 0,
) {
  const next = useRef<Input | null>(null);
  const busy = useRef(false);
  const asked = useEffectEvent(ask);
  useEffect(() => {
    if (input === null) {
      next.current = null;
      return;
    }
    const timer = window.setTimeout(() => {
      next.current = input;
      if (busy.current) return; // asked once the one asked answers
      busy.current = true;
      void (async () => {
        for (let given = next.current; given !== null; given = next.current) {
          next.current = null;
          await asked(given, () => next.current).catch(() => undefined);
        }
        busy.current = false;
      })();
    }, waitMs);
    return () => window.clearTimeout(timer);
  }, [input, waitMs]);
}
