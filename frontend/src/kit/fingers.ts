// Fingers on an element, read as a gesture: a tap (the browser's click), a hold, a drag by the
// element's one-finger tool, the page's scroll, or a pinch by two fingers. The touch events' handlers
// (the tips' hold, the plots' gestures) step it on each event, and on the hold's timer.

/** A finger held this long without moving holds. */
export const HOLD_MS = 500;
/** A finger moving at most this far still taps or holds. */
export const SLOP_PX = 10;
/** A held tip stays this long once the finger lifts. */
export const TIP_STAYS_MS = 2_000;

/** A point in the window, as a touch event gives it (clientX, clientY), in CSS px. */
export type ClientPoint = readonly [number, number];
export interface Finger {
  id: number;
  at: ClientPoint;
}
export type Gesture =
  | { kind: "none" }
  | { kind: "pressed"; id: number; from: ClientPoint; sinceMs: number; tool: boolean }
  | { kind: "held"; id: number }
  | { kind: "dragged"; id: number }
  // The page's: nothing more until every finger lifts.
  | { kind: "scrolled" }
  | { kind: "pinched"; ids: readonly [number, number]; from: readonly [ClientPoint, ClientPoint] }
  // A pinch over, a finger still down.
  | { kind: "spent" };
export type Happening =
  | { type: "hold"; at: ClientPoint }
  | { type: "holdMove"; at: ClientPoint }
  | { type: "holdEnd" }
  | { type: "dragStart"; at: ClientPoint }
  | { type: "dragMove"; at: ClientPoint }
  | { type: "dragEnd" }
  // A drag dropped as a second finger lands: nothing of it kept.
  | { type: "dragCancel" }
  | { type: "pinchStart" }
  | { type: "pinch"; from: readonly [ClientPoint, ClientPoint]; to: readonly [ClientPoint, ClientPoint] }
  | { type: "pinchEnd" };

const NONE: Gesture = { kind: "none" };

/** The gesture once the browser took the fingers back (touchcancel: a system's gesture, a call):
 * what went on dropped, nothing of a drag kept (a zoom box, a lasso), no default to prevent. */
export function cancelledGesture(gesture: Gesture): { gesture: Gesture; happened: Happening[]; prevent: boolean } {
  const ended: Partial<Record<Gesture["kind"], Happening>> = {
    held: { type: "holdEnd" },
    dragged: { type: "dragCancel" },
    pinched: { type: "pinchEnd" },
  };
  const happening = ended[gesture.kind];
  return { gesture: NONE, happened: happening ? [happening] : [], prevent: false };
}

/** A touch event's fingers, as nextGesture takes them, each with the part of the page it landed on
 * (`on`): numbered anew each time a touch lands. A browser numbers a new touch as a lifted one
 * (Android's first finger always 0), and a touch lifted unseen (its part gone from the page, its
 * events going there alone) would be taken for the next. One reader for each follower of the
 * fingers: it keeps their numbers. */
export function fingerReader(): (event: TouchEvent) => (Finger & { on: EventTarget | null })[] {
  let landings = 0;
  const numbers = new Map<number, number>();
  const numberOf = (identifier: number) => {
    const known = numbers.get(identifier);
    if (known !== undefined) return known;
    numbers.set(identifier, ++landings);
    return landings;
  };
  return (event) => {
    if (event.type === "touchstart") for (const touch of event.changedTouches) numbers.delete(touch.identifier);
    return [...event.touches].map((touch) => ({ id: numberOf(touch.identifier), at: [touch.clientX, touch.clientY] as const, on: touch.target }));
  };
}

/** The gesture once the fingers on the element are `fingers` at `nowMs` (a touch event's, or the
 * hold's timer with the fingers unchanged). `tool` says whether a finger landing at a point uses the
 * element's one-finger tool, asked as the first finger lands; `atOnce`, whether the tool takes such
 * a finger from its first move (a section's grab, dragged at once by its own pointer handlers), the
 * page's scroll then left out inside the slop too. `prevent`: the event's default (a scroll, the
 * browser's click after a hold) is to be prevented. */
export function nextGesture(
  gesture: Gesture,
  fingers: readonly Finger[],
  nowMs: number,
  tool: (at: ClientPoint) => boolean,
  atOnce = false,
): { gesture: Gesture; happened: Happening[]; prevent: boolean } {
  const result = (next: Gesture, happened: Happening[] = [], prevent = false) => ({ gesture: next, happened, prevent });
  // Every finger lifted: what went on ends; a tap's click and a scroll the browser's.
  if (fingers.length === 0) {
    if (gesture.kind === "held") return result(NONE, [{ type: "holdEnd" }], true);
    if (gesture.kind === "dragged") return result(NONE, [{ type: "dragEnd" }], true);
    if (gesture.kind === "pinched") return result(NONE, [{ type: "pinchEnd" }], true);
    return result(NONE, [], gesture.kind === "spent");
  }
  // Two fingers or more pinch, by the first two, but in the page's scroll.
  if (fingers.length >= 2 && gesture.kind !== "scrolled") {
    if (gesture.kind === "pinched") {
      const [one, two] = gesture.ids.map((id) => fingers.find((finger) => finger.id === id));
      if (one && two) return result(gesture, [{ type: "pinch", from: gesture.from, to: [one.at, two.at] }], true);
      return result({ kind: "spent" }, [{ type: "pinchEnd" }], true);
    }
    const [one, two] = fingers;
    const dropped: Happening[] = gesture.kind === "held" ? [{ type: "holdEnd" }] : gesture.kind === "dragged" ? [{ type: "dragCancel" }] : [];
    return result({ kind: "pinched", ids: [one.id, two.id], from: [one.at, two.at] }, [...dropped, { type: "pinchStart" }], true);
  }
  const finger = fingers[0];
  const pressed = (): Gesture => ({ kind: "pressed", id: finger.id, from: finger.at, sinceMs: nowMs, tool: tool(finger.at) });
  switch (gesture.kind) {
    case "none":
      return result(pressed());
    case "pressed": {
      if (finger.id !== gesture.id) return result(pressed());
      if (Math.hypot(finger.at[0] - gesture.from[0], finger.at[1] - gesture.from[1]) > SLOP_PX)
        return gesture.tool
          ? result({ kind: "dragged", id: gesture.id }, [{ type: "dragStart", at: gesture.from }, { type: "dragMove", at: finger.at }], true)
          : result({ kind: "scrolled" });
      if (nowMs - gesture.sinceMs >= HOLD_MS) return result({ kind: "held", id: gesture.id }, [{ type: "hold", at: finger.at }], true);
      return result(gesture, [], gesture.tool && atOnce);
    }
    // Another finger than the one held or dragged: that one lifted unseen (its element left the
    // page, its touch's events going to it alone), its gesture over; the new one presses.
    case "held":
      if (finger.id !== gesture.id) return result(pressed(), [{ type: "holdEnd" }]);
      return result(gesture, [{ type: "holdMove", at: finger.at }], true);
    case "dragged":
      if (finger.id !== gesture.id) return result(pressed(), [{ type: "dragEnd" }]);
      return result(gesture, [{ type: "dragMove", at: finger.at }], true);
    case "pinched":
      return result({ kind: "spent" }, [{ type: "pinchEnd" }], true);
    case "spent":
      return result(gesture, [], true);
    case "scrolled":
      return result(gesture);
  }
}
