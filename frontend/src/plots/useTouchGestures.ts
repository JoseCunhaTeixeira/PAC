import { type RefObject, useEffect, useRef } from "react";
import { cancelledGesture, type ClientPoint, fingerReader, type Gesture, type Happening, HOLD_MS, nextGesture } from "../kit/fingers";

/** The DOM's side of nextGesture: Touch Events on `element` (listeners not passive), the hold's
 * timer, `prevent` applied; the latest options read each time; none for a null `element` (off a
 * touch screen). Its fingers: those landed anywhere within it (on any of its parts: a pinch's two
 * may land on two), a finger whose part left the page lifted (its touch's events go to that part
 * alone, the element never told). `tool`: whether a finger landing there draws with the element's
 * one-finger tool (else it scrolls the page); `atOnce`, nextGesture's; `onElsewhere`: a finger
 * landed elsewhere on the page. */
export function useTouchGestures(
  element: RefObject<HTMLElement | SVGElement | null> | null,
  options: {
    tool?: (at: ClientPoint) => boolean;
    atOnce?: boolean;
    onHappening: (happening: Happening) => void;
    onElsewhere?: () => void;
  },
): void {
  const latest = useRef(options);
  useEffect(() => {
    latest.current = options;
  });
  useEffect(() => {
    const node = element?.current;
    if (!node) return;
    const target: GlobalEventHandlers = node;
    let gesture: Gesture = { kind: "none" };
    // The fingers within it, each with the part it landed on.
    const read = fingerReader();
    let fingers: ReturnType<typeof read> = [];
    let holdTimer = 0;
    const within = ({ on }: (typeof fingers)[number]) => on instanceof Node && node.contains(on);
    function step(event: TouchEvent | null) {
      fingers = (event ? read(event) : fingers).filter(within);
      const next =
        event?.type === "touchcancel"
          ? cancelledGesture(gesture)
          : nextGesture(gesture, fingers, performance.now(), (at) => latest.current.tool?.(at) ?? false, latest.current.atOnce);
      gesture = next.gesture;
      window.clearTimeout(holdTimer);
      if (gesture.kind === "pressed") holdTimer = window.setTimeout(() => step(null), HOLD_MS - (performance.now() - gesture.sinceMs));
      if (next.prevent && event?.cancelable) event.preventDefault();
      for (const happening of next.happened) latest.current.onHappening(happening);
    }
    // A phone's menu on a long press left out while a finger presses or holds.
    function menu(event: Event) {
      if (gesture.kind === "pressed" || gesture.kind === "held") event.preventDefault();
    }
    const touched = (event: TouchEvent) => step(event);
    function landed(event: TouchEvent) {
      if (!(event.target instanceof Node && node?.contains(event.target))) latest.current.onElsewhere?.();
    }
    for (const type of ["touchstart", "touchmove", "touchend", "touchcancel"] as const) target.addEventListener(type, touched, { passive: false });
    target.addEventListener("contextmenu", menu);
    document.addEventListener("touchstart", landed, { capture: true, passive: true });
    return () => {
      for (const type of ["touchstart", "touchmove", "touchend", "touchcancel"] as const) target.removeEventListener(type, touched);
      target.removeEventListener("contextmenu", menu);
      document.removeEventListener("touchstart", landed, true);
      window.clearTimeout(holdTimer);
    };
  }, [element]);
}
