import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import { createPortal } from "react-dom";
import { cancelledGesture, fingerReader, type Gesture, HOLD_MS, nextGesture, TIP_STAYS_MS } from "../kit/fingers";
import { TooltipLines } from "../kit/TipLines";

// Every element with a `data-tip` says it on hover, and on a keyboard's focus (the field reached by
// Tab says what a hover would), as the plots' own tooltips do: its first line
// in bold, then one bullet a line (the lines split on "\n"). One layer for the whole app, so that
// every hover looks alike; the innermost element's tip wins. `data-tip-align="right"` opens it
// leftward (an element at a card's right edge), `data-tip-place="above"` over the element,
// `data-tip-place="right"` beside it (a tool rail's, off what it draws on; on a container, every
// tip in it: the collapsed sidebar's), `data-tip-tone="danger"` says what is wrong (a number
// field's issue) in red. A tip that would leave the window's bottom opens over its element. An
// element's in a modal dialog is drawn in that dialog: the browser shows the dialog over the page.
// On a touch screen a finger's hold says it (kit/fingers.ts): shown while held and a moment after the
// lift, the lift choosing nothing.

interface Shown {
  lines: string[];
  x: number;
  top: number; // the element's edges
  bottom: number;
  right: number;
  align: "center" | "right";
  place: "below" | "above" | "right";
  danger: boolean;
  // The modal dialog its element is in, which the tip is drawn in: over it, never under.
  dialog: HTMLDialogElement | null;
  width?: number; // the tip's own, once drawn
}

// A tip's distance from its element, and the least from the window's edges (px).
const GAP = 8;
const EDGE = 8;

export function TipLayer() {
  const [shown, setShown] = useState<Shown | null>(null);
  const tip = useRef<HTMLDivElement>(null);

  useEffect(() => {
    // Whether the last thing done was a key's: a field focused by a click says nothing more than
    // its hover.
    let byKeyboard = false;
    function show(event: Event) {
      const target = event.target instanceof Element ? event.target : null;
      showFor(target?.closest<HTMLElement>("[data-tip]") ?? null);
    }
    function showFor(element: HTMLElement | null) {
      const text = element?.dataset.tip ?? element?.querySelector(":scope > title")?.textContent;
      if (!element || !text) {
        setShown(null);
        return;
      }
      const box = element.getBoundingClientRect();
      const right = element.dataset.tipAlign === "right";
      const asked = element.closest<HTMLElement>("[data-tip-place]")?.dataset.tipPlace;
      setShown({
        lines: text.split("\n").filter((line) => line.trim()),
        x: right ? box.right : box.left + box.width / 2,
        top: box.top,
        bottom: box.bottom,
        right: box.right,
        align: right ? "right" : "center",
        place: asked === "above" || asked === "right" ? asked : "below",
        danger: element.dataset.tipTone === "danger",
        dialog: element.closest("dialog"),
      });
    }
    function hide() {
      setShown(null);
    }
    function keyed() {
      byKeyboard = true;
    }
    function pointed() {
      byKeyboard = false;
      hide();
    }
    function focused(event: FocusEvent) {
      if (byKeyboard) show(event);
    }
    // A finger's hold: the fingers and the elements they landed on, the gesture, the tip it shows
    // (none elsewhere: a hold there does nothing), the hold's timer and the tip's once the finger lifts.
    const read = fingerReader();
    let fingers: ReturnType<typeof read> = [];
    let gesture: Gesture = { kind: "none" };
    let holding: HTMLElement | null = null;
    let holdTimer = 0;
    let goneTimer = 0;
    // The tip of the element the pressing or holding finger landed on: its data-tip, or the hint an
    // svg part's <title> gives a mouse, the innermost.
    const tipOf = () => {
      const now = gesture;
      const on = "id" in now ? fingers.find((finger) => finger.id === now.id)?.on : null;
      return on instanceof Element ? on.closest<HTMLElement>("[data-tip], svg :has(> title)") : null;
    };
    function step(event: TouchEvent | null) {
      // The hold's time come, the element landed on gone from the page: its finger lifted unseen
      // (its touch's events go to that element alone), no hold.
      fingers = event ? read(event) : fingers.filter(({ on }) => on instanceof Node && on.isConnected);
      const next = event?.type === "touchcancel" ? cancelledGesture(gesture) : nextGesture(gesture, fingers, performance.now(), () => false);
      gesture = next.gesture;
      window.clearTimeout(holdTimer);
      if (gesture.kind === "pressed") holdTimer = window.setTimeout(() => step(null), HOLD_MS - (performance.now() - gesture.sinceMs));
      for (const happening of next.happened) {
        if (happening.type === "hold") {
          holding = tipOf();
          if (holding) {
            window.clearTimeout(goneTimer);
            showFor(holding);
          }
        } else if (happening.type === "holdEnd" && holding) {
          // The lift's click: the hold chose nothing (a lift's alone: a finger landing ends it too).
          if (event?.type === "touchend") event.preventDefault();
          holding = null;
          goneTimer = window.setTimeout(hide, TIP_STAYS_MS);
        }
      }
    }
    const touched = (event: TouchEvent) => step(event);
    // A hold's menu (a phone's long press) over a tip left out: the tip says it.
    function menu(event: MouseEvent) {
      if ((gesture.kind === "pressed" || gesture.kind === "held") && tipOf()) event.preventDefault();
    }
    document.addEventListener("mouseover", show);
    document.addEventListener("mouseleave", hide);
    document.addEventListener("focusin", focused);
    document.addEventListener("focusout", hide);
    window.addEventListener("keydown", keyed, true);
    window.addEventListener("scroll", hide, true);
    window.addEventListener("mousedown", pointed, true);
    document.addEventListener("touchstart", touched, { capture: true, passive: true });
    document.addEventListener("touchmove", touched, { capture: true, passive: true });
    document.addEventListener("touchend", touched, { capture: true, passive: false });
    document.addEventListener("touchcancel", touched, { capture: true, passive: true });
    document.addEventListener("contextmenu", menu, true);
    return () => {
      document.removeEventListener("mouseover", show);
      document.removeEventListener("mouseleave", hide);
      document.removeEventListener("focusin", focused);
      document.removeEventListener("focusout", hide);
      window.removeEventListener("keydown", keyed, true);
      window.removeEventListener("scroll", hide, true);
      window.removeEventListener("mousedown", pointed, true);
      document.removeEventListener("touchstart", touched, true);
      document.removeEventListener("touchmove", touched, true);
      document.removeEventListener("touchend", touched, true);
      document.removeEventListener("touchcancel", touched, true);
      document.removeEventListener("contextmenu", menu, true);
      window.clearTimeout(holdTimer);
      window.clearTimeout(goneTimer);
    };
  }, []);

  // Measured once drawn, before the screen shows it: its width, to keep it on screen; under the
  // element unless it would leave the window's bottom and fits over it.
  useLayoutEffect(() => {
    const drawn = tip.current;
    if (!shown || !drawn) return;
    const [width, height] = [drawn.offsetWidth, drawn.offsetHeight];
    const flips =
      shown.place === "below" && shown.bottom + GAP + height > window.innerHeight - EDGE && shown.top - GAP - height >= EDGE;
    if (width !== shown.width || flips) setShown({ ...shown, width, place: flips ? "above" : shown.place });
  }, [shown]);

  if (!shown) return null;
  // Kept on screen: beside the element, its middle at the element's; else centred under (or
  // over) it, as near as its width lets it stay in the window.
  const half = (shown.width ?? 0) / 2;
  const left = shown.align === "right" ? undefined : Math.min(Math.max(shown.x, half + EDGE), window.innerWidth - half - EDGE);
  const above = shown.place === "above";
  const style: CSSProperties =
    shown.place === "right"
      ? { left: shown.right + GAP, top: (shown.top + shown.bottom) / 2, transform: "translateY(-50%)" }
      : {
          left,
          right: shown.align === "right" ? Math.max(8, window.innerWidth - shown.x) : undefined,
          top: above ? undefined : shown.bottom + GAP,
          bottom: above ? window.innerHeight - (shown.top - GAP) : undefined,
          transform: shown.align === "right" ? undefined : "translateX(-50%)",
        };
  const drawn = (
    <div ref={tip} className={shown.danger ? "tip-layer danger" : "tip-layer"} role="tooltip" style={style}>
      <TooltipLines lines={shown.lines} />
    </div>
  );
  return shown.dialog ? createPortal(drawn, shown.dialog) : drawn;
}
