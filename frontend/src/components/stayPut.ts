import { useEffect } from "react";

// What was clicked stays where it is on screen while the page around it changes (a card
// reloading above it, a message appearing): for HOLD_MS after the press, each frame scrolls its
// drift back, which the browser's own anchoring does not always do. Scrolling on purpose (the
// wheel, a touch, a key that scrolls, the scrollbar) lets it go. What the page's scroll does not
// move (in a fixed or sticky box: the sidebar) is not held, and a pressed button's own nudge
// (button:active's 1 px) is not the page changing.
const HOLD_MS = 2_500;
// The keys that scroll the page, or move the focus, which scrolls to it.
const SCROLL_KEYS = new Set(["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End", " ", "Tab"]);
let held: { element: Element; button: Element | null; top: number; until: number } | null = null;
let frame = 0;

// Where `element` is on screen, the nudge of the button pressed (`button`, null: none) set aside.
function topOf(element: Element, button: Element | null): number {
  const nudgePx = button ? new DOMMatrixReadOnly(getComputedStyle(button).transform).m42 : 0;
  return element.getBoundingClientRect().top - nudgePx;
}

// Whether the page's scroll moves `element`: in no fixed or sticky box.
function movesWithPage(element: Element): boolean {
  for (let box: Element | null = element; box; box = box.parentElement) {
    const { position } = getComputedStyle(box);
    if (position === "fixed" || position === "sticky") return false;
  }
  return true;
}

function release() {
  held = null;
  cancelAnimationFrame(frame);
}

function step() {
  if (!held) return;
  if (performance.now() > held.until || !held.element.isConnected) {
    release();
    return;
  }
  const drift = topOf(held.element, held.button) - held.top;
  if (Math.abs(drift) >= 1) window.scrollBy(0, drift);
  frame = requestAnimationFrame(step);
}

/** Holds `element` where it is on screen for a moment, pressed within `button` where given:
 * see above. */
export function holdInPlace(element: Element, button: Element | null = null) {
  release();
  held = { element, button, top: topOf(element, button), until: performance.now() + HOLD_MS };
  frame = requestAnimationFrame(step);
}

/** `element` brought into view on purpose, by the least scroll (what a press failed, said under
 * it): what the press held in place let go. */
export function bringIntoView(element: Element) {
  release();
  element.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

/** Every press on the page holds what it pressed in place, a part of a drawing (an svg's, which
 * the press may drag) the drawing; one on the scrollbar (the document itself) or on what the
 * page's scroll does not move lets go, an element marked `data-moves-page` scrolls on purpose,
 * and a popup (a dialog over the page) leaves the page behind it as it is. */
export function useStayPut() {
  useEffect(() => {
    function down(event: PointerEvent) {
      const target = event.target instanceof Element ? event.target : null;
      if (target?.closest("[data-moves-page], dialog")) return;
      if (!target || target === document.documentElement || target === document.body || !movesWithPage(target)) {
        release();
        return;
      }
      holdInPlace(target.closest("svg") ?? target, target.closest("button"));
    }
    function key(event: KeyboardEvent) {
      if (SCROLL_KEYS.has(event.key)) release();
    }
    const inputs = ["wheel", "touchstart"];
    document.addEventListener("pointerdown", down, true);
    window.addEventListener("keydown", key);
    for (const input of inputs) window.addEventListener(input, release, { passive: true });
    return () => {
      document.removeEventListener("pointerdown", down, true);
      window.removeEventListener("keydown", key);
      for (const input of inputs) window.removeEventListener(input, release);
      release();
    };
  }, []);
}
