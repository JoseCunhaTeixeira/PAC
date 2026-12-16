import { useEffect, useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import { createPortal } from "react-dom";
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
      const element = target?.closest<HTMLElement>("[data-tip]") ?? null;
      const text = element?.dataset.tip;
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
    document.addEventListener("mouseover", show);
    document.addEventListener("mouseleave", hide);
    document.addEventListener("focusin", focused);
    document.addEventListener("focusout", hide);
    window.addEventListener("keydown", keyed, true);
    window.addEventListener("scroll", hide, true);
    window.addEventListener("mousedown", pointed, true);
    return () => {
      document.removeEventListener("mouseover", show);
      document.removeEventListener("mouseleave", hide);
      document.removeEventListener("focusin", focused);
      document.removeEventListener("focusout", hide);
      window.removeEventListener("keydown", keyed, true);
      window.removeEventListener("scroll", hide, true);
      window.removeEventListener("mousedown", pointed, true);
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
