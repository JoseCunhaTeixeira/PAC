import { useLayoutEffect, useRef, useState } from "react";

// Tracks the live content width of a wrapper element via ResizeObserver, so
// canvases can rasterize at exactly their displayed size instead of being
// scaled by the browser after the fact (which blurs canvas-drawn text); and its
// height, for a plot that fills its wrapper both ways (the Drawing page's section).
// Measured first before the page is painted: a plot is never shown at a size
// guessed before it knew its place.
export function useContainerWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  const [height, setHeight] = useState(0);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measured = (box: { width: number; height: number }) => {
      if (box.width) {
        setWidth(box.width);
        setHeight(box.height);
      }
    };
    // Its content box, as the observer gives it: inside its padding.
    const style = getComputedStyle(el);
    measured({
      width: el.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight),
      height: el.clientHeight - parseFloat(style.paddingTop) - parseFloat(style.paddingBottom),
    });
    const observer = new ResizeObserver((entries) => {
      const box = entries[0]?.contentRect;
      if (box) measured(box);
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  return [ref, width, height] as const;
}
