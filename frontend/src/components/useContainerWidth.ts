import { useEffect, useRef, useState } from "react";

// Tracks the live content width of a wrapper element via ResizeObserver, so
// canvases can rasterize at exactly their displayed size instead of being
// scaled by the browser after the fact (which blurs canvas-drawn text); and its
// height, for a plot that fills its wrapper both ways (the Computing page's section).
export function useContainerWidth<T extends HTMLElement>() {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  const [height, setHeight] = useState(0);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver((entries) => {
      const box = entries[0]?.contentRect;
      if (box?.width) {
        setWidth(box.width);
        setHeight(box.height);
      }
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  return [ref, width, height] as const;
}
