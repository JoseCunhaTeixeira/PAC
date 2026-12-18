import { useEffect, useState } from "react";

/** How many times the tab came back in front: a page showing what another tab or program may
 * change (a run's picks) reads it again at each. */
export function useFocusCount(): number {
  const [count, setCount] = useState(0);
  useEffect(() => {
    const back = () => setCount((seen) => seen + 1);
    window.addEventListener("focus", back);
    return () => window.removeEventListener("focus", back);
  }, []);
  return count;
}
