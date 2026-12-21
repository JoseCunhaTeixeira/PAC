import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";

// The plots of a box (a card) share its tools, on its head's right (kit's BoxTools): the true
// scale's switch of its x–z sections, what a left drag does, for all of them at once, and one
// reset for those zoomed. The pointer's left drag moves the view of every plot, in a box or not,
// as the middle button's or a Shift drag does whatever the tool (dragKind). Every plot of PAC, in
// either app, shows each tool by its one cursor, and a closed hand while it moves.

/** What a left drag does in a plot: move the view (the pointer: a click still selects where the
 * plot selects), or draw a zoom box. */
export type Tool = "select" | "zoom";

/** What a drag does in a box: a plot's tools, or the picking's lasso. */
export type DragTool = Tool | "lasso";

/** Each tool's cursor over a plot. */
export const TOOL_CURSORS: Record<DragTool, string> = {
  select: "default",
  zoom: "zoom-in",
  lasso: "crosshair",
};

/** The cursor while a drag moves the view, whatever the tool: a closed hand. */
export const MOVING_CURSOR = "grabbing";

/** What a drag does in a plot, from its button (0 the left, 1 the middle, 2 the right), Shift,
 * where it starts (the plot, or an axis's tick labels) and the tool: the left button zooms an
 * axis along its labels, draws the zoom's box with the zoom and moves the view with the pointer;
 * the middle one, or Shift, moves the view whatever the tool; the right one is the page's (null). */
export function dragKind(button: number, shiftKey: boolean, region: "plot" | "x" | "y", tool: Tool): "pan" | "zoom" | null {
  if (button === 1 || (button === 0 && shiftKey)) return "pan";
  if (button !== 0) return null;
  return region !== "plot" || tool === "zoom" ? "zoom" : "pan";
}

/** An x–z section's scale: its vertical exaggeration as shown (1 at true scale), whether it is
 * shown at true scale, and the change of that. */
export interface SectionScale {
  exaggeration: number;
  trueScale: boolean;
  setTrueScale: (trueScale: boolean) => void;
}

export interface PlotBox {
  tool: DragTool;
  setTool: (tool: DragTool) => void;
  /** Adds a zoomed plot's way back to its full view; returns its removal. */
  add: (reset: () => void) => () => void;
  /** Whether a plot of the box is zoomed, and their way back to their full views. */
  zoomed: boolean;
  reset: () => void;
  /** Adds an x–z section's scale; returns its removal. */
  addScale: (scale: SectionScale) => () => void;
  /** The scales of the box's x–z sections, one switch for all. */
  scales: readonly SectionScale[];
}

export const PlotBoxContext = createContext<PlotBox | null>(null);

/** The box a plot is in, null outside any. */
export function usePlotBox(): PlotBox | null {
  return useContext(PlotBoxContext);
}

/** A box's state: its tool, the pointer at first, or the page's (`held`, changed by `onTool`),
 * and its zoomed plots. */
export function usePlotBoxState(held?: DragTool, onTool?: (tool: DragTool) => void): PlotBox {
  const [own, setOwn] = useState<DragTool>("select");
  const [resets, setResets] = useState<ReadonlySet<() => void>>(() => new Set());
  const add = useCallback((reset: () => void) => {
    setResets((was) => new Set(was).add(reset));
    return () =>
      setResets((was) => {
        const next = new Set(was);
        next.delete(reset);
        return next;
      });
  }, []);
  const [scales, setScales] = useState<readonly SectionScale[]>([]);
  const addScale = useCallback((scale: SectionScale) => {
    setScales((was) => [...was, scale]);
    return () => setScales((was) => was.filter((one) => one !== scale));
  }, []);
  const tool = held ?? own;
  const setTool = onTool ?? setOwn;
  return useMemo(
    () => ({ tool, setTool, add, zoomed: resets.size > 0, reset: () => resets.forEach((one) => one()), addScale, scales }),
    [tool, setTool, add, resets, addScale, scales],
  );
}

/** While `zoomed`, hands the plot's way back to its whole view (`reset`, the latest) to the box
 * it is in, for the box's "Reset zoom". */
export function useBoxReset(zoomed: boolean, reset: () => void): void {
  const latest = useRef(reset);
  useEffect(() => {
    latest.current = reset;
  });
  const add = usePlotBox()?.add;
  useEffect(() => {
    if (!add || !zoomed) return;
    return add(() => latest.current());
  }, [add, zoomed]);
}

/** Hands an x–z section's scale to the box it is in: its switch then among the box's tools; a plot
 * of other axes hands none (null). */
export function useBoxScale(scale: SectionScale | null): void {
  const addScale = usePlotBox()?.addScale;
  const { exaggeration, trueScale, setTrueScale } = scale ?? {};
  useEffect(() => {
    if (!addScale || exaggeration === undefined || trueScale === undefined || !setTrueScale) return;
    return addScale({ exaggeration, trueScale, setTrueScale });
  }, [addScale, exaggeration, trueScale, setTrueScale]);
}
