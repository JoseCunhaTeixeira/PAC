import { HandIcon, LassoIcon, SelectIcon, ZoomIcon } from "./icons";
import type { SegmentOption } from "./kit";
import type { DragTool } from "./plotBox";

// What a drag can do in a box's plots, each a bare icon (no hover) named for a screen reader
// (kit's BoxTools).

const SELECT: SegmentOption<DragTool> = { value: "select", label: <SelectIcon size={14} />, name: "Select" };
const HAND: SegmentOption<DragTool> = { value: "pan", label: <HandIcon size={14} />, name: "Hand" };
const ZOOM: SegmentOption<DragTool> = { value: "zoom", label: <ZoomIcon size={14} />, name: "Zoom" };

/** Every plot's tools: the pointer, the default, the hand and the zoom box. */
export const DRAG_TOOLS = [SELECT, HAND, ZOOM];

/** The picking's: its lasso first (the page's default). */
export const PICK_TOOLS: SegmentOption<DragTool>[] = [
  { value: "lasso", label: <LassoIcon size={14} />, name: "Lasso" },
  ...DRAG_TOOLS,
];
