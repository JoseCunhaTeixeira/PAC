import { LassoIcon, SelectIcon, ZoomIcon } from "./icons";
import type { SegmentOption } from "./kit";
import type { DragTool } from "./plotBox";

// What a drag can do in a box's plots, each a bare icon (no hover) named for a screen reader
// (kit's BoxTools).

const SELECT: SegmentOption<DragTool> = { value: "select", label: <SelectIcon size={14} />, name: "Select" };
const ZOOM: SegmentOption<DragTool> = { value: "zoom", label: <ZoomIcon size={14} />, name: "Zoom" };

/** Every plot's tools: the pointer, the default, and the zoom box (a right drag moves a plot). */
export const DRAG_TOOLS = [SELECT, ZOOM];

/** The picking's: its lasso first (the page's default). */
export const PICK_TOOLS: SegmentOption<DragTool>[] = [
  { value: "lasso", label: <LassoIcon size={14} />, name: "Lasso" },
  ...DRAG_TOOLS,
];
