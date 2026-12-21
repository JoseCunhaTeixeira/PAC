import { describe, expect, it } from "vitest";
import { DRAG_TOOLS } from "./dragTools";
import { dragKind, TOOL_CURSORS } from "./plotBox";

describe("a drag in a plot", () => {
  it("moves the view with the pointer's left drag, the middle button or Shift", () => {
    expect(dragKind(0, false, "plot", "select")).toBe("pan");
    expect(dragKind(1, false, "plot", "select")).toBe("pan");
    expect(dragKind(1, false, "plot", "zoom")).toBe("pan");
    expect(dragKind(0, true, "plot", "zoom")).toBe("pan");
    expect(dragKind(0, true, "y", "zoom")).toBe("pan");
  });

  it("zooms with the left button: an axis along its labels whatever the tool, a box with the zoom", () => {
    expect(dragKind(0, false, "plot", "zoom")).toBe("zoom");
    expect(dragKind(0, false, "x", "select")).toBe("zoom");
    expect(dragKind(0, false, "y", "zoom")).toBe("zoom");
  });

  it("leaves the right button to the page", () => {
    expect(dragKind(2, false, "plot", "select")).toBeNull();
    expect(dragKind(2, false, "x", "zoom")).toBeNull();
    expect(dragKind(3, false, "plot", "zoom")).toBeNull();
  });

  it("is chosen among the pointer and the zoom, no hand", () => {
    expect(TOOL_CURSORS).toEqual({ select: "default", zoom: "zoom-in", lasso: "crosshair" });
    expect(DRAG_TOOLS.map((tool) => tool.name)).toEqual(["Select", "Zoom"]);
  });
});
