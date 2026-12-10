import { describe, expect, it } from "vitest";
import { SECTION_MARGINS, sectionHeight, sectionPanels } from "./plotDraw";

describe("a section's panels, in the sections' one set of margins", () => {
  it("stacks its panels apart, sharing their axes, the positions under each", () => {
    const { left, top, bottom } = SECTION_MARGINS;
    const panels = sectionPanels(600, 3, 130, 30);
    expect(panels.map((panel) => panel.top)).toEqual([top, top + 160, top + 320]);
    expect(panels.map((panel) => panel.xAxis)).toEqual([30, 30, bottom]);
    for (const panel of panels) expect(panel).toMatchObject({ left, width: 600, height: 130, yAxis: left });
    expect(sectionHeight(panels)).toBe(top + 3 * 130 + 2 * 30 + bottom);
  });

  it("writes the positions under the last alone where asked", () => {
    expect(sectionPanels(600, 2, 170, 40, true).map((panel) => panel.xAxis)).toEqual([0, SECTION_MARGINS.bottom]);
  });

  it("makes a section of one panel its margins' own", () => {
    const [panel] = sectionPanels(600, 1, 320);
    expect(panel).toEqual({ left: SECTION_MARGINS.left, top: SECTION_MARGINS.top, width: 600, height: 320, xAxis: SECTION_MARGINS.bottom, yAxis: SECTION_MARGINS.left });
  });
});
