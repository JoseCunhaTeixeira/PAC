import { describe, expect, it } from "vitest";
import { COLOUR_BAR, colourBarFrame, SECTION_MARGINS, sectionHeight, sectionPanels } from "./plotDraw";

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

describe("a colour bar, as every plot's", () => {
  it("lies above its plot at its right, horizontal and small, its high end's value ending at the plot's right edge", () => {
    const plot = { left: 60, top: 30, width: 600, height: 300 };
    expect(colourBarFrame(plot, 20)).toEqual({
      x: 60 + 600 - 20 - COLOUR_BAR.valueGapPx - COLOUR_BAR.lengthPx,
      y: 30 - COLOUR_BAR.abovePx - COLOUR_BAR.thicknessPx,
      width: 120,
      height: 8,
    });
  });

  it("finds room above every section's first panel, its values' line whole", () => {
    expect(SECTION_MARGINS.top).toBeGreaterThanOrEqual(COLOUR_BAR.abovePx + COLOUR_BAR.thicknessPx + 8);
  });
});
