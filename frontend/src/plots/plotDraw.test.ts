import { describe, expect, it } from "vitest";
import {
  COLOUR_BAR,
  colourBarFrame,
  colourBarLeftPx,
  drawAxes,
  drawGrid,
  inkOn,
  SECTION_MARGINS,
  sectionHeight,
  sectionPanels,
  strokeWaterTable,
  WATER_TABLE_COLOUR,
  writtenRow,
} from "./plotDraw";
import type { Range } from "./useZoom";

/** A canvas's 2D context keeping what is drawn on it: the rectangles stroked, the texts written
 * and where, the lines from point to point. */
function recording() {
  const rects: number[][] = [];
  const texts: { text: string; x: number; y: number }[] = [];
  const lines: number[][] = [];
  let from = [0, 0];
  const ctx = {
    strokeRect: (...rect: number[]) => rects.push(rect),
    fillText: (text: string, x: number, y: number) => texts.push({ text, x, y }),
    moveTo: (x: number, y: number) => (from = [x, y]),
    lineTo: (x: number, y: number) => {
      lines.push([...from, x, y]);
      from = [x, y];
    },
    beginPath: () => {},
    stroke: () => {},
    save: () => {},
    restore: () => {},
    // Every character 7 px wide.
    measureText: (text: string) => ({ width: 7 * text.length }),
  } as unknown as CanvasRenderingContext2D;
  return { ctx, rects, texts, lines };
}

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
    expect(colourBarFrame(plot, 20, 90)).toEqual({
      x: 60 + 600 - 20 - COLOUR_BAR.valueGapPx - COLOUR_BAR.lengthPx,
      y: 30 - COLOUR_BAR.abovePx - COLOUR_BAR.thicknessPx,
      width: 120,
      height: 8,
    });
  });

  it("shortens over a narrow plot, its title and its values whole above the plot", () => {
    // 20 px for the high end's value; its title and its low end's value 90 px with their gaps.
    const plot = { left: 60, top: 30, width: 165, height: 300 };
    const bar = colourBarFrame(plot, 20, 90);
    expect(colourBarLeftPx(30, 47)).toBe(COLOUR_BAR.valueGapPx + 30 + COLOUR_BAR.titleGapPx + 47);
    expect(bar.x + bar.width + COLOUR_BAR.valueGapPx + 20).toBeCloseTo(60 + 165, 6);
    expect(bar.x - 90).toBeGreaterThanOrEqual(60);
    expect(bar.width).toBeGreaterThanOrEqual(COLOUR_BAR.shortestPx);
    expect(bar.width).toBeLessThan(COLOUR_BAR.lengthPx);
  });

  it("finds room above every section's first panel, its values' line whole", () => {
    expect(SECTION_MARGINS.top).toBeGreaterThanOrEqual(COLOUR_BAR.abovePx + COLOUR_BAR.thicknessPx + 8);
  });
});

describe("a plot's frame and ticks, every canvas plot's", () => {
  const COLOURS = { axis: "#999", tick: "#666", title: "#000" };
  const plot = { left: 60, top: 30, width: 400, height: 220 };
  const bottom = plot.top + plot.height;
  const x = { view: [0, 100] as Range, at: (value: number) => plot.left + (value / 100) * plot.width };
  const y = { view: [0, 50] as Range, at: (value: number) => bottom - (value / 50) * plot.height };

  it("is a box, its round values under it and up its left edge, each beside its mark", () => {
    const { ctx, rects, texts, lines } = recording();
    drawAxes(ctx, plot, x, y, COLOURS);
    expect(rects).toEqual([[60.5, 30.5, 399, 219]]);
    expect(texts.filter((text) => text.y === bottom + 6).map((text) => text.text)).toEqual(["0", "20", "40", "60", "80", "100"]);
    expect(texts.filter((text) => text.x === plot.left - 7).map((text) => text.text)).toEqual(["0", "10", "20", "30", "40", "50"]);
    // Each mark 4 px out of the box.
    expect(lines).toContainEqual([140, bottom, 140, bottom + 4]);
    expect(lines).toContainEqual([plot.left - 4, y.at(10), plot.left, y.at(10)]);
  });

  it("keeps each value under it within its width: one at an end flush with that end, the others centred on their marks", () => {
    const { ctx, texts } = recording();
    drawAxes(ctx, plot, x, y, COLOURS);
    // "0" 7 px wide, "100" 21: their middles 3.5 and 10.5 px inside the box.
    expect(texts.filter((text) => text.y === bottom + 6).map((text) => text.x)).toEqual([
      plot.left + 3.5,
      140,
      220,
      300,
      380,
      plot.left + plot.width - 10.5,
    ]);
  });

  it("writes no values along an axis it is not given, and a unit after each where its axis has one", () => {
    const { ctx, texts } = recording();
    drawAxes(ctx, plot, null, { ...y, unit: "%" }, COLOURS);
    expect(texts.map((text) => text.text)).toEqual(["0 %", "10 %", "20 %", "30 %", "40 %", "50 %"]);
  });

  it("lays its grid's lines at its ticks, across the whole plot", () => {
    const { ctx, lines } = recording();
    drawGrid(ctx, plot, x, y, "#eee");
    expect(lines.filter(([x0, , x1]) => x0 === x1)).toEqual([0, 20, 40, 60, 80, 100].map((value) => [x.at(value), plot.top, x.at(value), bottom]));
    expect(lines.filter(([, y0, , y1]) => y0 === y1)).toEqual([0, 10, 20, 30, 40, 50].map((value) => [plot.left, y.at(value), plot.left + plot.width, y.at(value)]));
  });
});

describe("the water table on a section", () => {
  it("strokes its steps twice: a wide white halo first, then its dark blue dashes on it, seen on any soil", () => {
    const strokes: { style: string; width: number; dashes: number[] }[] = [];
    const lines: number[][] = [];
    let from = [0, 0];
    const ctx = {
      strokeStyle: "",
      lineWidth: 1,
      dashes: [] as number[],
      setLineDash(dashes: number[]) {
        this.dashes = dashes;
      },
      beginPath: () => {},
      moveTo: (x: number, y: number) => (from = [x, y]),
      lineTo: (x: number, y: number) => {
        lines.push([...from, x, y]);
        from = [x, y];
      },
      stroke() {
        strokes.push({ style: this.strokeStyle, width: this.lineWidth, dashes: this.dashes });
      },
    };

    strokeWaterTable(ctx as unknown as CanvasRenderingContext2D, [
      [10, 20, 50],
      [20, 30, 55],
    ]);

    expect(lines).toEqual([
      [10, 50, 20, 50],
      [20, 55, 30, 55],
    ]);
    expect(strokes).toHaveLength(2);
    const [halo, line] = strokes;
    expect(halo.style).toBe("rgba(255, 255, 255, 0.85)");
    expect(halo.width).toBeGreaterThan(line.width + 2);
    expect(line.style).toBe(WATER_TABLE_COLOUR);
    expect(line.dashes.length).toBeGreaterThan(0);
  });
});

describe("the ink on a colour", () => {
  it("is dark on a light colour, white on a dark one: a soil's name readable on its band", () => {
    expect(inkOn("#9481B6")).toBe("#1a1a1a");
    expect(inkOn("#ECEBE6")).toBe("#1a1a1a");
    expect(inkOn("#64252D")).toBe("#ffffff");
    expect(inkOn("#023E68")).toBe("#ffffff");
  });
  it("reads a colour shortened as the built page's CSS writes it (#000)", () => {
    expect(inkOn("#000")).toBe("#ffffff");
    expect(inkOn("#fff")).toBe("#1a1a1a");
  });
});

describe("where a band's text goes", () => {
  // Depths 20 px a metre from the plot's top, at 10 px; its bottom at 282 px.
  const yOf = (depthM: number) => 10 + depthM * 20;
  const band = (topM: number, bottomM: number): [number, number][] => [
    [0, topM],
    [1, topM],
    [1, bottomM],
    [0, bottomM],
  ];

  it("is the middle of what shows of it", () => {
    expect(writtenRow(band(0, 2), yOf, 10, 282)).toBe(30);
    // Above the plot's top in part: the middle of the part that shows.
    expect(writtenRow(band(-5, 1), yOf, 10, 282)).toBe(20);
  });

  it("is none where less than a line of text shows of it", () => {
    expect(writtenRow(band(2, 2.5), yOf, 10, 282)).toBeNull();
    expect(writtenRow(band(20, 30), yOf, 10, 282)).toBeNull();
  });
});
