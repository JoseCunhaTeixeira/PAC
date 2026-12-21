import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import css from "./index.css?raw";
import { cellColour } from "./plots/profileDraw";
import { vizPalette } from "./plots/palette";
import { canvasPalette, type Theme, withAlpha } from "./theme";

/** index.css's tokens for an element of `theme`: the root's (the light theme's), the dark
 * theme's over them. */
function cssTokens(theme: Theme): Record<string, string> {
  const found: Record<string, string> = {};
  for (const [, selectors, body] of css.replace(/\/\*[\s\S]*?\*\//g, "").matchAll(/([^{}]+)\{([^}]*)\}/g)) {
    const of = selectors.split(",").map((selector) => selector.trim());
    if (!of.includes(":root") && !(theme === "dark" && of.includes('[data-theme="dark"]'))) continue;
    for (const [, name, value] of body.matchAll(/(--[\w-]+):\s*([^;]+);/g)) found[name] = value.trim();
  }
  return found;
}

// The page as a browser computes it for an element of either theme, its --ok changed: what the
// canvases draw follows the CSS.
const CHANGED_OK = "#123456";
beforeAll(() => {
  vi.stubGlobal("document", {
    body: { append: () => undefined },
    createElement: () => ({ dataset: {}, remove: () => undefined }),
  });
  vi.stubGlobal("getComputedStyle", (element: { dataset: { theme: Theme } }) => ({
    getPropertyValue: (name: string) => (name === "--ok" ? CHANGED_OK : (cssTokens(element.dataset.theme)[name] ?? "")),
  }));
});
afterAll(() => {
  vi.unstubAllGlobals();
});

describe("the canvases' colours, the page's tokens read once", () => {
  for (const theme of ["light", "dark"] as const) {
    it(`draws the states, the text, the series and the hand in the ${theme} theme's tokens, as the badges beside the plots`, () => {
      const page = cssTokens(theme);
      const palette = vizPalette(theme);
      // The four levels: a warning (beyond limits) orange, an error (refused, failed) red; within
      // limits green, picked by hand indigo, none grey.
      expect(palette.status).toEqual({
        pass: CHANGED_OK,
        beyond: page["--warn"],
        refused: page["--bad"],
        failed: page["--bad"],
        hand: page["--accent"],
        none: page["--none"],
      });
      expect([palette.warn, palette.series, palette.hand, palette.ink, palette.muted, palette.selectedEdge]).toEqual([
        page["--warn"],
        page["--blue"],
        page["--accent"],
        page["--text"],
        page["--text-muted"],
        page["--text"],
      ]);
      const axes = canvasPalette(theme);
      expect([axes.tick, axes.title, axes.informed]).toEqual([page["--text-muted"], page["--text"], page["--warn"]]);
      // A window's cell within its limits, as the rails mix --ok into the page.
      expect(cellColour(theme, "pass", "rest")).toBe("rgba(18, 52, 86, 0.34)");
    });
  }
});

describe("the tokens read before the page's CSS loads", () => {
  it("are read again once it gives them", async () => {
    vi.resetModules();
    const { tokens } = await import("./theme");
    let loaded = false;
    vi.stubGlobal("getComputedStyle", () => ({
      getPropertyValue: (name: string) => (loaded ? (cssTokens("light")[name] ?? "") : ""),
    }));
    expect(tokens("light").text).toBe("");
    loaded = true;
    expect(tokens("light").text).toBe(cssTokens("light")["--text"]);
  });
});

describe("a colour at an opacity", () => {
  it("reads a token as the built page's CSS shortens it (#fff) as it reads it written in full", () => {
    expect(withAlpha("#fff", 0.62)).toBe("rgba(255, 255, 255, 0.62)");
    expect(withAlpha("#ffffff", 0.62)).toBe("rgba(255, 255, 255, 0.62)");
    expect(withAlpha("#11171f", 0.5)).toBe("rgba(17, 23, 31, 0.5)");
  });
});
