import { describe, expect, it } from "vitest";
import { LEAST_PANEL_H, PHONE_QUERY, panelHeight, TOUCH_QUERY } from "./media";

// The touch screens' rules are kept apart from the desktop's: every stylesheet rule that asks about
// the pointer asks one of the two queries, word for word, so nothing a mouse sees changes with them.

const STYLES = import.meta.glob("/src/**/*.css", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const spaced = (query: string) => query.replace(/\s+/g, " ").trim();

describe("the touch screens' media queries", () => {
  it("every @media naming the pointer is the touch screen's or the phone's", () => {
    const preludes = Object.values(STYLES)
      .flatMap((sheet) => [...sheet.matchAll(/@media([^{]*)\{/g)].map((found) => spaced(found[1])))
      .filter((prelude) => prelude.includes("pointer"));
    expect(preludes.length).toBeGreaterThan(0);
    for (const prelude of preludes) expect([spaced(TOUCH_QUERY), spaced(PHONE_QUERY)]).toContain(prelude);
  });
});

describe("panels sharing a phone's room", () => {
  it("each as tall as the room lets it up to its most, never under its least (the plot then taller than the room)", () => {
    // Three panels of at most 130 px, their axes 170 px: off a phone, the room unbounded.
    expect(panelHeight(130, Infinity, 170, 3)).toBe(130);
    expect(panelHeight(130, 500, 170, 3)).toBe(110);
    // A phone sideways 390 px tall: 342 px between PAC's bars, the three still within them.
    expect(panelHeight(130, 342, 170, 3)).toBe(57);
    // Shorter (its browser's bars shown, a keyboard open): never under the least.
    expect(panelHeight(130, 244, 170, 3)).toBe(LEAST_PANEL_H);
    expect(panelHeight(130, 120, 170, 3)).toBe(LEAST_PANEL_H);
    expect(LEAST_PANEL_H).toBe(56);
  });
});
