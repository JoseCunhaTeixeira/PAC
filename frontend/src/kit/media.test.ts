import { describe, expect, it } from "vitest";
import { PHONE_QUERY, TOUCH_QUERY } from "./media";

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
