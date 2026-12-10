import { describe, expect, it } from "vitest";

// Every page built one way, read in the pages' own code: a load's states the kit's (Empty,
// Loading, Failed), the kit's controls and cards (no second kit of Visualization's), every on/off
// the kit's Toggle, one legend of the windows' states, one computing form, and what the picking
// and inversion pages share written once (the run's picks read by useRun, the windows to invert
// one card, the job running found by the run bar alone).

// Each source file of the page by its path ("/src/…"), its tests and the generated schema left
// out.
const SOURCES = import.meta.glob(["/src/**/*.{ts,tsx}", "!/src/**/*.test.ts", "!/src/schema.ts"], {
  query: "?raw",
  import: "default",
  eager: true,
}) as Record<string, string>;
const STYLES = import.meta.glob("/src/**/*.css", { query: "?raw", import: "default", eager: true }) as Record<string, string>;
const KIT = "/src/components/kit.tsx";

/** The files of `files` whose text `pattern` matches, but `allowed`. */
function holding(files: Record<string, string>, pattern: RegExp, allowed: string[] = []): string[] {
  return Object.entries(files)
    .filter(([path, text]) => !allowed.includes(path) && pattern.test(text))
    .map(([path]) => path);
}

describe("a load's three states", () => {
  it("are the kit's: no skeleton, empty box or error box of a page's own", () => {
    expect(holding(SOURCES, /\bfunction (Skeleton|ErrorBox|Empty|Loading|Failed)\b/, [KIT])).toEqual([]);
    expect(holding(SOURCES, /\b(viz-skeleton|viz-empty)\b|<ErrorBox|<Skeleton/)).toEqual([]);
  });

  it("say what failed: every error the kit's Failed, titled, none built by hand", () => {
    expect(holding(SOURCES, /<Callout\s+tone="error"/, [KIT])).toEqual([]);
    expect(holding(SOURCES, /className="callout\b/, [KIT])).toEqual([]);
    expect(holding(SOURCES, />Error: \{/)).toEqual([]);
  });

  it("say what loads in the kit's Loading, not in a paragraph", () => {
    expect(holding(SOURCES, /<p\b[^>]*>[^<]*(Loading|Reading|Opening)[^<]*…/)).toEqual([]);
  });
});

describe("the kit", () => {
  it("is the one kit: no Visualization twin of its cards, badges, chips, fields, rows or tables", () => {
    const twins = /\bviz-(card|badge|chip|empty|field|muted|row|table)\b/;
    expect(holding(SOURCES, twins)).toEqual([]);
    expect(holding(STYLES, twins)).toEqual([]);
  });

  it("makes every on/off its Toggle: no checkbox of a page's own, no Off/On segments", () => {
    expect(holding(SOURCES, /type="checkbox"/, [KIT])).toEqual([]);
    expect(holding(SOURCES, /value: "on",\s*label: "On"/)).toEqual([]);
  });

  it("draws the windows' states in one legend, the rails' and Visualization's line's", () => {
    expect(holding(SOURCES, /\bviz-(swatch|legend-group)\b/)).toEqual([]);
    expect(holding(STYLES, /\bviz-(swatch|legend-group)\b/)).toEqual([]);
    expect(SOURCES["/src/VisualizationPage.tsx"]).toMatch(/<RailLegend\b/);
  });
});

describe("what Processing's pages share", () => {
  it("is one computing form, its wrapper in the computing page", () => {
    expect(holding(SOURCES, /ConfigForm\b/)).toEqual([]);
    for (const page of ["Active", "PassiveActive", "Passive"])
      expect(SOURCES[`/src/${page}ComputingPage.tsx`]).not.toMatch(/\bForm=/);
  });

  it("reads a run's windows, modes and picks through useRun on the picking and inversion pages", () => {
    const pages = ["/src/DispersionPickingPage.tsx", "/src/InversionPage.tsx", "/src/PetroInversionPage.tsx"];
    for (const page of pages) {
      expect(SOURCES[page]).toMatch(/\buseRun\(/);
      expect(SOURCES[page]).not.toMatch(/\/(windows|modes|picked)`/);
    }
  });

  it("is one card of the windows to invert for the two inversions", () => {
    for (const page of ["/src/InversionPage.tsx", "/src/PetroInversionPage.tsx"]) {
      expect(SOURCES[page]).toMatch(/<WindowsToInvert\b/);
      expect(SOURCES[page]).not.toMatch(/<PositionRail\b|rail-head/);
    }
  });

  it("finds the job a page left running in its run bar alone, which tells its page", () => {
    // The run's Measure job, no run bar's, is found by its own button's holder.
    const finders = ["/src/components/RunPanel.tsx", "/src/components/jobs.ts", "/src/components/viz/Measure.tsx"];
    expect(holding(SOURCES, /\brunningJob\(/, finders)).toEqual([]);
  });
});
