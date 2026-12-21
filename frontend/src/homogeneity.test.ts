import { describe, expect, it } from "vitest";
import { FONT_FAMILY } from "./theme";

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
const KIT = "/src/kit/kit.tsx";
// The profile plots: the profile from above over a run or a profile's records, in both apps, and
// the computing pages' geometry.
const PROFILE_PLOTS = ["/src/plots/ProfilePlot.tsx", "/src/processing/GeometryPlot.tsx"];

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

  it("draws the windows' states in one legend, the rails' and Visualization's profile's", () => {
    expect(holding(SOURCES, /\bviz-(swatch|legend-group)\b/)).toEqual([]);
    expect(holding(STYLES, /\bviz-(swatch|legend-group)\b/)).toEqual([]);
    expect(SOURCES["/src/processing/VisualizationPage.tsx"]).toMatch(/<RailLegend\b/);
  });
});

describe("the plots' furniture", () => {
  const PLOT_DRAW = "/src/plots/plotDraw.ts";
  const SECTIONS = ["PseudoSectionCanvas", "PseudoSectionComparisonCanvas", "VelocitySectionCanvas", "PetroSectionCanvas"];

  it("draws every colour bar one way, plotDraw's: horizontal, above its plot at its right, in both apps", () => {
    expect(holding(SOURCES, /\blegend(Canvas|Context|RowCount|ImageData)\b|\bLEGEND_[WH]\b/)).toEqual([]);
    for (const canvas of ["PseudoSectionCanvas", "PseudoSectionComparisonCanvas", "VelocitySectionCanvas", "DispersionImageCanvas", "SpectrumCanvas"])
      expect(SOURCES[`/src/plots/${canvas}.tsx`]).toMatch(/\bdrawColourBar\(/);
    // No bar up a plot's side: Modeling's sections (svg) place theirs by plotDraw's frame too.
    expect(holding(SOURCES, /\bside: "(right|above)"|\bColourBarPlace\b|\bBAR_(WIDTH|GAP)_PX\b/)).toEqual([]);
    expect(SOURCES["/src/modeling/SectionPlot.tsx"]).toMatch(/\bcolourBarFrame\(/);
  });

  it("lays every section out in one set of margins and its panels one way, and writes their axes' titles one way", () => {
    expect(holding(SOURCES, /\bfunction (panels|verticalLabel)\(/)).toEqual([]);
    for (const canvas of SECTIONS) {
      const text = SOURCES[`/src/plots/${canvas}.tsx`];
      expect(text).toMatch(/\bsectionPanels\(/);
      expect(text).toMatch(/\bdrawAxisTitles\(/);
      expect(text).not.toMatch(/\bMARGIN_(LEFT|RIGHT|TOP|BOTTOM)_PX\b/);
    }
    expect(holding(SOURCES, /\bSECTION_MARGINS\s*=/, [PLOT_DRAW])).toEqual([]);
  });

  // Every canvas plot of Processing's and Modeling's: its frame, ticks and titles drawn by plotDraw.
  const CANVASES = [
    ...["DispersionImageCanvas", "SpectrumCanvas", "LinePlot", "ProfileGather", ...SECTIONS].map((canvas) => `/src/plots/${canvas}.tsx`),
    "/src/processing/visualization/ChainPlots.tsx",
  ];
  const LINE_PLOTS = ["/src/plots/LinePlot.tsx", "/src/processing/visualization/ChainPlots.tsx"];

  it("finds an axis's ticks one way, axisTicks': round, about one per 80 px across and 44 px up", () => {
    expect(holding(SOURCES, /\b(niceTicks|niceStep|evenTicks|tickDecimals)\(|\bfunction \w*[tT]icks\(/, ["/src/plots/useZoom.ts"])).toEqual([]);
  });

  it("frames every plot one way, drawAxes': a box, its ticks' marks out of it, their values beside them, its titles drawAxisTitles'", () => {
    expect(holding(SOURCES, /\bstrokeRect\(|\bdrawSectionAxes\b|\brotate\(-Math\.PI \/ 2\)/, [PLOT_DRAW])).toEqual([]);
    for (const canvas of CANVASES) {
      expect(SOURCES[canvas], canvas).toMatch(/\bdrawAxes\(/);
      expect(SOURCES[canvas], canvas).toMatch(/\bdrawAxisTitles\(/);
    }
  });

  // A light grid under a plot of lines, none over an image; the Drawing page's section the
  // lines what is drawn on it snaps to.
  it("draws a light grid on the plots of lines alone, and the snapping lines on the Drawing page's section alone", () => {
    for (const plot of LINE_PLOTS) expect(SOURCES[plot], plot).toMatch(/\bdrawGrid\(/);
    expect(holding(SOURCES, /\bdrawGrid\(/, [PLOT_DRAW, ...LINE_PLOTS])).toEqual([]);
    expect(holding(SOURCES, /\bgraticule\b/, ["/src/modeling/SectionPlot.tsx", "/src/modeling/Section.tsx"])).toEqual([]);
  });

  it("writes every plot's text in one weight, the canvases' (CANVAS_FONT's): no bold tick or axis title", () => {
    expect(holding(STYLES, /\.(tick|axis)\s*\{[^}]*font-weight/)).toEqual([]);
  });

  // The fonts PAC ships, so that its pages lay out the same on every computer: the page's and
  // the plots' one family, its code's another, both bundled from npm and loaded at the start.
  it("writes the page and its plots in Inter, its code in JetBrains Mono, the fonts PAC ships", () => {
    const css = STYLES["/src/index.css"];
    const pageFamily = /:root\s*\{[^}]*?\bfont-family:\s*([^;]+);/.exec(css)![1].replace(/\s+/g, " ").trim();
    expect(pageFamily).toBe('"Inter Variable", sans-serif');
    expect(FONT_FAMILY).toBe(pageFamily);
    expect(/--font-mono:\s*([^;]+);/.exec(css)![1].trim()).toBe('"JetBrains Mono Variable", monospace');
    expect(SOURCES["/src/main.tsx"]).toMatch(/import ["']@fontsource-variable\/inter["']/);
    expect(SOURCES["/src/main.tsx"]).toMatch(/import ["']@fontsource-variable\/jetbrains-mono["']/);
  });
});

describe("every plot", () => {
  const PLOTS = [
    "/src/plots/DispersionImageCanvas.tsx",
    "/src/plots/SpectrumCanvas.tsx",
    "/src/plots/VelocitySectionCanvas.tsx",
    "/src/plots/PseudoSectionCanvas.tsx",
    "/src/plots/PseudoSectionComparisonCanvas.tsx",
    "/src/plots/PetroSectionCanvas.tsx",
    "/src/plots/LinePlot.tsx",
    "/src/plots/ProfileGather.tsx",
    "/src/plots/ProfilePlot.tsx",
    "/src/processing/GeometryPlot.tsx",
    "/src/processing/visualization/ChainPlots.tsx",
    "/src/modeling/SectionPlot.tsx",
  ];

  it("stands in the kit's Plot: its legend under it on the left, what the pointer reads on the right", () => {
    for (const plot of PLOTS) expect(SOURCES[plot], plot).toMatch(/<Plot\b/);
  });

  // The user's: every legend under its plot, on the left; the dispersion image's picked curves no
  // longer named over the image.
  it("writes its legend in its foot, the dispersion image's curves too: none drawn over a plot", () => {
    const image = SOURCES["/src/plots/DispersionImageCanvas.tsx"];
    expect(image).toMatch(/<Plot\b[^>]*\blegend=/);
    expect(image).not.toMatch(/\bfillRect\(/);
  });

  // The user's: a profile's records under the same profile from above as a run's, in both apps.
  it("draws the profile from above one way, ProfilePlot's: over a run, over a profile's records", () => {
    expect(holding(SOURCES, /\bdrawLaneLabels\(/, ["/src/plots/profileDraw.ts", ...PROFILE_PLOTS])).toEqual([]);
  });

  it("has the same room above and below it, the kit's: no margin of a page's own over its title", () => {
    expect(holding(SOURCES, /style=\{\{ marginTop: \d+ \}\}[^>]*>\s*<PlotHead\b/)).toEqual([]);
  });

  // The user's: a plot's title never on its buttons' line, but for the arrows to the units before
  // and after, at its right. Its head the kit's PlotHead, or a card of plots' (Card's `plots`): its
  // title alone on its line, its buttons on the next, at the right; its tools placed by those heads
  // alone, but in the profile plots (their fields' line, as they were).
  it("has one head, the kit's: its title alone on its line, its buttons on the next at the right", () => {
    expect(holding(SOURCES, /\b(box-head|viz-toolbar)\b/)).toEqual([]);
    expect(holding(STYLES, /\b(box-head|viz-toolbar)\b/)).toEqual([]);
    expect(holding(SOURCES, /<BoxTools\b/, [KIT, "/src/processing/computing.tsx"])).toEqual([]);
  });
});

describe("every control a person presses", () => {
  // The user's: the toggles no rounder than the other buttons.
  it("is rounded as the buttons: no pill", () => {
    expect(holding(STYLES, /(\.chip|\.pick-step|\.run-next a)\s*\{[^}]*border-radius:\s*999px/)).toEqual([]);
  });

  // The profile plots say what the pointer is on in a hover beside it, as they always did (the
  // user's); their foot only their legend.

  it("reads what is under the pointer in its foot, the profile plots in a hover: no other plot's hover", () => {
    expect(holding(SOURCES, /\bHoverTooltip\b|<TipLines\b|\bhover-tooltip\b/, ["/src/kit/TipLines.tsx", ...PROFILE_PLOTS])).toEqual([]);
    expect(holding(STYLES, /\bhover-tooltip\b/, ["/src/kit/kit.css"])).toEqual([]);
    for (const plot of PROFILE_PLOTS) {
      expect(SOURCES[plot], plot).toMatch(/className="hover-tooltip"/);
      expect(SOURCES[plot], plot).toMatch(/<Plot\b[^>]*\breads=\{false\}/);
    }
  });
});

describe("the chat", () => {
  // The user's: an answer's tokens a line of their own, nothing on its hover.
  it("says an answer's tokens without a hover", () => {
    const chat = SOURCES["/src/ChatPage.tsx"];
    expect(chat).toMatch(/className="chat-tokens"/);
    expect(chat).not.toMatch(/className="chat-tokens"[^>]*\bdata-tip=/);
  });
});

describe("what Processing's pages share", () => {
  it("is one computing form, its wrapper in the computing page", () => {
    expect(holding(SOURCES, /ConfigForm\b/)).toEqual([]);
    for (const page of ["Active", "PassiveActive", "Passive"])
      expect(SOURCES[`/src/processing/${page}ComputingPage.tsx`]).not.toMatch(/\bForm=/);
  });

  it("reads a run's windows, modes and picks through useRun on the picking and inversion pages", () => {
    const pages = ["/src/processing/DispersionPickingPage.tsx", "/src/processing/InversionPage.tsx", "/src/processing/PetroInversionPage.tsx"];
    for (const page of pages) {
      expect(SOURCES[page]).toMatch(/\buseRun\(/);
      expect(SOURCES[page]).not.toMatch(/\/(windows|modes|picked)`/);
    }
  });

  it("says a part of a whole a fraction, never a share, as sigpipe does", () => {
    // The noun ("the share", "a cell's share", "Share of"); the verb ("the panels share their
    // axes") as it is.
    const partOfAWhole = /(?:(?<![a-z])(?:the|a|its|their) |'s )share(?![a-z])|(?<![a-z])share of(?![a-z])/i;
    expect(holding(SOURCES, partOfAWhole)).toEqual([]);
  });

  it("matches a window's middle one way, sameXmid's: never at a position's margin", () => {
    expect(holding(SOURCES, /samePosition\([^)]*(xmid|places?M\b|leftM|pickingAt)/)).toEqual([]);
  });

  it("is one card of the windows to invert for the two inversions", () => {
    for (const page of ["/src/processing/InversionPage.tsx", "/src/processing/PetroInversionPage.tsx"]) {
      expect(SOURCES[page]).toMatch(/<WindowsToInvert\b/);
      expect(SOURCES[page]).not.toMatch(/<PositionRail\b|rail-head/);
    }
  });

  it("finds the job a page left running in its run bar alone, which tells its page", () => {
    // The run's Measure job and the Drawing page's Check, no run bar's, are each found by its own
    // button's holder.
    const finders = [
      "/src/components/RunPanel.tsx",
      "/src/components/jobs.ts",
      "/src/processing/visualization/Measure.tsx",
      "/src/modeling/useTiming.ts",
    ];
    expect(holding(SOURCES, /\brunningJob\(/, finders)).toEqual([]);
  });
});

// The folders say who may import whom: the kit (kit/) every page's, importing no other folder;
// the plots (plots/) and what both apps share besides (components/) neither app; an app
// (processing/, modeling/) not the other.
const MAY_NOT_IMPORT: Record<string, string[]> = {
  "/src/kit/": ["/src/plots/", "/src/components/", "/src/processing/", "/src/modeling/"],
  "/src/plots/": ["/src/processing/", "/src/modeling/"],
  "/src/components/": ["/src/processing/", "/src/modeling/"],
  "/src/processing/": ["/src/modeling/"],
  "/src/modeling/": ["/src/processing/"],
};

/** What the file at `path` imports, by the paths its relative imports resolve to. */
function importsOf(path: string, text: string): string[] {
  return [...text.matchAll(/\bfrom\s+["'](\.[^"']*)["']|\bimport\s*\(?\s*["'](\.[^"']*)["']/g)].map(
    (match) => new URL(match[1] ?? match[2], `file://${path}`).pathname,
  );
}

describe("the folders", () => {
  it("hold the kit, the plots, and each app's pages, parts and Visualization", () => {
    const paths = Object.keys(SOURCES);
    for (const path of [
      "/src/kit/kit.tsx",
      "/src/kit/numbers.ts",
      "/src/kit/stored.ts",
      "/src/kit/useJson.ts",
      "/src/plots/useZoom.ts",
      "/src/plots/colormaps.ts",
      "/src/plots/profileDraw.ts",
      "/src/processing/VisualizationPage.tsx",
      "/src/processing/computing.tsx",
      "/src/processing/visualization/panel.tsx",
    ])
      expect(paths).toContain(path);
    expect(paths.filter((path) => path.endsWith("Canvas.tsx") && !path.startsWith("/src/plots/"))).toEqual([]);
  });

  it("let the kit and the plots import neither app, and neither app the other", () => {
    const crossings = Object.entries(SOURCES).flatMap(([path, text]) => {
      const folder = Object.keys(MAY_NOT_IMPORT).find((one) => path.startsWith(one));
      if (!folder) return [];
      return importsOf(path, text)
        .filter((imported) => MAY_NOT_IMPORT[folder].some((forbidden) => imported.startsWith(forbidden)))
        .map((imported) => `${path} imports ${imported}`);
    });
    expect(crossings).toEqual([]);
  });

  it("style what the kit, the plots and components/ hold in their stylesheets, none in an app's alone", () => {
    const isApp = (path: string) => path.startsWith("/src/processing/") || path.startsWith("/src/modeling/");
    const shared = new Set(Object.entries(STYLES).flatMap(([path, css]) => (isApp(path) ? [] : [...stylesOf(css)])));
    const appOnly = new Set(
      Object.entries(STYLES).flatMap(([path, css]) => (isApp(path) ? [...stylesOf(css)].filter((one) => !shared.has(one)) : [])),
    );
    const found = Object.entries(SOURCES).flatMap(([path, text]) =>
      /^\/src\/(kit|plots|components)\//.test(path)
        ? [...classesOf(text)].filter((one) => appOnly.has(one)).map((one) => `${path} uses ${one}`)
        : [],
    );
    expect(found).toEqual([]);
  });
});

/** The classes a stylesheet's selectors name. */
function stylesOf(css: string): Set<string> {
  const selectors = css.replace(/\/\*[\s\S]*?\*\//g, "").replace(/\{[^{}]*\}/g, "{}");
  return new Set([...selectors.matchAll(/\.(-?[_a-zA-Z][\w-]*)/g)].map((match) => match[1]));
}

/** The classes a source file gives its elements: the words of every string in its className
 * attributes and props (className="a b", className={on ? "a" : undefined},
 * className={`a${on ? " b" : ""}`}, tabClassName: "a"). */
function classesOf(text: string): Set<string> {
  const found = new Set<string>();
  const add = (words: string) => {
    for (const word of words.split(/\s+/)) if (/^-?[_a-zA-Z][\w-]*$/.test(word)) found.add(word);
  };
  const addStrings = (code: string) => {
    for (const string of code.matchAll(/`([^`]*)`|"([^"]*)"|'([^']*)'/g)) {
      if (string[1] === undefined) add(string[2] ?? string[3]);
      // A template's text, and the strings in its ${…}.
      else string[1].split(/\$\{([^}]*)\}/).forEach((part, index) => (index % 2 ? addStrings(part) : add(part)));
    }
  };
  for (const match of text.matchAll(/[cC]lassName\s*[=:]\s*/g)) {
    const start = match.index + match[0].length;
    let end = start;
    if (text[start] === "{") {
      for (let depth = 0; end < text.length; end++) {
        if (text[end] === "{") depth++;
        else if (text[end] === "}" && --depth === 0) break;
      }
    } else if (`"'\``.includes(text[start])) end = text.indexOf(text[start], start + 1);
    else end = text.slice(start).search(/[,\n)}]/) + start;
    addStrings(text.slice(start, end + 1));
  }
  return found;
}
