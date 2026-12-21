import { existsSync, mkdirSync } from "node:fs";
import { type APIRequestContext, expect, type Locator, type Page, type Route, test } from "@playwright/test";
import { CURSORS, expectBare, expectColourBarsAbove, expectCursors, expectPlotHeads, hoverInView, pointerDrag } from "./plotTools";
import { API_URL } from "../playwright.config";

// Where a fraction (fx across, fz down) of the fitted section lies on the page: on its plot's
// frame.
async function at(page: Page, fx: number, fz: number) {
  const frame = (await page.getByRole("application").locator(".plot-frame").boundingBox())!;
  return { x: frame.x + fx * frame.width, y: frame.y + fz * frame.height };
}

async function click(page: Page, fx: number, fz: number) {
  const { x, y } = await at(page, fx, fz);
  await page.mouse.click(x, y);
}

/** Where the surface is at each x of the section's svg (px): the receivers' and the shots' markers stand
 * on it or under it, `tips` the point of each receiver's triangle and `stars` the middle of each shot's
 * star, each with the surface's height at its x; `points` the drawn surface's point count, none (the
 * section's top, a straight line) when no surface is drawn. */
const standing = (page: Page) =>
  page.evaluate(() => {
    const box = document.querySelector("svg[role=application]")!.getBoundingClientRect();
    const drawn = document.querySelector(".drawn-surface polyline.ink")?.getAttribute("points");
    const surface = drawn ? drawn.split(" ").map((point) => point.split(",").map(Number)) : null;
    const top = Number(document.querySelector(".section .surface")?.getAttribute("y1"));
    const depthAt = (x: number) => {
      if (!surface) return top;
      const after = surface.findIndex(([pointX]) => pointX >= x);
      if (after <= 0) return surface[Math.max(after, 0)][1];
      const [[x0, y0], [x1, y1]] = [surface[after - 1], surface[after]];
      return y0 + ((x - x0) * (y1 - y0)) / (x1 - x0);
    };
    const markers = (selector: string, reach: (marker: DOMRect) => number) =>
      [...document.querySelectorAll(selector)].map((marker) => {
        const found = marker.getBoundingClientRect();
        const x = found.x + found.width / 2 - box.x;
        return { reach: reach(found) - box.y, surface: depthAt(x) };
      });
    return {
      tips: markers(".section .receiver", (marker) => marker.bottom + 1),
      stars: markers(".section .shot", (marker) => marker.y + marker.height / 2),
      points: surface?.length ?? 0,
    };
  });

/** How many rows of the grid's picture are empty above its first held cell, in each column: the cells
 * above the surface (a held cell is opaque). */
const airRows = (page: Page) =>
  page.locator("canvas.picture").evaluate((canvas: HTMLCanvasElement) => {
    const { data } = canvas.getContext("2d")!.getImageData(0, 0, canvas.width, canvas.height);
    return Array.from({ length: canvas.width }, (_, column) => {
      let row = 0;
      while (row < canvas.height && data[(row * canvas.width + column) * 4 + 3] === 0) row++;
      return row;
    });
  });

/** The fraction of a gather's plot (inside PAC's margins: 84 px left, 16 right, 26 top, 46 bottom)
 * that holds ink. */
const inked = (canvas: Locator) =>
  canvas.evaluate((element: HTMLCanvasElement) => {
    const context = element.getContext("2d")!;
    const ratio = window.devicePixelRatio || 1;
    const [x0, y0] = [Math.ceil(88 * ratio), Math.ceil(30 * ratio)];
    const [x1, y1] = [element.width - Math.ceil(20 * ratio), element.height - Math.ceil(50 * ratio)];
    const pixels = context.getImageData(x0, y0, x1 - x0, y1 - y0).data;
    let held = 0;
    for (let i = 3; i < pixels.length; i += 4) if (pixels[i] > 0) held++;
    return held / ((x1 - x0) * (y1 - y0));
  });

/** The fraction of a canvas's pixels that are a curve's: opaque and blue (the series' colour, PAC's;
 * the band's shade is faint, the grid and the axes grey). */
const curved = (canvas: Locator) =>
  canvas.evaluate((element: HTMLCanvasElement) => {
    const pixels = element.getContext("2d")!.getImageData(0, 0, element.width, element.height).data;
    let blue = 0;
    for (let i = 0; i < pixels.length; i += 4)
      if (pixels[i + 3] > 200 && pixels[i + 2] > pixels[i] + 60 && pixels[i + 2] > pixels[i + 1] + 30) blue++;
    return blue / (element.width * element.height);
  });

/** Canvas read-backs as LibreWolf gives them, its guard against fingerprinting: noise in place
 * of what was painted. The true read kept (`trueRead`) for the test's own eyes. */
const readBacksAsNoise = (page: Page) =>
  page.addInitScript(() => {
    const trueRead = CanvasRenderingContext2D.prototype.getImageData;
    const [trueEncode, trueBlob] = [HTMLCanvasElement.prototype.toDataURL, HTMLCanvasElement.prototype.toBlob];
    const noise = (width: number, height: number) => {
      const canvas = document.createElement("canvas");
      [canvas.width, canvas.height] = [width, height];
      const image = new ImageData(Math.max(width, 1), Math.max(height, 1));
      for (let i = 0; i < image.data.length; i++) image.data[i] = Math.floor(Math.random() * 256);
      canvas.getContext("2d")!.putImageData(image, 0, 0);
      return canvas;
    };
    Object.assign(window, { trueRead });
    // Of the area read, its size alone.
    CanvasRenderingContext2D.prototype.getImageData = function (_left: number, _top: number, width: number, height: number) {
      return trueRead.call(noise(width, height).getContext("2d")!, 0, 0, width, height);
    };
    HTMLCanvasElement.prototype.toDataURL = function (...options: [string?, number?]) {
      return trueEncode.apply(noise(this.width, this.height), options);
    };
    HTMLCanvasElement.prototype.toBlob = function (callback: BlobCallback, ...options: [string?, number?]) {
      trueBlob.call(noise(this.width, this.height), callback, ...options);
    };
  });

/** The colour the screen shows at (x, y) px of the page, its channels (0–255), read from a
 * screenshot (with the true read where `readBacksAsNoise` replaced it). */
async function shownAt(page: Page, x: number, y: number): Promise<number[]> {
  const shot = await page.screenshot({ clip: { x: Math.round(x), y: Math.round(y), width: 1, height: 1 } });
  return page.evaluate(async (png) => {
    const image = new Image();
    image.src = `data:image/png;base64,${png}`;
    await image.decode();
    const canvas = document.createElement("canvas");
    [canvas.width, canvas.height] = [image.width, image.height];
    const context = canvas.getContext("2d")!;
    context.drawImage(image, 0, 0);
    const read =
      (window as unknown as { trueRead?: CanvasRenderingContext2D["getImageData"] }).trueRead ?? CanvasRenderingContext2D.prototype.getImageData;
    return Array.from(read.call(context, 0, 0, 1, 1).data.slice(0, 3));
  }, shot.toString("base64"));
}

/** Two colours alike: every channel within a step of 255 apart, as a screen rounds them. */
const SAME_COLOUR_STEPS = 2;
const channelsOf = (css: string) => css.match(/\d+(\.\d+)?/g)!.slice(0, 3).map(Number);
const apart = (one: number[], other: number[]) => Math.max(...one.map((channel, i) => Math.abs(channel - other[i])));

const tool = (page: Page, name: string) => page.getByRole("button", { name, exact: true }).click();

const tab = (page: Page, name: string) => page.getByRole("tab", { name: tabName(name) }).click();

/** The side panel's tab `name`, the Checks tab's sign said after it: its wheel while a Check runs, its
 * mark where a check fails or warns. */
const tabName = (name: string) => new RegExp(`^${name}( checking| a check (fails|warns))?$`);

/** The Checks tab's button. */
const checkButtonOf = (page: Page) => page.locator(".side-body").getByRole("button", { name: "Check", exact: true });

/** The Checks tab's rows, each a check found. */
const checkRows = (page: Page) => page.locator(".checks li");

/** The Checks tab's row of check `name`. */
const checkRow = (page: Page, name: string) =>
  checkRows(page).filter({ has: page.locator("strong", { hasText: new RegExp(`^${name}$`) }) });

/** The out-of-date note over a Check's results. */
const OUT_OF_DATE = "These results are out of date: the drawing or the cores changed. Check again.";

/** The Check of drawing `name` answered by `found` (its ProfileCheck) without the server: its job
 * accepted running, then ended once followed. */
async function stubCheck(page: Page, name: string, found: unknown) {
  const job = { id: "check-stub", kind: "check", target: name, stopping: false, completed: 4, total: 4, elapsed_s: 1, error: null, errors: [] };
  await page.route("**/jobs/check", (route) => route.fulfill({ json: { ...job, state: "running", completed: 0 } }));
  await page.route("**/jobs/check-stub", (route) => route.fulfill({ json: { ...job, state: "succeeded", profile_check: found } }));
}

/** The panel's part titled `title`. */
const part = (page: Page, title: string | RegExp) =>
  page.locator(".group", { has: page.getByRole("heading", { name: title, exact: typeof title === "string" }) });

/** What the server refuses with no field of its own, atop the open tab. */
const tabRefusals = (page: Page) => page.locator(".side-body .inspector > .refusals");

/** Nothing the server refuses: no reason on the panel, nothing to fix on the run bar. */
async function expectNothingRefused(page: Page) {
  await expect(page.locator(".modeling .refusals")).toHaveCount(0);
  await expect(page.locator(".run-issue.wrong")).toHaveCount(0);
}

/** `asked`, the page's question, under its toolbar and above the editor, as Processing asks: its
 * title on one line, its buttons at its right; the section (`plot`) as large as `before`. */
async function expectAskedOnThePage(page: Page, asked: Locator, plot: Locator, before: { width: number; height: number }) {
  const box = async (locator: Locator) => (await locator.boundingBox())!;
  const [toolbar, question, editor, now] = [
    await box(page.locator(".page-toolbar")),
    await box(asked),
    await box(page.locator(".modeling-editor")),
    await box(plot),
  ];
  expect(question.y).toBeGreaterThanOrEqual(toolbar.y + toolbar.height);
  expect(question.y + question.height).toBeLessThanOrEqual(editor.y);
  expect([now.width, now.height]).toEqual([before.width, before.height]);
  const [title, action] = [await box(asked.locator(".callout-title")), await box(asked.locator(".callout-action"))];
  expect(title.height).toBeLessThanOrEqual(24);
  expect(action.x).toBeGreaterThan(title.x + title.width);
}

/** The profile file (every setting, as JSON), opened. */
async function profileFile(page: Page) {
  const file = page.getByLabel("The profile file", { exact: true });
  if (!(await file.isVisible())) await page.getByText("The profile file, every setting").click();
  return file;
}

/** The Ground panel's lists, the top one first: the layers with the interfaces between them, and
 * the shapes. */
const layersOf = (page: Page) => page.getByLabel("Layers, the top one first");
const shapesOf = (page: Page) => page.getByLabel("Shapes, the top one first");

/** A drawing begun blank under `name`, from the page as a fresh tab opens it: its half-space
 * alone, no receiver nor shot. */
async function beginDrawing(page: Page, name: string) {
  await page.goto("/modeling/drawing");
  await page.getByLabel("Name", { exact: true }).fill(name);
  await page.getByRole("button", { name: "Begin the drawing" }).click();
  await expect(layersOf(page).getByRole("listitem")).toHaveCount(1);
}

/** The profile placed from the Profile tab: `count` receivers in a row from `firstM`, `spacingM` apart,
 * and the shots by the rule (an end shot a spacing past each end). */
async function placeProfile(page: Page, firstM: number, spacingM: number, count: number) {
  await tab(page, "Profile");
  const receivers = part(page, /^Receivers, /);
  await receivers.getByRole("spinbutton", { name: "First at x" }).fill(String(firstM));
  await receivers.getByRole("spinbutton", { name: "Spacing" }).fill(String(spacingM));
  await receivers.getByRole("spinbutton", { name: "Count" }).fill(String(count));
  await receivers.getByRole("button", { name: "Place the row" }).click();
  await expect(page.locator(".section .receiver")).toHaveCount(count);
  await part(page, /^Shots, /).getByRole("button", { name: "By rule", exact: true }).click();
  await expect(page.locator(".section .shot")).toHaveCount(2);
}

test("a record shorter than a sample, a band upside down: their fields say so in plain words, once, nothing sent", async ({ page, request }) => {
  await beginDrawing(page, "pairs");
  await tab(page, "Profile");
  const records = part(page, /^Records/);
  const source = part(page, /^Source/);
  // Each pair's fields bounded by each other, as sigpipe's checks: the field left says it.
  await records.getByLabel("Sampled at", { exact: true }).fill("1");
  await records.getByLabel("Sampled at", { exact: true }).press("Tab");
  await records.getByLabel("Length", { exact: true }).fill("0.4");
  await records.getByLabel("Length", { exact: true }).press("Tab");
  await expect(records.getByLabel("Length", { exact: true })).toHaveAttribute("aria-invalid", "true");
  await source.getByLabel("Function").selectOption("band");
  await source.getByLabel("To", { exact: true }).fill("80");
  await source.getByLabel("To", { exact: true }).press("Tab");
  await source.getByLabel("From", { exact: true }).fill("100");
  await source.getByLabel("From", { exact: true }).press("Tab");
  await expect(source.getByLabel("From", { exact: true })).toHaveAttribute("aria-invalid", "true");
  // Nothing refused in code's names (nothing was sent), the bar counting the two.
  await expect(page.getByRole("alert")).toHaveCount(2);
  await expect(page.getByRole("alert").filter({ hasText: /duration_s|min_frequency_hz|max_frequency_hz/ })).toHaveCount(0);
  await expect(page.locator(".run-bar")).toContainText("2 values to fix");
  // Its drawing erased: the page's next tests begin from none.
  expect((await request.delete(`${API_URL}/modeling/drawings/pairs`)).ok()).toBe(true);
});

test("a source whose spectrum reaches past the records' Nyquist: a caution on its top frequency", async ({ page, request }) => {
  await beginDrawing(page, "nyquist");
  await tab(page, "Profile");
  const records = part(page, /^Records/);
  const source = part(page, /^Source/);
  await records.getByLabel("Sampled at", { exact: true }).fill("1000");
  await records.getByLabel("Sampled at", { exact: true }).press("Tab");
  await source.getByLabel("Function").selectOption("band");
  // The band begun as the server begins it, drawn, before its top is typed.
  await expect(source.getByRole("figure", { name: /^Band / })).toBeVisible();
  const to = source.getByLabel("To", { exact: true });
  const sign = source.locator(".field").filter({ has: page.getByLabel("To", { exact: true }) }).getByRole("img", { name: "Warning" });
  await to.fill("800");
  await to.press("Tab");
  await expect(sign).toHaveAttribute("data-tip", "Past the records' Nyquist (500 Hz)");
  await to.fill("80");
  await to.press("Tab");
  await expect(sign).toHaveCount(0);
  // Its drawing erased: the page's next tests begin from none.
  expect((await request.delete(`${API_URL}/modeling/drawings/nyquist`)).ok()).toBe(true);
});

test("a drawing's name no folder can take: refused on the page in plain words, not by the browser", async ({ page }) => {
  await page.goto("/modeling/drawing");
  const failed = page.getByRole("alert").filter({ hasText: "The drawing was not begun" });
  for (const [name, said] of [
    [".hidden", "A name has no slash and does not begin with a dot."],
    ["a/b", "A name has no slash and does not begin with a dot."],
  ]) {
    await page.getByLabel("Name", { exact: true }).fill(name);
    await page.getByRole("button", { name: "Begin the drawing" }).click();
    await expect(failed).toContainText(said);
  }
  // No name: nothing to begin.
  await page.getByLabel("Name", { exact: true }).fill("");
  await expect(page.getByRole("button", { name: "Begin the drawing" })).toBeDisabled();
});

test("a drawing's name too long for a folder: refused in plain words, nothing begun", async ({ page }) => {
  await page.goto("/modeling/drawing");
  await page.getByLabel("Name", { exact: true }).fill("x".repeat(300));
  await page.getByRole("button", { name: "Begin the drawing" }).click();
  const failed = page.getByRole("alert").filter({ hasText: "The drawing was not begun" });
  await expect(failed).toContainText("A name has 100 characters at most; this one has 300.");
  await expect(failed).not.toContainText("Errno");
  await expect(failed).not.toContainText("name:");
});

test("Vp at or under Vs·√2: refused in its field with its limit, nothing sent; Poisson's ratio only where it has one", async ({ page, request }) => {
  await beginDrawing(page, "vpvs");
  const layers = layersOf(page);
  const vs = layers.getByLabel("Vs", { exact: true });
  const vp = layers.getByLabel("Vp", { exact: true });
  await vs.fill("150");
  await vs.press("Tab");
  await vp.fill("100");
  await vp.press("Tab");
  // The field says its limit, Vs·√2; the server asked nothing (no refusal under the layer).
  await expect(vp).toHaveAttribute("aria-invalid", "true");
  await expect(vp).toHaveAttribute("data-tip", "> 212.2 m/s");
  await expect(page.getByRole("alert").filter({ hasText: "√2" })).toHaveCount(0);
  // Vs's own limit mirrors it: under Vp/√2.
  await vp.fill("300");
  await vp.press("Tab");
  await expect(vp).not.toHaveAttribute("aria-invalid", "true");
  await expect(vs).toHaveAttribute("data-tip", /^Shear wave velocity\nVp\/Vs 2\.00, Poisson's ratio 0\.33\n> 0 m\/s\n< 212\.1 m\/s$/);
  await vs.fill("250");
  await vs.press("Tab");
  await expect(vs).toHaveAttribute("aria-invalid", "true");
  // Its drawing erased: the page's next tests begin from none.
  expect((await request.delete(`${API_URL}/modeling/drawings/vpvs`)).ok()).toBe(true);
});

test("a drawing with no profile modeled asks the server for none: no answer is a 404, opened or reloaded", async ({ page, request }) => {
  const missing: string[] = [];
  page.on("response", (response) => {
    if (response.status() === 404) missing.push(new URL(response.url()).pathname);
  });

  await beginDrawing(page, "unmodeled");
  await page.reload();
  await expect(layersOf(page).getByRole("listitem")).toHaveCount(1);
  await page.waitForLoadState("networkidle");

  expect(missing).toEqual([]);
  await request.delete(`${API_URL}/modeling/drawings/unmodeled`);
});

test("a doubtful value on the Drawing page gets a caution sign, its reason its hover; a usual one none", async ({ page, request }) => {
  await beginDrawing(page, "doubtful");
  // A field by its label (`within` its row, else the page), its sign in its box (a field, or a
  // layer's compact value), the sign's words its hover (data-tip).
  const cautioned = async (label: string, cases: [string, string][], within: Locator | Page = page) => {
    const field = within.getByLabel(label, { exact: true });
    const sign = page.locator(".field, label.value").filter({ has: page.getByLabel(label, { exact: true }) }).getByRole("img", { name: "Warning" });
    const usual = await field.inputValue();
    await expect(sign).toHaveCount(0);
    for (const [doubtful, said] of cases) {
      await field.fill(doubtful);
      await field.press("Tab");
      await expect(sign).toHaveAttribute("data-tip", said);
    }
    await field.fill(usual);
    await field.press("Tab");
    await expect(sign).toHaveCount(0);
  };
  const layers = layersOf(page);
  await cautioned("The model's depth", [["1000000", "Deeper than the model is wide"]]);
  await cautioned("Density", [["50000", "Denser than common rocks"], ["100", "Lighter than water"]], layers);
  await cautioned("Q", [["0.5", "Below 2, waves fade within two wavelengths"], ["1000000000", "As good as elastic, and slower: leave it empty"]]);
  await layers.getByLabel("What it is made of").selectOption("soil");
  await layers.getByLabel("Soil type").selectOption("clay");
  await cautioned("N", [["100", "Above 12, more than equal spheres can touch"]], layers);
  // A compact value's sign at its box's corner, shown.
  await layers.getByLabel("N", { exact: true }).fill("100");
  await layers.getByLabel("N", { exact: true }).press("Tab");
  await expect(layers.getByRole("img", { name: "Warning" })).toHaveCount(1);
  await layers.screenshot({ path: test.info().outputPath("caution-compact.png") });

  await tab(page, "Profile");
  await cautioned("Sampled at", [["10000000", "Above 20 kHz, long runs and big records"]]);
  await tab(page, "SPECFEM2D");
  await cautioned("Points per wavelength", [["0.5", "Under 5, not validated"], ["100", "Above 20, long to run"]]);
  await cautioned("Time step", [["10", "Over a sample: refused or cut to one"]]);
  await cautioned("Thickness", [["2", "Under 4, not validated"], ["1000", "Above 20, long to run"]]);
  // Its drawing erased: the page's next tests begin from none.
  expect((await request.delete(`${API_URL}/modeling/drawings/doubtful`)).ok()).toBe(true);
});

test("a row of receivers reaching past the model's side: refused on the Profile tab, where it is placed; within, nothing refused", async ({
  page,
  request,
}) => {
  await beginDrawing(page, "past");
  await tab(page, "Profile");
  const receivers = part(page, /^Receivers, /);
  // The blank model spans 0 to 100 m: 20 receivers from 90 m, 9 of them past its right side.
  await receivers.getByRole("spinbutton", { name: "First at x" }).fill("90");
  await receivers.getByRole("spinbutton", { name: "Spacing" }).fill("1");
  await receivers.getByRole("spinbutton", { name: "Count" }).fill("20");
  await receivers.getByRole("button", { name: "Place the row" }).click();
  await expect(tabRefusals(page)).toHaveText(
    "9 receivers stand past the model's side. Keep the receivers within x = 0 to 100 m, or widen the model.",
  );

  await receivers.getByRole("spinbutton", { name: "First at x" }).fill("80");
  await receivers.getByRole("button", { name: "Place the row" }).click();
  await part(page, /^Shots, /).getByRole("button", { name: "By rule", exact: true }).click();
  await expectNothingRefused(page);
  expect((await request.delete(`${API_URL}/modeling/drawings/past`)).ok()).toBe(true);
});

test("a field reached by the keyboard says what it means and its bounds, as a hover does", async ({ page, request }) => {
  await beginDrawing(page, "keyboard");
  await tab(page, "Profile");
  const receivers = part(page, /^Receivers, /);
  await receivers.getByRole("spinbutton", { name: "First at x" }).click();
  await page.keyboard.press("Tab");
  await expect(receivers.getByRole("spinbutton", { name: "Spacing" })).toBeFocused();
  await expect(page.getByText("Distance between two receivers")).toBeVisible();
  // Left, it says nothing.
  await page.keyboard.press("Tab");
  await expect(page.getByText("Distance between two receivers")).toHaveCount(0);
  // Its drawing erased: the page's next tests begin from none.
  expect((await request.delete(`${API_URL}/modeling/drawings/keyboard`)).ok()).toBe(true);
});

// The two records of a modeled profile as PAC's gather route gives them: a pulse crossing 25 receivers a
// metre apart at 200 m/s, from a shot beyond each end, each trace scaled to its own peak, or all
// to the gather's (`global`: the pulse weaker away from its shot).
const RECORDS = ["1.mseed", "2.mseed"];
const SHOT_POSITIONS_M = [-2, 26];
const RECEIVER_POSITIONS_M = Array.from({ length: 25 }, (_, i) => i);
const TIME_STEP_S = 0.0025;

function gatherOf(index: number, global: boolean) {
  const traces = RECEIVER_POSITIONS_M.map((positionM) => {
    const offsetM = Math.abs(positionM - SHOT_POSITIONS_M[index]);
    const arrivalS = 0.05 + offsetM / 200;
    const scale = global ? 1 / (1 + offsetM / 4) : 1;
    return Array.from({ length: 200 }, (_, i) => {
      const phase = (Math.PI * 30 * (i * TIME_STEP_S - arrivalS)) ** 2;
      return scale * (1 - 2 * phase) * Math.exp(-phase);
    });
  });
  const peak = Math.max(...traces.map((trace) => Math.max(...trace.map(Math.abs))));
  return {
    positions_m: RECEIVER_POSITIONS_M,
    source_position_m: SHOT_POSITIONS_M[index],
    time_step_s: TIME_STEP_S,
    traces: traces.map((trace) => trace.map((value) => value / peak)),
    excluded: [],
  };
}

// Each trace's spectrum, a band about 30 Hz.
const SPECTRA = {
  frequencies_hz: Array.from({ length: 100 }, (_, i) => i * 2),
  amplitudes: RECEIVER_POSITIONS_M.map(() =>
    Array.from({ length: 100 }, (_, i) => Math.exp(-(((i * 2 - 30) / 12) ** 2))),
  ),
};

// SPECFEM2D is a stand-in here, found and never run: the job modeling the profile of the drawing
// `drawing` answered, done at once, and its modeled profile's records as PAC reads a profile's, the
// page's own flow (its job followed, its records listed, drawn and stepped through, the profile opened
// on the Active page) as it is. Until the job is posted, no profile has its name.
async function answerTheProfile(page: Page, drawing: string) {
  const job = { id: "e2e", kind: "modeling", target: drawing, stopping: false, error: null, errors: [] };
  let modeled = false;
  await page.route("**/jobs/modeling", (route) => {
    modeled = true;
    return route.fulfill({ status: 202, json: { ...job, state: "running", completed: 0, total: 2, elapsed_s: null } });
  });
  await page.route("**/jobs/e2e", (route) =>
    route.fulfill({ json: { ...job, state: "succeeded", completed: 2, total: 2, elapsed_s: 1.5 } }),
  );
  const profile = (route: Route, answer: () => unknown) =>
    modeled
      ? route.fulfill({ json: answer() })
      : route.fulfill({ status: 404, json: { detail: `No profile named ${drawing}` } });
  await page.route(`**/profiles/${drawing}`, (route) =>
    profile(route, () => ({
      name: drawing,
      kind: "active",
      records: RECORDS.map((name, i) => ({
        name,
        trace_count: RECEIVER_POSITIONS_M.length,
        sampling_frequency_hz: 400,
        duration_s: 0.5,
        source: { x_m: SHOT_POSITIONS_M[i], y_m: 0, z_m: 0 },
        trigger_time_s: 0,
      })),
      receivers: RECEIVER_POSITIONS_M.map((xM) => ({ x_m: xM, y_m: 0, z_m: 0 })),
      trace_indices: RECEIVER_POSITIONS_M.map((_, i) => i),
    })),
  );
  await page.route("**/profiles", (route) => route.fulfill({ json: modeled ? [{ name: drawing, record_kind: "synthetic" }] : [] }));
  // A record's route: /profiles/{profile}/records/{record}/gather or /spectra.
  const record = (route: Route) => RECORDS.indexOf(decodeURIComponent(new URL(route.request().url()).pathname.split("/").at(-2)!));
  await page.route(
    (url) => url.pathname.startsWith(`/profiles/${drawing}/records/`) && url.pathname.endsWith("/gather"),
    (route) =>
      profile(route, () => gatherOf(record(route), new URL(route.request().url()).searchParams.get("norm") === "global")),
  );
  await page.route(
    (url) => url.pathname.startsWith(`/profiles/${drawing}/records/`) && url.pathname.endsWith("/spectra"),
    (route) => profile(route, () => SPECTRA),
  );
}

test("a ground drawn, receivers placed, its profile modeled and opened on the Active page", async ({ page }) => {
  await answerTheProfile(page, "e2e");
  await page.goto("/modeling/drawing");
  await expect(page.getByText("No drawings yet. Begin one here.")).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("start.png") });
  await page.getByLabel("Name", { exact: true }).fill("e2e");
  await page.getByRole("button", { name: "Begin the drawing" }).click();
  const layers = layersOf(page);
  const shapes = shapesOf(page);
  // Blank: the half-space alone, never removed (nothing removes it), no receiver nor shot, the
  // profile waiting for them; Save in the page's head, left of the bin.
  await expect(layers.getByRole("listitem")).toHaveCount(1);
  await expect(layers.getByLabel("The half-space's name")).toHaveValue("half-space");
  await expect(layers.getByRole("button", { name: /^Remove/ })).toHaveCount(0);
  await expect(page.locator(".section .receiver")).toHaveCount(0);
  await expect(page.locator(".section .shot")).toHaveCount(0);
  await expect(page.getByText("Needs two receivers and a shot")).toBeVisible();
  const saveBox = (await page.getByRole("button", { name: "Save", exact: true }).boundingBox())!;
  const binBox = (await page.getByRole("button", { name: "Erase e2e", exact: true }).boundingBox())!;
  expect(saveBox.x + saveBox.width).toBeLessThanOrEqual(binBox.x);
  // The tool rail scrolls not sideways.
  const rail = page.getByRole("toolbar", { name: "Tools" });
  expect(await rail.evaluate((nav) => nav.scrollWidth <= nav.clientWidth)).toBe(true);

  // A tool's tip opens beside the tool rail, off the drawing.
  const interfaceTool = rail.getByRole("button", { name: "Interface" });
  await interfaceTool.hover();
  const tipBox = await page.getByRole("tooltip").boundingBox();
  const toolBox = await interfaceTool.boundingBox();
  expect(tipBox && toolBox && tipBox.x >= toolBox.x + toolBox.width).toBe(true);

  // A smooth interface across, dipping, ended with Enter: it splits the half-space, a layer over
  // it; its row between the two.
  await tool(page, "Interface");
  await click(page, 0.02, 0.3);
  await click(page, 0.5, 0.45);
  await click(page, 0.98, 0.35);
  await page.keyboard.press("Enter");
  await expect(layers.getByRole("listitem")).toHaveCount(3);
  const interfaceRow = layers.locator("li.interface-row");
  await expect(interfaceRow).toContainText("Interface 1");
  await expect(interfaceRow.getByLabel("Smooth")).toBeChecked();
  await expect(layers.locator("li.part").first().getByRole("textbox")).toHaveValue("layer");
  // Of the half-space's material, the layer hides the interface under it (one material either
  // side): slower, it shows it.
  const seen = page.locator(".section g.interface:not(.whole)");
  await expect(seen).toHaveCount(0);
  const layerVs = layers.getByRole("spinbutton", { name: "Vs", exact: true }).first();
  await layerVs.fill("300");
  await layerVs.press("Enter");
  await expect(seen).toHaveCount(1);

  // ✂ splits the layer at its middle where it is thickest: an interface over the drawn one, the
  // lower half named after the layer; that interface's ✕ merges the two back.
  await layers.getByRole("button", { name: "Split layer", exact: true }).click();
  await expect(layers.getByRole("listitem")).toHaveCount(5);
  await expect(layers.locator("li.part").nth(1).getByRole("textbox")).toHaveValue("layer 2");
  // The new interface between the halves, of one material, hidden.
  await expect(layers.locator("li.interface-row")).toHaveCount(2);
  await expect(seen).toHaveCount(1);
  await layers.getByRole("button", { name: "Remove interface 1", exact: true }).click();
  await expect(layers.getByRole("listitem")).toHaveCount(3);
  await expect(layers.locator("li.interface-row")).toHaveCount(1);
  await expect(seen).toHaveCount(1);

  // A drag on a layer not selected pans the view (zoomed in: the whole section is held in place),
  // the layer selected, its row marked.
  await tool(page, "Select and move");
  const picture = page.locator("foreignObject:has(canvas.picture)");
  const from = await at(page, 0.3, 0.9);
  await page.mouse.move(from.x, from.y);
  await page.mouse.wheel(0, -400);
  await expect(page.getByRole("button", { name: "Reset zoom" })).toBeVisible();
  const before = await picture.getAttribute("x");
  await page.mouse.down();
  await page.mouse.move(from.x + 40, from.y + 30, { steps: 4 });
  await page.mouse.up();
  expect(await picture.getAttribute("x")).not.toBe(before);
  await expect(layers.locator("li.part.chosen").getByRole("textbox")).toHaveValue("half-space");
  await page.keyboard.press("f");

  // A circle over the interface, dragged from its centre to its edge 7.5 m away (of the section's
  // 100 m), made slower than the ground around it: it hides the interface there, drawn in two
  // pieces either side of it.
  await tool(page, "Circle");
  const centre = await at(page, 0.5, 0.45);
  const edge = await at(page, 0.575, 0.45);
  await page.mouse.move(centre.x, centre.y);
  await page.mouse.down();
  await page.mouse.move(edge.x, edge.y, { steps: 4 });
  await page.mouse.up();
  await expect(shapes.getByRole("listitem")).toHaveCount(1);
  await expect(seen).toHaveCount(3);
  const vs = shapes.getByLabel("Vs", { exact: true });
  await vs.fill("150");
  await vs.press("Enter");
  const vp = shapes.getByLabel("Vp", { exact: true });
  await vp.fill("400");
  await vp.press("Enter");
  await expect(vs).toHaveValue("150");
  await expect(vp).toHaveAttribute("data-tip", /Vp\/Vs 2\.67, Poisson's ratio 0\.42/);
  await page.screenshot({ path: test.info().outputPath("ground.png") });

  // The receivers placed as a row, the shots by the rule: an end shot a spacing past each end.
  await placeProfile(page, 26, 2, 24);
  const shotsAt = () => page.locator(".section .shot").evaluateAll((stars) => stars.map((star) => star.getBoundingClientRect().x));
  const receiversAt = () =>
    page.locator(".section .receiver").evaluateAll((paths) => paths.map((path) => path.getBoundingClientRect().x));
  const [[firstShot, lastShot], placed] = [await shotsAt(), await receiversAt()];
  expect(firstShot).toBeLessThan(placed[0]);
  expect(lastShot).toBeGreaterThan(placed[placed.length - 1]);

  // One receiver more, half-way between the middle two, the view zoomed in about them on the
  // surface first (fitted, they stand a few pixels apart: a click there picks one), then fitted
  // again.
  await tool(page, "Receivers");
  const receivers = page.locator(".section .receiver");
  const middles = () =>
    receivers.evaluateAll((paths) =>
      paths.map((path) => path.getBoundingClientRect().x + path.getBoundingClientRect().width / 2),
    );
  const { y: surface } = await at(page, 0, 0);
  const fitted = await middles();
  await page.mouse.move((fitted[11] + fitted[12]) / 2, surface);
  await page.mouse.wheel(0, -600);
  await page.mouse.wheel(0, -600);
  await expect
    .poll(async () => {
      const zoomed = await middles();
      return zoomed[12] - zoomed[11];
    })
    .toBeGreaterThan(24);
  const xs = await middles();
  await page.mouse.click((xs[11] + xs[12]) / 2, surface - 9);
  await expect(receivers).toHaveCount(25);
  await page.keyboard.press("Control+z");
  await expect(receivers).toHaveCount(24);
  await page.keyboard.press("Control+Shift+z");
  await expect(receivers).toHaveCount(25);
  await expect(page.getByText("Unsaved changes")).toBeVisible();
  await expectNothingRefused(page);
  await page.keyboard.press("f");
  await page.screenshot({ path: test.info().outputPath("drawn.png") });

  // The chosen shot's mesh drawn (M), a moment after: thin lines, its C-PML's apart; drawn no more
  // with M again.
  await page.keyboard.press("m");
  await expect(page.getByRole("button", { name: "Show the mesh" })).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".mesh-lines path.plain")).toHaveAttribute("d", /^M/, { timeout: 60_000 });
  await expect(page.locator(".mesh-lines path.absorbing")).toHaveAttribute("d", /^M/);
  await expect(page.locator(".mesh-status")).toHaveCount(0);
  await page.locator(".section-card").screenshot({ path: test.info().outputPath("mesh.png") });
  await page.keyboard.press("m");
  await expect(page.locator(".mesh-lines")).toHaveCount(0);

  // Saved from the page's head and opened again: the drawing as saved, once the server answered
  // (its answer, not a few seconds, on a busy runner).
  const saved = page.waitForResponse((answer) => answer.request().method() === "POST" && answer.url().endsWith("/save"));
  await page.getByRole("button", { name: "Save", exact: true }).click();
  expect((await saved).status()).toBe(204);
  await expect(page.getByText("Saved", { exact: true })).toBeVisible();
  await page.reload();
  await expect(layersOf(page).getByRole("listitem")).toHaveCount(3);
  await expect(shapesOf(page).getByLabel("Vs", { exact: true })).toHaveValue("150");
  await expect(page.locator(".section .receiver")).toHaveCount(25);
  await expect(page.locator(".section .shot")).toHaveCount(2);

  // A shot every 6 receivers too, between the end shots: a run each.
  await tab(page, "Profile");
  const every = part(page, /^Shots, /).getByRole("spinbutton", { name: "A shot every" });
  await every.fill("6");
  await every.press("Enter");
  await expect.poll(() => page.locator(".section .shot").count()).toBeGreaterThan(2);
  const runCount = await page.locator(".section .shot").count();
  await expect(await profileFile(page)).toHaveValue(/"every": 6,/);

  // Its runs meshed and checked, and its modeling timed on the cores chosen, by the Checks tab's Check
  // (none in the run bar): every check named, those that fail first, then those that warn, then
  // those that hold; the shots checked counted, the time and how the runs share the cores.
  const bar = page.locator(".run-bar");
  await expect(bar.getByRole("button", { name: "Check", exact: true })).toHaveCount(0);
  await tab(page, "Checks");
  await expect(page.getByText("Checks each shot's mesh and estimates how long modeling takes on the cores below.")).toBeVisible();
  const checkButton = checkButtonOf(page);
  const started = page.waitForResponse((answer) => answer.request().method() === "POST" && answer.url().endsWith("/jobs/check"));
  await checkButton.click();
  expect((await started).ok()).toBe(true);
  const checks = checkRows(page);
  await expect(checks).toHaveCount(6, { timeout: 60_000 });
  expect((await checks.locator("strong").allInnerTexts()).sort()).toEqual(
    ["Edges", "Element shapes", "Ground", "Mesh resolution", "Time step", "Time to model"],
  );
  const ranks = await checks.evaluateAll((rows) =>
    rows.map((row) => ["fails", "warns", "holds"].findIndex((verdict) => row.classList.contains(verdict))),
  );
  expect(ranks.every((rank) => rank >= 0)).toBe(true);
  expect(ranks).toEqual([...ranks].sort((one, other) => one - other));
  await expect(checkRow(page, "Ground")).toHaveClass(/holds/);
  await expect(page.getByText(`${runCount} shots checked`)).toBeVisible();
  await expect(checkRow(page, "Time to model")).toContainText(/About \d/);
  await expect(checkRow(page, "Time to model").locator(".check-details")).toContainText(/Meshing took \d/);
  await expect(checkButton).toBeEnabled();
  // On other cores, dimmed under the out-of-date note; on the cores checked, current again.
  const cores = bar.locator(".workers input");
  const checkedCores = await cores.inputValue();
  await cores.fill(checkedCores === "1" ? "2" : "1");
  await cores.press("Enter");
  const outOfDate = page.getByText(OUT_OF_DATE);
  await expect(outOfDate).toBeVisible();
  await expect(page.locator(".checks-found")).toHaveClass(/out-of-date/);
  await cores.fill(checkedCores);
  await cores.press("Enter");
  await expect(outOfDate).toHaveCount(0);
  await expect(page.locator(".checks-found")).not.toHaveClass(/out-of-date/);
  await checks.last().scrollIntoViewIfNeeded();
  await page.screenshot({ path: test.info().outputPath("checks.png") });
  // In rows, the circle is refused, its reason in the tab and nothing over the drawing; free-form
  // again, the refusal gone with the edit (it was the drawing's as checked).
  await tab(page, "SPECFEM2D");
  await page.getByRole("button", { name: "In rows" }).click();
  await tab(page, "Checks");
  const refused = page.waitForResponse((answer) => answer.request().method() === "POST" && answer.url().endsWith("/jobs/check"));
  await checkButton.click();
  expect((await refused).status()).toBe(422);
  const failure = page.locator(".callout.error", { hasText: "Could not check the drawing" });
  await expect(failure).toContainText("Set Meshing to Free-form");
  await expect(checks).toHaveCount(0);
  await expect(page.locator(".section-card .callout")).toHaveCount(0);
  await tab(page, "SPECFEM2D");
  await page.getByRole("button", { name: "Free-form" }).click();
  await tab(page, "Checks");
  await expect(failure).toHaveCount(0);

  // The profile modeled by a PAC job, the drawing saved with it: the job followed in the run bar, then
  // the modeled profile's records.
  await page.getByRole("button", { name: "Model", exact: true }).click();
  await expect(page.getByText("Saved", { exact: true })).toBeVisible();
  await expect(page.getByText(/2\/2 SPECFEM2D runs modeled/)).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole("link", { name: "Open in Visualization" })).toHaveAttribute(
    "href",
    "/modeling/visualization?profile=e2e",
  );
  // The run bar grown by what the job did (two lines), the page at its top in a window tall
  // enough: the drawing still down to it, 16 px above it (its height measured, not assumed).
  const viewport = page.viewportSize()!;
  await page.setViewportSize({ width: viewport.width, height: 1_000 });
  const margin = (await page.locator(".page").first().boundingBox())!;
  await page.mouse.move(margin.x + 20, 500);
  await page.mouse.wheel(0, -5_000);
  await expect.poll(() => page.evaluate(() => window.scrollY)).toBe(0);
  // Measured once the page has taken the bar's height (its observer's, at the next frame).
  await expect(async () => {
    const [cardBox, barBox] = [(await page.locator(".section-card").boundingBox())!, (await page.locator(".run-bar").boundingBox())!];
    expect(barBox.height).toBeGreaterThan(90);
    expect(barBox.y - (cardBox.y + cardBox.height)).toBeCloseTo(16, 0);
  }).toPass();
  await page.setViewportSize(viewport);
  // Its records under the profile from above, as every profile's: the record's traces the canvas
  // after the profile's.
  const records = page.getByLabel("The modeled profile's records");
  await expect(records.getByRole("application", { name: "The profile from above" })).toBeVisible({ timeout: 30_000 });
  const gather = records.locator("canvas").nth(1);
  await expect(gather).toBeVisible({ timeout: 30_000 });
  await expect.poll(() => inked(gather)).toBeGreaterThan(0.01);
  const drawn = () => gather.evaluate((canvas: HTMLCanvasElement) => canvas.toDataURL());
  // Ctrl and the wheel scale the traces; Global scales them all to the gather's peak; the next
  // record is another shot's.
  let shown = await drawn();
  // Scrolled down to with the wheel, from the run bar, as one would: the wheel lets go of the
  // button PAC held in place since it was pressed (stayPut), which would scroll the page back.
  await page.mouse.wheel(0, 400);
  await gather.scrollIntoViewIfNeeded();
  const plot = (await gather.boundingBox())!;
  await page.mouse.move(plot.x + plot.width / 2, plot.y + plot.height / 2);
  await page.keyboard.down("Control");
  await page.mouse.wheel(0, -300);
  await page.keyboard.up("Control");
  await expect(records.getByRole("button", { name: "Reset scale" })).toBeVisible();
  await expect.poll(drawn).not.toBe(shown);
  shown = await drawn();
  await records.getByRole("button", { name: "Global", exact: true }).click();
  await expect.poll(drawn).not.toBe(shown);
  shown = await drawn();
  // The profile from above in its own card, the shot's in its own under it, titled as a run's record
  // card: its name and where its shot stands.
  await expect(records.locator(".card.viz-stage").getByRole("application", { name: "The profile from above" })).toBeVisible();
  const record = records.locator(".viz-unit-title strong");
  await expect(record).toHaveText(/^1\.mseed · shot at -?[\d.]+ m$/);
  await records.getByRole("button", { name: "Next", exact: true }).click();
  await expect(record).toHaveText(/^2\.mseed · shot at -?[\d.]+ m$/);
  await expect.poll(drawn).not.toBe(shown);
  await page.screenshot({ path: test.info().outputPath("gathers.png") });
  await records.screenshot({ path: test.info().outputPath("modeled-profile.png") });
  await tab(page, "Profile");
  await expect(page.getByText("Receivers, 25")).toBeVisible();

  // The same on a phone: the tools along the top, the panel under the section.
  await page.setViewportSize({ width: 390, height: 844 });
  await page.waitForTimeout(400); // the canvases redraw at their new size
  await page.screenshot({ path: test.info().outputPath("narrow.png"), fullPage: true });
  await page.setViewportSize({ width: 1_440, height: 900 });

  // The modeled profile a synthetic profile, opened on the Active page: Processing's, the profile
  // marked synthetic in its picker.
  await page.getByRole("link", { name: "Open on the Active page" }).click();
  await expect(page).toHaveURL(/\/processing\/active\?profile=e2e$/);
  await expect(page.getByRole("group", { name: "App" }).getByRole("button", { name: "Processing" })).toHaveAttribute(
    "aria-pressed",
    "true",
  );
  const profile = page.getByRole("combobox", { name: "Profile", exact: true });
  await expect(profile).toHaveValue("e2e");
  await expect(profile.locator("option:checked")).toHaveText("e2e · synthetic");
  await page.locator(".page-toolbar").screenshot({ path: test.info().outputPath("synthetic-profile.png") });
});

// Begun once the modeled profile's test has found the modeling folder empty.
/** Every new drawing's post held until the returned function lets it through. */
async function heldBeginning(page: Page): Promise<() => void> {
  let answer!: () => void;
  const held = new Promise<void>((resolve) => (answer = () => resolve()));
  await page.route(/\/modeling\/drawings$/, async (route) => {
    if (route.request().method() === "POST") await held;
    await route.fallback();
  });
  return answer;
}

test("a drawing being begun says so, the refusal before it gone", async ({ page }) => {
  await page.goto("/modeling/drawing");
  const name = page.getByLabel("Name", { exact: true });
  await name.fill(".hidden");
  await page.getByRole("button", { name: "Begin the drawing" }).click();
  const failed = page.getByRole("alert").filter({ hasText: "The drawing was not begun" });
  await expect(failed).toBeVisible();
  const answer = await heldBeginning(page);

  await name.fill("begun-said");
  await page.getByRole("button", { name: "Begin the drawing" }).click();

  await expect(page.getByRole("button", { name: "Beginning the drawing…" })).toBeDisabled();
  await expect(failed).toBeHidden();
  answer();
  await expect(layersOf(page).getByRole("listitem")).toHaveCount(1);
});

test("a drawing begun late is listed, the drawing opened meanwhile kept open with its edit", async ({ page }) => {
  await beginDrawing(page, "opened-meanwhile");
  const drawing = page.getByRole("combobox", { name: "Drawing", exact: true });
  await drawing.selectOption("");
  const answer = await heldBeginning(page);
  await page.getByLabel("Name", { exact: true }).fill("begun-late");
  const posted = page.waitForRequest((request) => request.method() === "POST" && /\/modeling\/drawings$/.test(request.url()));
  await page.getByRole("button", { name: "Begin the drawing" }).click();
  await posted;

  // Another drawing opened and edited while the new one is begun.
  await drawing.selectOption("opened-meanwhile");
  const layerName = layersOf(page).locator("li.part").first().getByRole("textbox");
  await layerName.fill("kept");
  await layerName.press("Enter");
  answer();

  await expect(drawing.locator("option", { hasText: "begun-late" })).toHaveCount(1);
  await expect(drawing).toHaveValue("opened-meanwhile");
  await expect(layerName).toHaveValue("kept");
});

test("the source function, the record's quantity and SPECFEM2D's settings", async ({ page }) => {
  await beginDrawing(page, "settings");

  // The ground's quality factor, beside its regions: the recipe's, emptied for an elastic profile.
  const quality = page.getByLabel("Q", { exact: true });
  await expect(quality).toHaveValue("30");
  await quality.fill("");
  await quality.press("Enter");
  await expect(quality).toHaveAttribute("placeholder", "elastic");

  // A Ricker chosen: its peak frequency asked, its wavelet and its spectrum drawn.
  await tab(page, "Profile");
  const wavelet = page.getByLabel("The source's wavelet");
  await expect(wavelet.locator("canvas")).toHaveCount(2);
  await page.getByLabel("Function").selectOption("ricker");
  await expect(page.getByLabel("Peak at")).toHaveValue("30");
  await expect(wavelet).toContainText("14.4 to 49.1 Hz");
  await expect.poll(() => curved(wavelet.locator("canvas").first())).toBeGreaterThan(0.005);
  await expect.poll(() => curved(wavelet.locator("canvas").last())).toBeGreaterThan(0.005);
  await page.getByRole("button", { name: "Velocity", exact: true }).click();
  // No white noise: its signal-to-noise ratio emptied.
  const noise = page.getByLabel("Signal to noise");
  await expect(noise).toHaveValue("20");
  await noise.fill("");
  await noise.press("Enter");
  const file = await profileFile(page);
  await expect(file).toHaveValue(/"quantity": "velocity"/);
  await expect(file).toHaveValue(/"kind": "ricker"/);
  await expect(file).toHaveValue(/"quality_factor": null/);
  await expect(file).toHaveValue(/"snr_db": null/);
  await page.screenshot({ path: test.info().outputPath("source.png") });

  // The profile modeled by SPECFEM2D: sigpipe's word on what it finds, its settings under it.
  await tab(page, "SPECFEM2D");
  await expect(page.getByText(/SPECFEM2D v8\.1\.0 \(dc4b653\) in .*\. A CPU build\. Built without MPI: a core a run\.$/)).toBeVisible();
  for (const title of ["The mesh", "The domain's edges", "Attenuation", "Source mechanism", "Other Par_file entries"]) {
    await expect(page.getByRole("heading", { name: title, exact: true })).toBeVisible();
  }
  // An elastic profile (the ground's Q emptied): no Qκ, said why; given again, Qκ and the solids.
  await expect(page.getByText("Elastic. Set Q in the Ground tab to attenuate.")).toBeVisible();
  await expect(page.getByLabel("Qκ")).toHaveCount(0);
  await tab(page, "Ground");
  await quality.fill("20");
  await quality.press("Enter");
  await tab(page, "SPECFEM2D");
  await expect(page.getByLabel("Qκ")).toBeVisible();
  await expect(page.getByLabel("Standard linear solids")).toHaveValue("3");
  await expect(page.getByLabel("Stretch")).toBeVisible();
  // A CPU build: no run to warn of; each choice's hover says what it is, in a few words.
  await expect(page.getByRole("img", { name: "Warning" })).toHaveCount(0);
  // Each shot meshed as a section (plane strain), the one geometry PAC runs: no choice of it.
  await expect(page.getByText("Each shot meshed", { exact: true })).toHaveCount(0);
  await expect(page.getByRole("button", { name: /axisymmetric/ })).toHaveCount(0);
  // The panel keeps the Profile panel's scroll.
  await hoverInView(page, page.locator(".field-label").filter({ hasText: /^Absorbed by$/ }));
  await expect(page.getByRole("tooltip")).toHaveText("What absorbs waves at the edges");
  await page.screenshot({ path: test.info().outputPath("specfem2d-settings.png") });
  // Stacey's condition: C-PML's fields gone.
  await page.getByRole("button", { name: "Stacey", exact: true }).click();
  await expect(page.getByLabel("Stretch")).toHaveCount(0);
  await expect(page.getByLabel("Damping")).toHaveCount(0);
  // Free edges: no absorbing condition, the waves reflected back into the records, said on its
  // sign's hover; the sign by the field's name, the options where they were. The profile file says
  // "none".
  const cpml = page.getByRole("button", { name: "C-PML", exact: true });
  // The option's place in its field (px) and its size: the page above may still move.
  const inField = () =>
    cpml.evaluate((option) => {
      const [box, field] = [option.getBoundingClientRect(), option.closest(".field")!.getBoundingClientRect()];
      return [box.x - field.x, box.y - field.y, box.width, box.height];
    });
  const options = await inField();
  await page.getByRole("button", { name: "Free", exact: true }).click();
  const edges = page.locator(".field").filter({ hasText: "Absorbed by" });
  await expect(edges.getByRole("img", { name: "Warning" })).toBeVisible();
  expect(await inField()).toEqual(options);
  await edges.getByRole("img", { name: "Warning" }).hover();
  await expect(page.locator(".tip-layer")).toHaveText("Waves reflect off the edges back into the records.");
  await expect(page.getByLabel("Stretch")).toHaveCount(0);
  await tab(page, "Profile");
  await expect(await profileFile(page)).toHaveValue(/"absorbing_boundary": "none"/);
  await tab(page, "SPECFEM2D");
  // An entry the runs write, refused by its name, under the entries.
  const draft = page.locator(".par-draft");
  await draft.getByLabel("Name").fill("DT");
  await draft.getByLabel("Value").fill("0.001");
  await page.getByRole("button", { name: "Add the entry" }).click();
  await expect(page.locator(".par-file li").first().getByLabel("Name")).toHaveValue("DT");
  await expect(page.getByRole("alert").filter({ hasText: "DT is set from the time step" })).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("specfem2d.png") });
  await part(page, "Other Par_file entries").screenshot({ path: test.info().outputPath("par-file.png") });
});

test("a CUDA build's GPU runs without C-PML only: a sign where C-PML's edges send the runs to the CPU", async ({
  page,
}) => {
  // This machine's SPECFEM2D a CUDA build (the stand-in's record says a CPU one).
  await page.route("**/machine", async (route) => {
    const machine = await (await route.fetch()).json();
    await route.fulfill({ json: { ...machine, specfem2d: { ...machine.specfem2d, cuda: true } } });
  });
  await beginDrawing(page, "gpu");
  await tab(page, "SPECFEM2D");
  const sign = page.getByRole("img", { name: "Warning" });
  const said = page.locator(".tip-layer").filter({ hasText: "These runs use the CPU" });

  // C-PML: a sign at the boundaries' choice, its text on its hover, gone with it.
  await expect(sign).toHaveCount(1);
  await expect(said).toHaveCount(0);
  await hoverInView(page, sign);
  await expect(said).toHaveText("These runs use the CPU. Only runs without C-PML can use the GPU.");
  await page.screenshot({ path: test.info().outputPath("gpu.png") });
  await page.getByRole("heading", { name: "Source mechanism", exact: true }).hover();
  await expect(said).toHaveCount(0);

  // Stacey's condition: the GPU's own runs, no sign; free edges too, their own sign alone (the
  // reflections).
  await page.getByRole("button", { name: "Stacey", exact: true }).click();
  await expect(sign).toHaveCount(0);
  await page.getByRole("button", { name: "Free", exact: true }).click();
  await expect(sign).toHaveCount(1);
  await hoverInView(page, sign);
  await expect(page.locator(".tip-layer")).toContainText("Waves reflect off the edges");
});

test("SPECFEM2D not found: what sigpipe says, the profile not modeled", async ({ page }) => {
  await page.route("**/machine", async (route) => {
    const machine = await (await route.fetch()).json();
    await route.fulfill({ json: { ...machine, specfem2d: null, specfem2d_check: "SPECFEM2D is not found: install it with sigpipe's command." } });
  });
  await beginDrawing(page, "missing");
  await expect(page.getByText("Needs SPECFEM2D")).toBeVisible();
  await expect(page.getByRole("button", { name: "Model", exact: true })).toBeDisabled();
  await tab(page, "SPECFEM2D");
  await expect(page.getByText("SPECFEM2D is not found: install it with sigpipe's command.")).toBeVisible();
});

test("the model's row asks where the model stands and how deep alone: no cells, the mesh follows the interfaces", async ({
  page,
}) => {
  await beginDrawing(page, "model-row");
  const row = page.getByRole("region", { name: "The model" });
  for (const name of ["The model from x", "The model to x", "The model's depth"]) {
    await expect(row.getByRole("spinbutton", { name })).toBeVisible();
  }
  await expect(row.getByRole("spinbutton")).toHaveCount(3);
});

test("a selected interface, layer or shape shows its whole line, dashed where hidden: an interface between parts of one material reached through its layer", async ({
  page,
}) => {
  await beginDrawing(page, "whole-lines");
  const layers = layersOf(page);
  const [seen, whole] = [page.locator(".section g.interface:not(.whole)"), page.locator(".section g.interface.whole")];
  // An interface across the half-space: the layer over it of the half-space's material, the
  // interface between them hidden; selected as drawn, its whole line dashed.
  await tool(page, "Interface");
  await click(page, 0.02, 0.3);
  await click(page, 0.5, 0.45);
  await click(page, 0.98, 0.35);
  await page.keyboard.press("Enter");
  await expect(layers.getByRole("listitem")).toHaveCount(3);
  await expect(seen).toHaveCount(0);
  await expect(whole).toHaveCount(1);
  expect(await whole.locator(".ink").evaluate((ink) => getComputedStyle(ink).strokeDasharray)).not.toBe("none");
  await page.keyboard.press("Escape");
  await expect(whole).toHaveCount(0);

  // The layer selected: its base dashed, a click on it selecting the interface.
  await tool(page, "Select and move");
  await click(page, 0.5, 0.1);
  await expect(layers.locator("li.part.chosen").getByRole("textbox")).toHaveValue("layer");
  await expect(whole).toHaveCount(1);
  await click(page, 0.5, 0.45);
  await expect(layers.locator("li.interface-row.chosen")).toContainText("Interface 1");
  await expect(page.locator(".section .handle")).toHaveCount(3);

  // A shape selected: its outline whole under what one sees of it.
  await tool(page, "Circle");
  const centre = await at(page, 0.3, 0.75);
  const edge = await at(page, 0.35, 0.75);
  await page.mouse.move(centre.x, centre.y);
  await page.mouse.down();
  await page.mouse.move(edge.x, edge.y, { steps: 4 });
  await page.mouse.up();
  await expect(seen).toHaveCount(1);
  await expect(whole).toHaveCount(1);
  await page.keyboard.press("Escape");
  await expect(whole).toHaveCount(0);
});

test("a drawing named as a field profile: refused, none begun", async ({ page }) => {
  mkdirSync(new URL("../.e2e/data/records/ge_profile", import.meta.url), { recursive: true });
  await page.goto("/modeling/drawing");
  await page.getByLabel("Name", { exact: true }).fill("ge_profile");
  await page.getByRole("button", { name: "Begin the drawing" }).click();
  await expect(page.locator(".new-drawing .callout.error")).toContainText("A field profile named 'ge_profile' exists in the records folder");
  await expect(page.getByRole("button", { name: "Begin the drawing" })).toBeVisible();
});

test("the ground in its true colours where the browser gives canvas read-backs as noise (LibreWolf's guard against fingerprinting)", async ({
  page,
}) => {
  await readBacksAsNoise(page);
  await beginDrawing(page, "read-backs-as-noise");
  // The half-space alone: the section's middle in its row's swatch's colour.
  const swatch = channelsOf(await layersOf(page).locator(".swatch").evaluate((element) => getComputedStyle(element).backgroundColor));
  const middle = await at(page, 0.537, 0.613);
  await expect.poll(async () => apart(await shownAt(page, middle.x, middle.y), swatch)).toBeLessThanOrEqual(SAME_COLOUR_STEPS);
});

test("a layer's material on its row: elastic, or a soil that needs the water table", async ({ page }) => {
  await beginDrawing(page, "soil");
  const layers = layersOf(page);
  const vs = layers.getByRole("spinbutton", { name: "Vs", exact: true });
  await expect(vs).toHaveValue("400");
  // The half-space's picture shown first: an answer for a view left while asked is never shown.
  await expect(page.locator("canvas.picture")).toHaveCount(1);

  // A soil chosen: until the server names its soil, it is ground not known yet, hatched on the
  // section as its swatch is.
  const swatch = layers.locator(".swatch");
  const fills = page.locator(".section .parts > g > polygon");
  let answer!: () => void;
  const held = new Promise<void>((resolve) => (answer = () => resolve()));
  // Its view's preview held (the address asks the view: ?shown=).
  await page.route(/\/modeling\/drawings\/[^/]+\/preview\b/, async (route) => {
    await held;
    await route.continue();
  });
  await layers.getByLabel("What it is made of").selectOption("soil");
  await expect(swatch).toHaveClass(/\bsoil\b/);
  await expect(fills).toHaveCount(1);
  await expect(fills).toHaveAttribute("fill", "url(#modeling-empty)");
  // Answered (the route lets every preview through from now on).
  answer();

  // Its type, N and non-slipping share asked, the type's grains and pores folded under them, its
  // values its rock physics'; the profile waiting for a water table, said by the run bar alone.
  const type = layers.getByLabel("Soil type");
  await type.selectOption("clay");
  await expect(layers.getByLabel("N", { exact: true })).toHaveValue("9");
  await expect(layers.getByLabel("Non-slipping fraction", { exact: true })).toHaveValue("0.3");
  // Each value named by its parameter.
  await expect(layers.locator("label.value > span")).toHaveText(["N", "Non-slipping fraction"]);
  await layers.locator("details.part-grains > summary").click();
  await expect(layers.getByLabel("Porosity")).toHaveValue("0.38");
  await expect(layers.getByLabel("Clay", { exact: true })).toHaveValue("0.552");
  await expectNothingRefused(page);
  // Coloured as its type, sigpipe's clay, before the water table is drawn: its swatch, its fill on
  // the section, the section's legend; the profile waits for the water table.
  await expect(swatch).toHaveCSS("background-color", "rgb(100, 37, 45)");
  await expect(fills).toHaveCount(1);
  await expect(fills).toHaveAttribute("fill", "#64252D");
  await expect(page.locator(".section .plot-legend")).toHaveText("Clay");
  await expect(page.getByText("Needs two receivers, a shot and a water table")).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("soil.png") });

  // A property edited: the soil its own, the type's others kept, and nothing refused but the
  // water table missing.
  await layers.getByLabel("Porosity").fill("0.45");
  await layers.getByLabel("Porosity").press("Enter");
  await expect(type).toHaveValue("own");
  await expect(layers.getByLabel("Clay", { exact: true })).toHaveValue("0.552");
  await expectNothingRefused(page);
  // An own soil: sigpipe's first colour for them.
  await expect(swatch).toHaveCSS("background-color", "rgb(87, 6, 154)");
  await expect(fills).toHaveAttribute("fill", "#57069A");
  await page.screenshot({ path: test.info().outputPath("own-soil.png") });
  // Back to a type: its properties again.
  await type.selectOption("sand");
  await expect(layers.getByLabel("Porosity")).toHaveValue("0.43");
  await expect(fills).toHaveAttribute("fill", "#FADC20");

  // Elastic again: the layer's own values back, its Vs on the section, no soil in its legend.
  await layers.getByLabel("What it is made of").selectOption("elastic");
  await expect(vs).toHaveValue("400");
  await expectNothingRefused(page);
  await expect(fills).toHaveCount(0);
  await expect(page.locator(".section .plot-legend")).toHaveText("");

  // Vp under Vs·√2: refused in its field with its limit, nothing sent (no refusal under the row),
  // counted in the bar; gone with Vp back.
  const vp = layers.getByRole("spinbutton", { name: "Vp", exact: true });
  const given = await vp.inputValue();
  await vp.fill("500");
  await vp.press("Tab");
  await expect(vp).toHaveAttribute("aria-invalid", "true");
  await expect(vp).toHaveAttribute("data-tip", "> 565.7 m/s");
  await expect(layers.locator(".refusals")).toHaveCount(0);
  await expect(tabRefusals(page)).toHaveCount(0);
  await expect(page.getByRole("button", { name: "1 value to fix" })).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("vp-refused.png"), animations: "disabled" });
  await vp.fill(given);
  await vp.press("Tab");
  await expect(vp).not.toHaveAttribute("aria-invalid", "true");
  await expectNothingRefused(page);
});

test("a drawing left with changes not saved: asked on the page, kept or left", async ({ page }) => {
  await beginDrawing(page, "unsaved");
  // A layer split by icons, as every button.
  await expect(layersOf(page).getByRole("button", { name: "Split half-space" }).locator("svg")).toBeVisible();
  const vs = layersOf(page).getByRole("spinbutton", { name: "Vs", exact: true });
  await vs.fill("450");
  await vs.press("Enter");
  const drawing = page.getByRole("combobox", { name: "Drawing", exact: true });
  const asked = page.locator(".callout", { hasText: "unsaved has unsaved changes" });
  // Asked under the toolbar, the section as large.
  const plot = page.locator(".section-plot");
  const before = (await plot.boundingBox())!;
  // Kept: the drawing and its change stay.
  await drawing.selectOption("");
  await expect(asked).toBeVisible();
  await expectAskedOnThePage(page, asked, plot, before);
  await page.screenshot({ path: test.info().outputPath("unsaved.png") });
  await asked.getByRole("button", { name: "Keep editing" }).click();
  await expect(asked).toHaveCount(0);
  await expect(drawing).toHaveValue("unsaved");
  await expect(vs).toHaveValue("450");
  // Left: the drawing asked for opens.
  await drawing.selectOption("");
  await asked.getByRole("button", { name: "Leave without saving" }).click();
  await expect(drawing).toHaveValue("");
  await expect(page.getByRole("button", { name: "Begin the drawing" })).toBeVisible();
  // Its changes dropped: chosen again, as saved; after a reload too.
  await drawing.selectOption("unsaved");
  await expect(vs).toHaveValue("400");
  await page.reload();
  await expect(vs).toHaveValue("400");
});

// A drawing `name` begun and saved with its profile through the API: four receivers, a shot a spacing
// past each end (two runs).
async function seeded(request: APIRequestContext, name: string) {
  const begun = await request.post(`${API_URL}/modeling/drawings`, { data: { name, start: null } });
  expect(begun.status(), await begun.text()).toBe(201);
  const { drawing, profile } = await begun.json();
  profile.receivers = { positions_m: [40, 42, 44, 46], spacing_m: 2 };
  profile.shots = { ...profile.shots, positions_m: null, end_spacing_count: 1 };
  const saved = await request.post(`${API_URL}/modeling/drawings/${name}/save`, { data: { drawing, profile, shot: 0 } });
  expect(saved.status(), await saved.text()).toBe(204);
}

// The drawing `name` opened on the Drawing page, its two shots drawn.
async function opened(page: Page, name: string) {
  await page.getByRole("combobox", { name: "Drawing", exact: true }).selectOption(name);
  await expect(page.locator(".section .shot")).toHaveCount(2);
}

test("a drawing's Check kept for it: another drawing checked since, its time said again back on it", async ({ page, request }) => {
  // Two drawings, each checked in turn, then the first opened again.
  const names = ["checked-first", "checked-second"];
  for (const name of names) await seeded(request, name);
  await page.goto("/modeling/drawing");
  const chosen = page.getByRole("combobox", { name: "Drawing", exact: true });
  const timed = checkRow(page, "Time to model");
  for (const name of names) {
    await chosen.selectOption(name);
    await expect(page.locator(".section .shot")).toHaveCount(2);
    await tab(page, "Checks");
    await checkButtonOf(page).click();
    await expect(timed).toContainText(/About \d/, { timeout: 30_000 });
  }
  await chosen.selectOption(names[0]);
  await expect(page.locator(".section .shot")).toHaveCount(2);
  await tab(page, "Checks");
  await expect(timed).toContainText(/About \d/);
  await expect(page.getByText(OUT_OF_DATE)).toHaveCount(0);
  for (const name of names) expect((await request.delete(`${API_URL}/modeling/drawings/${name}`)).ok()).toBe(true);
});

// A Check's results as the stand-in answers them: one check failing in shot 2, two warning, one
// holding, its modeling timed on 4 cores.
const STUB_FOUND = {
  checks: [
    { name: "Ground", found: "The drawing has no gaps under the surface.", verdict: "holds", shot_indices: [] },
    {
      name: "Edges",
      found: "Nothing absorbs waves at the sides and bottom, so they bounce back into the records.",
      verdict: "warns",
      shot_indices: [],
    },
    {
      name: "Mesh resolution",
      found: "In shot 2, the worst element has only 3.1 points per shear wavelength, and 5 are needed.",
      verdict: "fails",
      shot_indices: [1],
    },
    {
      name: "Time to model",
      found: "About 2.0 h on 4 cores.",
      details: "2 runs split over the 4 cores. Meshing took 3.0 s.",
      verdict: "warns",
      shot_indices: [],
    },
  ],
  modeling_time: {
    cores: 4,
    mpi: true,
    run_count: 2,
    kept_count: 0,
    preparing_s: 3,
    duration_s: 7_200,
    rounds: [{ processes: [2, 2], round_count: 1, start_s: 1, step_s: 0.5, step_count: 14_000 }],
  },
};

test("the profile waits while its Check runs, the Checks tab turning a wheel; both free again once the Check ends", async ({ page, request }) => {
  const name = "check-holds";
  await seeded(request, name);
  // A Check running until the test lets it end.
  let ended = false;
  const job = { id: "check-stub", kind: "check", target: name, stopping: false, phase: "meshing", completed: 1, total: 2, elapsed_s: 1, error: null, errors: [] };
  await page.route("**/jobs/check", (route) => route.fulfill({ json: { ...job, state: "running" } }));
  await page.route("**/jobs/check-stub", (route) =>
    route.fulfill({ json: ended ? { ...job, state: "succeeded", completed: 4, profile_check: STUB_FOUND } : { ...job, state: "running" } }),
  );
  await page.goto("/modeling/drawing");
  await opened(page, name);
  const modelButton = page.locator(".run-bar").getByRole("button", { name: "Model", exact: true });
  await expect(modelButton).toBeEnabled();
  // The bar says the shots to model, nothing more.
  await expect(page.locator(".run-bar .run-bar-next > span").first()).toHaveText(/^\d+ shots? to model$/);
  await tab(page, "Checks");
  await checkButtonOf(page).click();
  await expect(modelButton).toBeDisabled();
  // Its button says its phase: its shots meshed.
  await expect(page.locator(".side-body").getByRole("button", { name: "Meshing 1/2" })).toBeVisible();
  // The wheel on the Checks tab, seen from the other tabs too; gone once the Check ends, its mark
  // in its place.
  const turning = page.getByRole("tab", { name: "Checks checking" });
  await expect(turning).toBeVisible();
  await tab(page, "Ground");
  await expect(turning).toBeVisible();
  ended = true;
  await expect(page.getByRole("tab", { name: "Checks a check fails" })).toBeVisible();
  await expect(turning).toHaveCount(0);
  await tab(page, "Checks");
  await expect(checkRows(page)).toHaveCount(4);
  await expect(modelButton).toBeEnabled();
});

test("a Check's results in its tab: failures first with their shots, red on the section and on the tab; dimmed by an edit, current again by an undo or the page opened again; the time gone once the profile is modeled", async ({
  page,
  request,
}) => {
  const name = "checked-kept";
  await seeded(request, name);
  await stubCheck(page, name, STUB_FOUND);
  await page.goto("/modeling/drawing");
  await opened(page, name);
  await tab(page, "Checks");
  await checkButtonOf(page).click();
  const rows = checkRows(page);
  await expect(rows).toHaveCount(4);
  // What fails first, what to change after what it found, its shot as a button; then what warns,
  // then what holds. The tab marked red, the shot red on the section.
  await expect(rows.locator("strong")).toHaveText(["Mesh resolution", "Edges", "Time to model", "Ground"]);
  await expect(rows.first()).toHaveClass(/fails/);
  await expect(rows.first()).toContainText("and 5 are needed. Raise Points per wavelength.");
  await expect(rows.nth(1)).toContainText("into the records. Set Absorbed by to C-PML or Stacey.");
  await expect(rows.nth(2).locator(".check-details")).toHaveText("2 runs split over the 4 cores. Meshing took 3.0 s.");
  await expect(page.getByText("2 shots checked")).toBeVisible();
  await expect(page.getByRole("tab", { name: "Checks a check fails" })).toBeVisible();
  const failing = page.locator(".section .shot.failing");
  await expect(failing).toHaveCount(1);
  await expect(page.locator(".section .shot").nth(1)).toHaveClass(/failing/);
  // Its shot chosen by its button: its domain and its mesh shown, the results still current.
  await rows.first().getByRole("button", { name: "Shot 2" }).click();
  await expect(page.locator(".section .domain")).toHaveAttribute("aria-label", "Shot 2's domain, as SPECFEM2D meshes it");
  await expect(page.getByRole("button", { name: "Show the mesh" })).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator(".checks-found")).not.toHaveClass(/out-of-date/);
  // An edit: dimmed under the note, the tab and the shots no longer marked; undone, current again.
  await tab(page, "Profile");
  const every = part(page, /^Shots, /).getByRole("spinbutton", { name: "A shot every" });
  await every.fill("1");
  await every.press("Enter");
  await tab(page, "Checks");
  const outOfDate = page.getByText(OUT_OF_DATE);
  await expect(outOfDate).toBeVisible();
  await expect(page.locator(".checks-found")).toHaveClass(/out-of-date/);
  await expect(page.getByRole("tab", { name: "Checks", exact: true })).toBeVisible();
  await expect(failing).toHaveCount(0);
  await page.getByRole("button", { name: "Undo" }).click();
  await expect(outOfDate).toHaveCount(0);
  await expect(failing).toHaveCount(1);
  // The page opened again: the results said, current.
  await page.reload();
  await expect(page.locator(".section .shot")).toHaveCount(2);
  await tab(page, "Checks");
  await expect(rows).toHaveCount(4);
  await expect(outOfDate).toHaveCount(0);
  // The profile modeled: its runs kept, the time no longer holds and is gone, the page opened again too;
  // the other checks still said.
  await page.locator(".run-bar").getByRole("button", { name: "Model", exact: true }).click();
  await expect(page.getByText(/2\/2 SPECFEM2D runs modeled/)).toBeVisible({ timeout: 30_000 });
  await expect(rows.locator("strong")).toHaveText(["Mesh resolution", "Edges", "Ground"]);
  await page.reload();
  await expect(page.locator(".section .shot")).toHaveCount(2);
  await tab(page, "Checks");
  await expect(rows.locator("strong")).toHaveText(["Mesh resolution", "Edges", "Ground"]);
  expect((await request.delete(`${API_URL}/modeling/drawings/${name}`)).ok()).toBe(true);
});

test("a drawing with a shape drawn on the page, checked: its results current when the page is opened again", async ({ page, request }) => {
  const name = "checked-shape";
  await seeded(request, name);
  await page.goto("/modeling/drawing");
  await opened(page, name);
  // A circle drawn on the page, dragged from its centre to its edge.
  await tool(page, "Circle");
  const centre = await at(page, 0.5, 0.6);
  const edge = await at(page, 0.55, 0.6);
  await page.mouse.move(centre.x, centre.y);
  await page.mouse.down();
  await page.mouse.move(edge.x, edge.y, { steps: 4 });
  await page.mouse.up();
  await expect(shapesOf(page).getByRole("listitem")).toHaveCount(1);
  // Checked: the server saves the drawing, then checks it.
  await tab(page, "Checks");
  await checkButtonOf(page).click();
  const timed = checkRow(page, "Time to model");
  await expect(timed).toContainText(/About \d/, { timeout: 30_000 });
  await expect(page.getByText(OUT_OF_DATE)).toHaveCount(0);
  // The page opened again: the drawing as the server saved it, the results still current.
  await page.reload();
  await expect(page.locator(".section .shot")).toHaveCount(2);
  await expect(shapesOf(page).getByRole("listitem")).toHaveCount(1);
  await tab(page, "Checks");
  await expect(timed).toContainText(/About \d/);
  await expect(page.getByText(OUT_OF_DATE)).toHaveCount(0);
  await expect(page.locator(".checks-found")).not.toHaveClass(/out-of-date/);
  expect((await request.delete(`${API_URL}/modeling/drawings/${name}`)).ok()).toBe(true);
});

test("a time step over a shot's stable limit, checked: the time to model not measured, and why", async ({ page, request }) => {
  const name = "unstable";
  await seeded(request, name);
  await page.goto("/modeling/drawing");
  await opened(page, name);
  // Under a sample (1 ms), far over the stable limit of the drawing's meshes.
  await tab(page, "SPECFEM2D");
  const step = page.getByLabel("Time step", { exact: true });
  await step.fill("0.0005");
  await step.press("Tab");
  await tab(page, "Checks");
  await checkButtonOf(page).click();
  await expect(checkRow(page, "Time step")).toHaveClass(/fails/, { timeout: 60_000 });
  const timed = checkRow(page, "Time to model");
  await expect(timed).toHaveClass(/warns/);
  await expect(timed).toContainText("Not measured: unstable runs are not tried.");
  await expect(timed.locator(".check-details")).toHaveCount(0);
  expect((await request.delete(`${API_URL}/modeling/drawings/${name}`)).ok()).toBe(true);
});

test("a drawing left while its Check starts: the one opened keeps its own saved state", async ({ page, request }) => {
  const names = ["left-checking", "opened-while-checked"];
  for (const name of names) await seeded(request, name);
  // The Check answered only once the other drawing is open.
  let release = () => {};
  const released = new Promise<void>((resolve) => (release = resolve));
  await page.route("**/jobs/check", async (route) => {
    await released;
    await route.continue();
  });
  await page.goto("/modeling/drawing");
  await opened(page, names[0]);
  await tab(page, "Checks");
  const asked = page.waitForRequest((sent) => sent.method() === "POST" && sent.url().endsWith("/jobs/check"));
  await checkButtonOf(page).click();
  await asked;
  await opened(page, names[1]);
  await expect(page.getByText("Saved", { exact: true })).toBeVisible();
  const answered = page.waitForResponse((answer) => answer.url().endsWith("/jobs/check"));
  release();
  await answered;
  // Its answer handled (the Check kept for the drawing it asked for), the page drawn since.
  await expect.poll(() => page.evaluate((key) => sessionStorage.getItem(key), `pac.modeling.check@6.${names[0]}`)).toContain('"id":"');
  await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
  await expect(page.getByText("Unsaved changes")).toHaveCount(0);
  await expect(page.getByText("Saved", { exact: true })).toBeVisible();
  // Each erased once free: the first's Check holds it until it ends.
  for (const name of names) {
    await expect.poll(async () => (await request.delete(`${API_URL}/modeling/drawings/${name}`)).status(), { timeout: 30_000 }).toBe(204);
  }
});

test("without SPECFEM2D, the Check runs the checks and says the modeling is not timed; a drawing refused is said why", async ({
  page,
  request,
}) => {
  const name = "checked-without-specfem2d";
  await seeded(request, name);
  // The machine as one without SPECFEM2D tells it.
  await page.route("**/machine", async (route) => {
    const machine = await (await route.fetch()).json();
    await route.fulfill({ json: { ...machine, specfem2d: null, specfem2d_check: "SPECFEM2D is not found." } });
  });
  // The drawing refused first, as one with cells left with no ground is.
  const empty = "12 grid cells have no ground (x 0 to 3 m, depth 0 to 1 m). Cover them with a shape.";
  await page.route("**/jobs/check", (route) => route.fulfill({ status: 422, json: { detail: empty } }));
  await page.goto("/modeling/drawing");
  await opened(page, name);
  const bar = page.locator(".run-bar");
  await expect(bar.getByText("Needs SPECFEM2D")).toBeVisible();
  await expect(bar.getByRole("button", { name: "Model", exact: true })).toBeDisabled();
  await tab(page, "Checks");
  const checkButton = checkButtonOf(page);
  await expect(checkButton).toBeEnabled();
  // No hover on the button: the note under it says what a Check does, and that it is untimed.
  expect(await checkButton.getAttribute("data-tip")).toBeNull();
  await expect(page.getByText("The time is not measured without SPECFEM2D.")).toBeVisible();
  await checkButton.click();
  const failure = page.locator(".callout.error", { hasText: "Could not check the drawing" });
  await expect(failure).toContainText(empty);
  // Then checked, untimed: the note, no time.
  await page.unroute("**/jobs/check");
  await stubCheck(page, name, { checks: STUB_FOUND.checks.filter((check) => check.name !== "Time to model"), modeling_time: null });
  await checkButton.click();
  await expect(checkRows(page)).toHaveCount(3);
  await expect(failure).toHaveCount(0);
  await expect(page.getByText("The time is not measured without SPECFEM2D.")).toBeVisible();
  expect((await request.delete(`${API_URL}/modeling/drawings/${name}`)).ok()).toBe(true);
});

test("a shot chosen, on the section or among the checks, changes only the view: the drawing stays saved, no step to undo, left unasked", async ({
  page,
  request,
}) => {
  // A drawing saved with its profile (four receivers, a shot a spacing past each end), opened afresh.
  const name = "chosen";
  const begun = await request.post(`${API_URL}/modeling/drawings`, { data: { name, start: null } });
  expect(begun.status(), await begun.text()).toBe(201);
  const { drawing, profile } = await begun.json();
  profile.receivers = { positions_m: [40, 42, 44, 46], spacing_m: 2 };
  profile.shots = { ...profile.shots, positions_m: null, end_spacing_count: 1 };
  const saved = await request.post(`${API_URL}/modeling/drawings/${name}/save`, { data: { drawing, profile, shot: 0 } });
  expect(saved.status(), await saved.text()).toBe(204);
  await page.goto("/modeling/drawing");
  await page.getByRole("combobox", { name: "Drawing", exact: true }).selectOption(name);
  await expect(page.locator(".section .shot")).toHaveCount(2);
  const status = page.getByText("Saved", { exact: true });
  const undoButton = page.getByRole("button", { name: "Undo" });
  const domain = page.locator(".section .domain");
  await expect(status).toBeVisible();
  await expect(undoButton).toBeDisabled();
  await expect(domain).toHaveAttribute("aria-label", "Shot 1's domain, as SPECFEM2D meshes it");
  // Chosen on the section: its domain drawn, the drawing as saved.
  await page.locator(".section .shot").nth(1).click();
  await expect(domain).toHaveAttribute("aria-label", "Shot 2's domain, as SPECFEM2D meshes it");
  await expect(status).toBeVisible();
  await expect(undoButton).toBeDisabled();
  await expect(page.getByRole("button", { name: "Save", exact: true })).toBeDisabled();
  // Chosen among the checks, by a failing check's shot: the same.
  await stubCheck(page, name, {
    checks: [{ name: "Element shapes", found: "In shot 1, 2 elements are folded.", verdict: "fails", shot_indices: [0] }],
    modeling_time: null,
  });
  await tab(page, "Checks");
  await checkButtonOf(page).click();
  await checkRow(page, "Element shapes").getByRole("button", { name: "Shot 1" }).click();
  await expect(domain).toHaveAttribute("aria-label", "Shot 1's domain, as SPECFEM2D meshes it");
  await expect(status).toBeVisible();
  await expect(undoButton).toBeDisabled();
  // Left without being asked.
  await page.getByRole("combobox", { name: "Drawing", exact: true }).selectOption("");
  await expect(page.locator(".callout", { hasText: "has unsaved changes" })).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Begin the drawing" })).toBeVisible();
});

test("a receiver or a shot removed from its positions leaves them open; one chosen on the section opens them", async ({
  page,
}) => {
  await beginDrawing(page, "positions");
  await placeProfile(page, 10, 2, 6);
  const receivers = part(page, /^Receivers, /);
  const positions = receivers.locator("details.positions");
  await expect(positions).not.toHaveAttribute("open");
  // Opened by hand: a receiver removed with none chosen, then one chosen by its field.
  await positions.locator("summary").click();
  await receivers.getByRole("button", { name: "Remove receiver 2" }).click();
  await expect(page.locator(".section .receiver")).toHaveCount(5);
  await expect(positions).toHaveAttribute("open", "");
  await receivers.getByRole("spinbutton", { name: "Receiver 1: x" }).click();
  await receivers.getByRole("button", { name: "Remove receiver 1" }).click();
  await expect(page.locator(".section .receiver")).toHaveCount(4);
  await expect(positions).toHaveAttribute("open", "");
  // Folded by hand, a receiver chosen on the section opens them.
  await positions.locator("summary").click();
  await expect(positions).not.toHaveAttribute("open");
  await page.locator(".section .receiver").nth(2).click();
  await expect(positions).toHaveAttribute("open", "");
  // The shots' positions, placed by hand: the same.
  const shots = part(page, /^Shots, /);
  await shots.getByRole("button", { name: "By hand", exact: true }).click();
  const shotPositions = shots.locator("details.positions");
  await shotPositions.locator("summary").click();
  await shots.getByRole("button", { name: "Remove shot 1" }).click();
  await expect(page.locator(".section .shot")).toHaveCount(1);
  await expect(shotPositions).toHaveAttribute("open", "");
});

test("an edit kept by an earlier PAC, of another shape, is never read: the drawing opens as saved", async ({
  page,
  request,
}) => {
  await beginDrawing(page, "kept-earlier");
  // The tab's edit as a PAC before the drawing's layers kept it: under its key then, in regions.
  const saved = await (await request.get(`${API_URL}/modeling/drawings/kept-earlier`)).json();
  const { layers, interfaces, shapes, ...rest } = saved.drawing;
  const earlier = { name: "kept-earlier", drawing: { ...saved, drawing: { ...rest, regions: [...layers, ...interfaces, ...shapes] } } };
  await page.evaluate((kept) => sessionStorage.setItem("pac.modeling.edit", JSON.stringify(kept)), earlier);
  await page.reload();
  await expect(layersOf(page).getByRole("listitem")).toHaveCount(1);
  await expect(page.getByText("This page failed to draw")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Save", exact: true })).toBeDisabled();
});

test("the tools stand whole, without a scroll bar, on a short screen too", async ({ page }) => {
  await page.setViewportSize({ width: 1280, height: 720 });
  await beginDrawing(page, "tools");
  const rail = page.getByRole("toolbar", { name: "Tools" });
  const [contentPx, shownPx] = await rail.evaluate((nav) => [nav.scrollHeight, nav.clientHeight]);
  expect(contentPx).toBeLessThanOrEqual(shownPx);
});

test("the section keeps its size whatever the tool and wherever the pointer; no tool writes a hint under it", async ({ page }) => {
  await beginDrawing(page, "steady");
  const section = page.getByRole("application");
  const height = async () => {
    // The page laid out again, and the section drawn to its new size, if any.
    await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
    return (await section.boundingBox())!.height;
  };
  const first = await height();
  for (const name of ["Zoom", "Add points", "Interface", "Outline", "Circle", "Ellipse", "Rectangle", "Surface", "Receivers", "Shots", "Select and move"]) {
    await tool(page, name);
    expect(await height(), name).toBeCloseTo(first, 0);
    // No tool says anything under the section (the user's): its room the drawing's.
    await expect(page.locator(".section .plot-legend"), name).toHaveText("");
  }
  // Read under the pointer, too.
  const middle = await at(page, 0.5, 0.5);
  await page.mouse.move(middle.x, middle.y);
  await expect(page.locator(".section .plot-readout")).toContainText("Position");
  expect(await height()).toBeCloseTo(first, 0);
});

test("the positions under the section within its width: 0 and 100 m, at its ends, flush with them", async ({ page }) => {
  await beginDrawing(page, "flush");
  const frame = (await page.locator(".section .plot-frame").boundingBox())!;
  // Each value under the plot (the elevations stand left of it), its box's ends.
  const under = await page
    .locator(".section text.tick")
    .evaluateAll(
      (texts, bottom) =>
        texts
          .map((text) => ({ text: text.textContent, box: text.getBoundingClientRect() }))
          .filter(({ box }) => box.top > bottom)
          .map(({ text, box }) => ({ text, left: box.left, right: box.right })),
      frame.y + frame.height,
    );
  expect(under.map(({ text }) => text)).toEqual(["0", "20", "40", "60", "80", "100"]);
  for (const { text, left, right } of under) {
    expect(left, text!).toBeGreaterThanOrEqual(frame.x - 1);
    expect(right, text!).toBeLessThanOrEqual(frame.x + frame.width + 1);
  }
});

test("snapped, a receiver placed stands on a grid line of the section, a finer one zoomed in, the zoom kept as the section grows", async ({
  page,
}) => {
  await beginDrawing(page, "snapped");
  // The grid drawn while snapping is on alone: pressing the switch shows what it does.
  await expect(page.locator(".section line.graticule")).toHaveCount(0);
  await page.getByRole("button", { name: "Snap to grid lines" }).click();
  await expect(page.locator(".section line.graticule")).not.toHaveCount(0);
  await tool(page, "Receivers");
  // The grid's lines along the profile and each receiver's middle, on the page (px).
  const gridXs = () =>
    page
      .locator(".section line.graticule")
      .evaluateAll((lines) =>
        lines.filter((line) => line.getAttribute("x1") === line.getAttribute("x2")).map((line) => line.getBoundingClientRect().x),
      );
  const middles = () =>
    page.locator(".section .receiver").evaluateAll((paths) => paths.map((path) => path.getBoundingClientRect().x + path.getBoundingClientRect().width / 2));
  // The foot of the grid's lines along the profile: lower once the section is drawn taller.
  const foot = () =>
    page
      .locator(".section line.graticule")
      .evaluateAll((lines) =>
        Math.max(...lines.filter((line) => line.getAttribute("x1") === line.getAttribute("x2")).map((line) => line.getBoundingClientRect().bottom)),
      );
  const onALine = async (xPx: number) => Math.min(...(await gridXs()).map((lineX) => Math.abs(lineX - xPx)));
  const x = (n: number) => page.getByRole("spinbutton", { name: `Receiver ${n}: x` });

  // Clicked 43 % across: on the grid line at 40 m. A profile of one receiver waits for a second,
  // said by the run bar alone.
  const { x: clickX, y: surface } = await at(page, 0.43, 0);
  await page.mouse.click(clickX, surface - 9);
  await expect(page.locator(".section .receiver")).toHaveCount(1);
  await expect(page.locator(".run-issue").first()).toContainText("Needs two receivers");
  await expectNothingRefused(page);
  expect(await onALine((await middles())[0])).toBeLessThan(1);
  await expect(x(1)).toHaveValue("40");

  // Zoomed in about it (one wheel's turn, 11 times): a third of the way to the next line, on that
  // line, not a whole view's.
  const whole = JSON.stringify(await gridXs());
  await page.mouse.move((await middles())[0], surface);
  await page.mouse.wheel(0, -1_200);
  await expect.poll(async () => JSON.stringify(await gridXs())).not.toBe(whole);
  const [first] = await middles();
  const zoomedLines = await gridXs();
  const lines = zoomedLines.filter((lineX) => lineX > first + 1).sort((a, b) => a - b);
  const zoomed = await at(page, 0, 0);
  const shortFoot = await foot();
  await page.mouse.click(lines[0] + (lines[1] - lines[0]) / 3, zoomed.y - 9);
  await expect(page.locator(".section .receiver")).toHaveCount(2);
  await expectNothingRefused(page);
  // A taller window: the section drawn taller, its zoom kept.
  await page.setViewportSize({ width: 1_440, height: 1_000 });
  await expect.poll(foot).toBeGreaterThan(shortFoot + 1);
  expect(await gridXs()).toEqual(zoomedLines);
  expect(await onALine((await middles())[1])).toBeLessThan(1);
  const second = Number(await x(2).inputValue());
  expect(second).toBeGreaterThan(40);
  expect(second % 20).not.toBe(0);
});

test("a drawing erased: asked on the page, kept or erased, its folder gone and none open", async ({ page }) => {
  await beginDrawing(page, "erased");
  const drawing = page.getByRole("combobox", { name: "Drawing", exact: true });
  const erase = page.getByRole("button", { name: "Erase erased", exact: true });
  const asked = page.locator(".callout", { hasText: "Erase erased?" });
  // Asked under the toolbar, the section as large.
  const plot = page.locator(".section-plot");
  const before = (await plot.boundingBox())!;
  // Kept: the drawing stays open.
  await erase.click();
  await expect(asked).toContainText("This permanently erases the drawing, its records and its waves from data/modeling.");
  await expectAskedOnThePage(page, asked, plot, before);
  await asked.getByRole("button", { name: "Keep it" }).click();
  await expect(asked).toHaveCount(0);
  await expect(drawing).toHaveValue("erased");
  // Escape keeps it too, as it closes every question.
  await erase.click();
  await expect(asked).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(asked).toHaveCount(0);
  await expect(drawing).toHaveValue("erased");
  // Erased: none open, the drawings listed without it, its folder gone.
  await erase.click();
  await asked.getByRole("button", { name: "Erase the drawing" }).click();
  await expect(drawing).toHaveValue("");
  await expect(page.getByRole("button", { name: "Begin the drawing" })).toBeVisible();
  await expect(drawing.locator("option").filter({ hasText: /^erased$/ })).toHaveCount(0);
  await expect(erase).toHaveCount(0);
  expect(existsSync(new URL("../.e2e/data/modeling/erased", import.meta.url))).toBe(false);
});

test("a drawing that cannot be opened stays chosen, says why and can be erased", async ({ page, request }) => {
  const name = "unopened";
  const begun = await request.post(`${API_URL}/modeling/drawings`, { data: { name, start: null } });
  expect(begun.status(), await begun.text()).toBe(201);
  // Saved by an earlier PAC, too big to draw now: its open refused.
  const tooBig = "Too big to draw: 5 million cells, at most 4 million. Make the model smaller.";
  await page.route(`**/modeling/drawings/${name}`, (route) =>
    route.request().method() === "GET" ? route.fulfill({ status: 422, json: { detail: tooBig } }) : route.fallback(),
  );
  await page.goto("/modeling/drawing");
  const drawing = page.getByRole("combobox", { name: "Drawing", exact: true });
  await drawing.selectOption(name);

  await expect(page.locator(".callout", { hasText: `${name} could not be opened` })).toContainText(tooBig);
  await expect(drawing).toHaveValue(name);
  await expect(page.getByText(`Opening ${name}…`)).toHaveCount(0);
  // Erased from the page: none chosen, the drawings listed without it, its folder gone.
  await page.getByRole("button", { name: `Erase ${name}`, exact: true }).click();
  await page.locator(".callout", { hasText: `Erase ${name}?` }).getByRole("button", { name: "Erase the drawing" }).click();
  await expect(drawing).toHaveValue("");
  await expect(drawing.locator("option").filter({ hasText: new RegExp(`^${name}$`) })).toHaveCount(0);
  expect(existsSync(new URL(`../.e2e/data/modeling/${name}`, import.meta.url))).toBe(false);
  await page.unrouteAll({ behavior: "ignoreErrors" });
});

test("a surface drawn empties the cells above it and lifts the receivers and the shots onto it", async ({ page }) => {
  await beginDrawing(page, "surface");
  await expect(page.locator("canvas.picture")).toHaveCount(1);
  await placeProfile(page, 26, 2, 24);
  await tab(page, "Ground");

  // No surface: the section's top, every marker on it, the grid's cells all held.
  const flat = await standing(page);
  expect(flat.points).toBe(0);
  expect(new Set(flat.tips.map(({ reach }) => Math.round(reach)))).toHaveProperty("size", 1);
  expect(flat.tips[0].reach).toBeCloseTo(flat.tips[0].surface, 0);
  expect((await airRows(page)).every((rows) => rows === 0)).toBe(true);

  // A hill, its points clicked left to right and ended with Enter (the tool leaves).
  await tool(page, "Surface");
  const previewed = page.waitForResponse(
    (reply) => new URL(reply.url()).pathname.endsWith("/preview") && reply.request().postDataJSON().drawing.surface !== null,
  );
  for (const [fx, fz] of [
    [0.02, 0.4],
    [0.3, 0.3],
    [0.55, 0.2],
    [0.98, 0.45],
  ])
    await click(page, fx, fz);
  await expect(page.locator(".drawn-surface")).toHaveCount(0); // a draft until Enter
  await page.keyboard.press("Enter");
  await expect(page.locator(".drawn-surface")).toHaveCount(1);
  await expect(page.getByRole("button", { name: "Surface", exact: true })).toHaveAttribute("aria-pressed", "false");

  // The receivers and the shots stand on the surface as drawn, lower than on the section's top.
  const hill = await standing(page);
  hill.tips.forEach(({ reach, surface }, i) => {
    expect(reach).toBeCloseTo(surface, 0);
    expect(reach).toBeGreaterThan(flat.tips[i].reach + 20);
  });
  hill.stars.forEach(({ reach, surface }) => expect(Math.abs(reach - surface)).toBeLessThan(2.5));
  expect(new Set(hill.tips.map(({ reach }) => Math.round(reach))).size).toBeGreaterThan(5);

  // The cells above it are empty: in each column the rows above the first held cell, the surface's
  // depth to within a cell.
  const drawing = (await previewed).request().postDataJSON();
  const sampled: [number, number][] = (await (await previewed).json()).drawn_surface_m;
  const [spanStartM] = drawing.drawing.span_m;
  const [acrossM, downM] = drawing.drawing.cell_m;
  const depthAt = (xM: number) => {
    const after = sampled.findIndex(([sampledX]) => sampledX >= xM);
    if (after <= 0) return sampled[Math.max(after, 0)][1];
    const [[x0, d0], [x1, d1]] = [sampled[after - 1], sampled[after]];
    return d0 + ((xM - x0) * (d1 - d0)) / (x1 - x0);
  };
  await expect.poll(async () => (await airRows(page)).some((rows) => rows > 0)).toBe(true);
  const rows = await airRows(page);
  rows.forEach((air, column) => {
    expect(Math.abs(air - depthAt(spanStartM + column * acrossM) / downM)).toBeLessThanOrEqual(1);
  });
  expect(Math.max(...rows)).toBeGreaterThan(10);
  expect(Math.min(...rows)).toBeGreaterThan(0);
  await expectNothingRefused(page);
  await page.screenshot({ path: test.info().outputPath("surface.png") });

  // Its part of the Ground panel: the four points, smooth.
  const surfacePart = part(page, "Surface");
  const smooth = surfacePart.getByLabel("Smooth", { exact: true });
  await expect(surfacePart.getByLabel(/: x$/)).toHaveCount(4);
  await expect(smooth).toBeChecked();
  // The point typed deeper moves the surface; Escape lets go of it, a click on the surface takes it up
  // again, its handles on the section.
  const handles = page.locator(".section .handle");
  await expect(handles).toHaveCount(4);
  const second = surfacePart.getByLabel(/: depth$/).nth(1);
  const wasM = Number(await second.inputValue());
  await second.fill(String(wasM + 3));
  await second.press("Enter");
  await expect.poll(async () => (await standing(page)).tips[0].reach).not.toBeCloseTo(hill.tips[0].reach, 0);
  await second.blur();
  await page.keyboard.press("Escape");
  await expect(handles).toHaveCount(0);
  const drawnPoints = (await standing(page)).points;
  expect(drawnPoints).toBeGreaterThan(100);
  const box = (await page.getByRole("application").boundingBox())!;
  // A point of the surface in its first quarter, the clearest of the receivers and the shots that
  // stand on it (a click on one takes it up).
  const [nearX, nearY] = await page.evaluate(() => {
    const box = document.querySelector("svg[role=application]")!.getBoundingClientRect();
    const markersX = [...document.querySelectorAll(".section .receiver, .section .shot")].map((marker) => {
      const mark = marker.getBoundingClientRect();
      return mark.x + mark.width / 2 - box.x;
    });
    const clearance = ([x]: number[]) => Math.min(...markersX.map((markerX) => Math.abs(markerX - x)));
    const points = document.querySelector(".drawn-surface polyline.ink")!.getAttribute("points")!.split(" ");
    const [x, y] = points
      .slice(Math.floor(points.length / 50), Math.floor(points.length / 4))
      .map((point) => point.split(",").map(Number))
      .reduce((clearest, point) => (clearance(point) > clearance(clearest) ? point : clearest));
    return [box.x + x, box.y + y];
  });
  expect(nearX).toBeGreaterThan(box.x);
  await page.mouse.click(nearX, nearY);
  await expect(handles).toHaveCount(4);

  // The tool of the points adds one at a click near the surface (selected, its row marked), Delete
  // removes it.
  await tool(page, "Add points");
  await page.mouse.click(nearX + 30, nearY);
  await expect(surfacePart.getByLabel(/: x$/)).toHaveCount(5);
  await expect(handles).toHaveCount(5);
  await expect(surfacePart.locator("tr.chosen")).toHaveCount(1);
  await page.keyboard.press("Delete");
  await expect(surfacePart.getByLabel(/: x$/)).toHaveCount(4);
  await tool(page, "Select and move");

  // Straight: the surface sampled through its points only; smooth again: sampled finely (the switch
  // a chip, its label clicked).
  const chip = surfacePart.locator("label.chip", { hasText: "Smooth" });
  await chip.click();
  await expect(smooth).not.toBeChecked();
  await expect.poll(async () => (await standing(page)).points).toBeLessThan(10);
  await chip.click();
  await expect(smooth).toBeChecked();
  await expect.poll(async () => (await standing(page)).points).toBeGreaterThan(100);

  // Removed: the section's top again, the markers back on it, every cell held; undone: the surface.
  await surfacePart.getByRole("button", { name: "Remove the surface" }).click();
  await expect(page.locator(".drawn-surface")).toHaveCount(0);
  const back = await standing(page);
  back.tips.forEach(({ reach }, i) => expect(reach).toBeCloseTo(flat.tips[i].reach, 0));
  await expect.poll(async () => (await airRows(page)).every((air) => air === 0)).toBe(true);
  await page.keyboard.press("Control+z");
  await expect(page.locator(".drawn-surface")).toHaveCount(1);
});

test("keys typed in a field while an interface is drawn go to the field, the draft kept", async ({ page }) => {
  await beginDrawing(page, "draft-keys");
  await tool(page, "Surface");
  await click(page, 0.2, 0.3);
  await click(page, 0.5, 0.3);
  const points = page.locator(".section .draft circle");
  await expect(points).toHaveCount(2);

  const name = layersOf(page).getByLabel("The half-space's name");
  await name.click();
  await name.press("End");
  await name.press("Backspace");
  await name.press("Enter");

  await expect(name).toHaveValue("half-spac");
  await expect(points).toHaveCount(2);
  await expect(page.locator(".drawn-surface")).toHaveCount(0);
});

test("a shape is drawn by the left button alone", async ({ page }) => {
  await beginDrawing(page, "right-button");
  await tool(page, "Circle");
  const centre = await at(page, 0.5, 0.45);
  const edge = await at(page, 0.575, 0.45);
  await page.mouse.move(centre.x, centre.y);
  await page.mouse.down({ button: "right" });
  await page.mouse.move(edge.x, edge.y, { steps: 4 });
  await page.mouse.up({ button: "right" });

  await expect(shapesOf(page).getByRole("listitem")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Circle", exact: true })).toHaveAttribute("aria-pressed", "true");
});

test("a right press takes a receiver away at once; the pointer's drag on the ground moves the view, the receivers kept", async ({
  page,
}) => {
  await beginDrawing(page, "right-click");
  await placeProfile(page, 44, 2, 6);
  await tool(page, "Receivers");
  const receivers = page.locator(".section .receiver");
  const middleOf = async (index: number) => {
    const box = (await receivers.nth(index).boundingBox())!;
    return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
  };
  const first = await middleOf(0);
  await page.mouse.move(first.x, first.y);
  await page.mouse.down({ button: "right" });
  await expect(receivers).toHaveCount(5);
  await page.mouse.up({ button: "right" });

  // Zoomed in by the wheel about a receiver (room to move, the row in view), then dragged right
  // with the pointer from the ground under it: the view moved with the pointer, the receivers kept.
  const kept = await middleOf(0);
  await page.mouse.move(kept.x, kept.y);
  await page.mouse.wheel(0, -400);
  await tool(page, "Select and move");
  const at = await middleOf(0);
  const from = { x: at.x, y: at.y + 40 };
  await pointerDrag(page, page.getByRole("application", { name: "The section" }), from, { x: from.x + 60, y: from.y });
  await expect(receivers).toHaveCount(5);
  expect(Math.abs((await middleOf(0)).x - (at.x + 60))).toBeLessThan(2);
});

test("the shot's mesh and domain are asked one at a time, the latest edit next", async ({ page }) => {
  await beginDrawing(page, "one-at-a-time");
  await placeProfile(page, 26, 2, 24);
  await tab(page, "Ground");
  // Each mesh and domain asked held until let go: the half-space's name each asked with.
  const asked: Record<"mesh" | "domain", string[]> = { mesh: [], domain: [] };
  let release = () => {};
  const released = new Promise<void>((resolve) => (release = resolve));
  for (const kind of ["mesh", "domain"] as const)
    await page.route(
      (url) => url.pathname.endsWith(`/${kind}`),
      async (route) => {
        asked[kind].push(JSON.stringify(route.request().postDataJSON()));
        await released;
        await route.continue();
      },
    );
  const name = layersOf(page).getByLabel("The half-space's name");
  await name.fill("first");
  await name.blur();
  await page.getByRole("button", { name: "Show the mesh" }).click();
  await expect.poll(() => asked.mesh.length).toBe(1);
  await expect.poll(() => asked.domain.length).toBe(1);

  // Edits a while apart, the first answers still to come: nothing more asked meanwhile.
  for (const typed of ["second", "third"]) {
    await name.fill(typed);
    await name.blur();
    await page.waitForTimeout(800);
  }
  expect(asked.mesh).toHaveLength(1);
  expect(asked.domain).toHaveLength(1);

  // The answers in: the latest edit asked, the one between never.
  release();
  await expect.poll(() => asked.mesh.length).toBe(2);
  await expect.poll(() => asked.domain.length).toBe(2);
  for (const kind of ["mesh", "domain"] as const) {
    expect(asked[kind][1]).toContain('"third"');
    expect(asked[kind].join()).not.toContain('"second"');
  }
});

test("Ctrl+S saves nothing while the drawing's profile is modeled", async ({ page }) => {
  await beginDrawing(page, "held-model");
  await placeProfile(page, 26, 2, 24);
  // The profile's modeling answered running, never ending.
  const job = { id: "e2e-held", kind: "modeling", target: "held-model", state: "running", stopping: false };
  const answered = { ...job, completed: 0, total: 2, elapsed_s: null, error: null, errors: [] };
  await page.route("**/jobs/modeling", (route) => route.fulfill({ status: 202, json: answered }));
  await page.route("**/jobs/e2e-held", (route) => route.fulfill({ json: answered }));
  let saves = 0;
  await page.route("**/modeling/drawings/held-model/save", (route) => {
    saves += 1;
    return route.continue();
  });
  await page.getByRole("button", { name: "Model", exact: true }).click();
  await expect(page.getByText("Saved", { exact: true })).toBeVisible();
  const modeledWith = saves;

  await tab(page, "Ground");
  const vs = layersOf(page).getByRole("spinbutton", { name: "Vs", exact: true });
  await vs.fill("450");
  await vs.press("Enter");
  await vs.blur();
  await page.keyboard.press("Control+s");
  await page.waitForTimeout(500);

  expect(saves).toBe(modeledWith);
  await page.unrouteAll({ behavior: "ignoreErrors" });
});

test("the water table: the soils' only, blue under the surface, its refusals said", async ({ page }) => {
  await beginDrawing(page, "water");
  const made = layersOf(page).getByLabel("What it is made of");
  const waterTool = page.getByRole("button", { name: "Water table", exact: true });
  const waterPart = part(page, "Water table");

  // An elastic ground is dry: no tool, no part.
  await expect(waterTool).toBeDisabled();
  await expect(waterTool).toHaveAttribute("data-tip", /Needs a soil layer or shape/);
  await expect(waterPart).toHaveCount(0);
  // A soil chosen: it needs one; the tool and the part offer themselves.
  await made.selectOption("soil");
  await expect(page.locator(".run-issue").first()).toContainText("a water table");
  await expectNothingRefused(page);
  await expect(waterTool).toBeEnabled();
  await page.keyboard.press("Escape");
  await expect(waterPart).toContainText("None drawn. A soil needs one.");

  // The surface first, a slope, then the water table from its part's button, under it.
  await tool(page, "Surface");
  await click(page, 0, 0.08);
  await click(page, 1, 0.2);
  await page.keyboard.press("Enter");
  await expect(page.locator(".drawn-surface")).toHaveCount(1);
  await waterPart.getByRole("button", { name: "Draw the water table" }).click();
  await expect(waterTool).toHaveAttribute("aria-pressed", "true");
  for (const [fx, fz] of [
    [0, 0.5],
    [0.5, 0.55],
    [1, 0.6],
  ])
    await click(page, fx, fz);
  await page.keyboard.press("Enter");
  await expect(page.locator(".water-table")).toHaveCount(1);
  await expectNothingRefused(page);
  // The soil still coloured as its type over the grid it now has, the water table in the legend.
  await expect(page.locator(".section .parts > g > polygon")).toHaveCount(1);
  await expect(page.locator(".section .plot-legend")).toContainText("Water table");

  // Blue, solid in the soil, with its ▽ at the left; the grid is the soil's, read from the water
  // table.
  await expect(page.locator(".water-table.chosen")).toHaveCount(1);
  await page.keyboard.press("Escape");
  const water = page.locator(".water-table .ink");
  await expect(water).toHaveCSS("stroke", "rgb(42, 120, 214)");
  await expect(water).toHaveCSS("stroke-dasharray", "none");
  await expect(page.locator(".water-mark")).toHaveCount(1);
  const mark = (await page.locator(".water-mark").boundingBox())!;
  const frame = (await page.getByRole("application").boundingBox())!;
  expect(mark.x - frame.x).toBeLessThan(62 + 40); // at the plot's left
  await page.locator(".section-card").screenshot({ path: test.info().outputPath("surface-and-water-table.png") });
  await page.screenshot({ path: test.info().outputPath("water.png") });

  // A point typed where the water table is steeper than 1 in 4: the server's reason atop the
  // ground's tab, counted on the run bar, nothing over the drawing; from another tab, the run bar's
  // button opens it, in view. Undone, the drawing is whole again.
  const points = waterPart.getByLabel(/: x$/);
  await expect(points).toHaveCount(3);
  await points.nth(1).fill("1.5");
  await points.nth(1).press("Enter");
  await expect(tabRefusals(page)).toContainText("The steepest allowed is 1 in 4");
  const toFix = page.getByRole("button", { name: "1 value to fix" });
  await expect(toFix).toBeVisible();
  await expect(page.locator(".section-card .callout")).toHaveCount(0);
  await tab(page, "Profile");
  await expect(tabRefusals(page)).toHaveCount(0);
  await toFix.click();
  await expect(page.getByRole("tab", { name: "Ground", exact: true })).toHaveAttribute("aria-selected", "true");
  await expect(tabRefusals(page)).toBeInViewport();
  await page.locator("body").click({ position: { x: 5, y: 5 } });
  await page.keyboard.press("Control+z");
  await expectNothingRefused(page);

  // A soil made elastic again: the water table is the soils' only, the part stays to remove it.
  await made.selectOption("elastic");
  await expect(tabRefusals(page)).toContainText("The water table is only for soils");
  await expect(waterTool).toBeDisabled();
  await waterPart.getByRole("button", { name: "Remove the water table" }).click();
  await expectNothingRefused(page);
  await expect(page.locator(".water-table")).toHaveCount(0);
  await expect(page.locator(".water-mark")).toHaveCount(0);
  await expect(waterPart).toHaveCount(0);
});

test("soils lie on top, elastic below: no soil offered under elastic, the water table dashed under the soils", async ({ page }) => {
  await beginDrawing(page, "rule");
  const layers = layersOf(page);
  const made = (row: Locator) => row.getByLabel("What it is made of");
  // The half-space split in two at mid-depth: the lower half, under the elastic upper, may not be
  // a soil.
  await layers.getByRole("button", { name: "Split half-space", exact: true }).click();
  const [upper, lower] = [layers.locator("li.part").nth(0), layers.locator("li.part").nth(1)];
  await expect(lower.getByRole("option", { name: "Soil (elastic above)" })).toBeDisabled();
  await expect(upper.getByRole("option", { name: "Soil", exact: true })).toBeEnabled();
  // The upper a soil: the lower may follow it, and then the upper may not turn elastic over it.
  await made(upper).selectOption("soil");
  await expect(lower.getByRole("option", { name: "Soil", exact: true })).toBeEnabled();
  await made(lower).selectOption("soil");
  await expect(upper.getByRole("option", { name: "Elastic (soil below)" })).toBeDisabled();
  await made(lower).selectOption("elastic");

  // The water table drawn under the soil, in the elastic half: dashed, the elastic staying dry.
  await part(page, "Water table").getByRole("button", { name: "Draw the water table" }).click();
  await click(page, 0, 0.8);
  await click(page, 1, 0.8);
  await page.keyboard.press("Enter");
  await expect(page.locator(".water-table.dry")).toHaveCount(1);
  await expect(page.locator(".water-table.dry .ink")).toHaveCSS("stroke-dasharray", "8px, 5px");
  await expectNothingRefused(page);
  // Each part filled as its row's swatch: the soil in its type's colour, the elastic half in its Vs.
  const fills = page.locator(".section .parts > g > polygon");
  await expect(fills).toHaveCount(2);
  for (const [i, row] of [upper, lower].entries()) {
    const swatch = await row.locator(".swatch").evaluate((element) => getComputedStyle(element).backgroundColor);
    await expect(fills.nth(i)).toHaveCSS("fill", swatch);
  }
  // The legend names the lines drawn: the water table only dashed, all of it under the soil.
  await expect(page.locator(".section .plot-legend > span")).toHaveText(["Sand", "Water table under the soils"]);
  await page.locator(".section-card").screenshot({ path: test.info().outputPath("soil-over-elastic.png") });
});

test("each layer's swatch in its colour on the section, in every view shown", async ({ page }) => {
  await beginDrawing(page, "swatch-views");
  const layers = layersOf(page);
  await layers.getByRole("button", { name: "Split half-space", exact: true }).click();
  const rows = [layers.locator("li.part").nth(0), layers.locator("li.part").nth(1)];
  // Every property apart: the layer slower and lighter than the half-space under it, each value
  // typed in an order its Vp/Vs check takes.
  const typed: [Locator, string, string][] = [
    [rows[0], "Vs", "250"],
    [rows[0], "Vp", "500"],
    [rows[0], "Density", "1600"],
    [rows[1], "Vp", "1000"],
    [rows[1], "Vs", "500"],
    [rows[1], "Density", "2100"],
  ];
  for (const [row, field, value] of typed) {
    const box = row.getByRole("spinbutton", { name: field, exact: true });
    await box.fill(value);
    await box.press("Enter");
  }
  await expectNothingRefused(page);
  // Each layer's middle, as the pointer reads it, then seen with no pointer over it.
  const middles = [await at(page, 0.537, 0.263), await at(page, 0.537, 0.763)];
  const readout = page.locator(".section .plot-readout");
  for (const [i, shearVelocity] of ["250", "500"].entries()) {
    await page.mouse.move(middles[i].x, middles[i].y);
    await expect(readout).toContainText(`Vs ${shearVelocity} m/s`);
  }
  await page.mouse.move(0, 0);
  const views = page.getByRole("group", { name: "Shown" });
  const bar = page.locator(".section .colour-bar text.axis");
  const swatchOf = async (row: Locator) =>
    channelsOf(await row.locator(".swatch").evaluate((element) => getComputedStyle(element).backgroundColor));
  for (const [view, label] of [
    ["Vp", "Vp (m/s)"],
    ["Density", "Density (kg/m³)"],
    ["Vs", "Vs (m/s)"],
  ]) {
    await views.getByRole("button", { name: view, exact: true }).click();
    await expect(bar).toHaveText(label);
    for (const [i, row] of rows.entries()) {
      await expect
        .poll(async () => apart(await shownAt(page, middles[i].x, middles[i].y), await swatchOf(row)), { message: `${view}, part ${i + 1}` })
        .toBeLessThanOrEqual(SAME_COLOUR_STEPS);
    }
  }
});

test("a view left while its picture is asked never shows it, the view chosen after it comes", async ({ page }) => {
  await beginDrawing(page, "view-left");
  const views = page.getByRole("group", { name: "Shown" });
  const bar = page.locator(".section .colour-bar text.axis");
  await views.getByRole("button", { name: "Vp", exact: true }).click();
  await expect(bar).toHaveText("Vp (m/s)");
  // Density's and Vs's pictures held, each until let go.
  const held = new Map<string, () => void>();
  await page.route(/\/modeling\/drawings\/[^/]+\/preview\?shown=(density|shear_velocity)$/, async (route) => {
    await new Promise<void>((resolve) => held.set(new URL(route.request().url()).searchParams.get("shown") ?? "", resolve));
    await route.continue();
  });
  const densityAsked = page.waitForRequest(/\/preview\?shown=density$/);
  await views.getByRole("button", { name: "Density", exact: true }).click();
  await densityAsked;
  await views.getByRole("button", { name: "Vs", exact: true }).click();

  // Density answers once Vs is chosen: not shown, Vs asked after it.
  const densityAnswered = page.waitForResponse(/\/preview\?shown=density$/);
  held.get("density")?.();
  await densityAnswered;
  await expect.poll(() => held.has("shear_velocity")).toBe(true);
  await expect(bar).toHaveText("Vp (m/s)");
  held.get("shear_velocity")?.();
  await expect(bar).toHaveText("Vs (m/s)");
});

test("a soil drawing's soils kept filled on leaving their view, until the view asked comes", async ({ page }) => {
  await beginDrawing(page, "soils-kept");
  const layers = layersOf(page);
  await layers.getByLabel("What it is made of").selectOption("soil");
  await layers.getByLabel("Soil type").selectOption("clay");
  const fills = page.locator(".section .parts > g > polygon");
  await expect(fills).toHaveAttribute("fill", "#64252D");
  const views = page.getByRole("group", { name: "Shown" });
  await expect(views.getByRole("button", { name: "Soils" })).toHaveAttribute("aria-pressed", "true");
  // The Vs view asked, its answer held: the soils' picture still shown, their fills and legend
  // with it.
  let answer!: () => void;
  const held = new Promise<void>((resolve) => (answer = () => resolve()));
  await page.route(/\/modeling\/drawings\/[^/]+\/preview\b/, async (route) => {
    await held;
    await route.continue();
  });
  await views.getByRole("button", { name: "Vs" }).click();
  await expect(views.getByRole("button", { name: "Vs" })).toHaveAttribute("aria-pressed", "true");
  await expect(fills).toHaveAttribute("fill", "#64252D");
  await expect(page.locator(".section .plot-legend")).toHaveText("Clay");
  // Answered: the soil's Vs, none in its cells without a water table, no fill over them.
  answer();
  await expect(fills).toHaveCount(0);
});

/** A 25 Hz Ricker's samples as a person's file holds them: time (s) and amplitude, a sample a line,
 * from 80 ms before its time zero (its peak). */
const RICKER_FILE = Array.from({ length: 320 }, (_, i) => {
  const timeS = -0.08 + i * 5e-4;
  const phase = (Math.PI * 25 * timeS) ** 2;
  return `${timeS.toFixed(6)} ${((1 - 2 * phase) * Math.exp(-phase)).toPrecision(9)}\n`;
}).join("");

/** The file `name` holding `text` given to the file field `field`, as a person picks one. */
const give = (field: Locator, name: string, text: string) =>
  field.evaluate(
    (input: HTMLInputElement, [name, text]) => {
      const files = new DataTransfer();
      files.items.add(new File([text], name));
      input.files = files.files;
      input.dispatchEvent(new Event("change", { bubbles: true }));
    },
    [name, text],
  );

test("the source: a sinusoid, and a file given kept beside the drawing, both plotted", async ({ page }) => {
  await beginDrawing(page, "source");
  await tab(page, "Profile");
  const source = part(page, "Source");
  const wavelet = page.getByLabel("The source's wavelet");

  // A sinusoid: its frequency and its cycles, sigpipe's defaults; its band a third of its
  // frequency either side, its time zero at its middle (under the plots, in their legends).
  await page.getByLabel("Function").selectOption("sinusoid");
  await expect(source.getByLabel("Frequency")).toHaveValue("30");
  await expect(source.getByLabel("Cycles")).toHaveValue("3");
  await expect(wavelet).toContainText(/Band 20(\.0)? to 40(\.0)? Hz/);
  await expect(wavelet).toContainText(/Time zero at its peak/);
  await expect.poll(() => curved(wavelet.locator("canvas").first())).toBeGreaterThan(0.005);
  await source.getByLabel("Cycles").fill("6");
  await source.getByLabel("Cycles").press("Enter");
  await expect(wavelet).toContainText(/Band 25(\.0)? to 35(\.0)? Hz/);
  const file = await profileFile(page);
  await expect(file).toHaveValue(/"kind": "sinusoid",\n\s+"frequency_hz": 30,\n\s+"cycle_count": 6/);
  await source.screenshot({ path: test.info().outputPath("source-sinusoid.png") });

  // From a file: the profile's wavelet kept until one is given; then the file kept in the drawing's
  // folder as wavelet.txt, its plot read there.
  await page.getByLabel("Function").selectOption("file");
  await expect(source).toContainText("Two columns: time (s) and amplitude");
  await expect(file).toHaveValue(/"kind": "sinusoid"/);
  const kept = page.waitForResponse((reply) => reply.url().includes("/wavelet_file?name=pulse.txt"));
  await give(page.getByLabel("The wavelet's file"), "pulse.txt", RICKER_FILE);
  expect((await kept).status()).toBe(200);
  await expect(source).toContainText("The profile reads wavelet.txt in the drawing's folder, kept from pulse.txt.");
  await expect(page.getByLabel("Function")).toHaveValue("file");
  await expect(wavelet).toContainText(/Band 12(\.0)? to 40\.9 Hz/);
  await expect(wavelet).toContainText("Time zero at its peak, 80 ms after its onset");
  await expect.poll(() => curved(wavelet.locator("canvas").first())).toBeGreaterThan(0.005);
  await expect(file).toHaveValue(/"kind": "file",\n\s+"path": "wavelet.txt"/);

  // A file sigpipe refuses: its sentence under the button, the file before kept.
  await give(page.getByLabel("The wavelet's file"), "mine.csv", "0,1\n0.002,2\n0.001,3\n");
  await expect(source.getByRole("alert")).toHaveText(
    "The times in the wavelet file mine.csv must increase. Got 0.002 s then 0.001 s.",
  );
  await expect(source).toContainText("The profile reads wavelet.txt in the drawing's folder");
  await expectNothingRefused(page);
  await source.screenshot({ path: test.info().outputPath("source-file.png") });

  // Saved and opened again: the file the profile names.
  await page.getByRole("button", { name: "Save", exact: true }).click();
  await expect(page.getByText("Saved", { exact: true })).toBeVisible();
  await page.reload();
  await tab(page, "Profile");
  await expect(page.getByLabel("Function")).toHaveValue("file");
  await expect(wavelet).toContainText("80 ms after its onset");
});

test("a shot and a receiver dragged down stay on the surface, moved along it only: no depth anywhere", async ({
  page,
}) => {
  await beginDrawing(page, "on top");
  await placeProfile(page, 26, 2, 24);

  // The first shot, a rule's (its end shot, at 24 m), dragged 60 px down and 30 px on: the shots
  // placed by hand, that one further along the surface.
  const star = (await page.locator(".section .shot").first().boundingBox())!;
  const [starX, starY] = [star.x + star.width / 2, star.y + star.height / 2];
  await page.mouse.move(starX, starY);
  await page.mouse.down();
  await page.mouse.move(starX + 30, starY + 60, { steps: 6 });
  await page.mouse.up();
  const shots = part(page, /^Shots, /);
  await expect(shots.getByRole("button", { name: "By hand", exact: true })).toHaveAttribute("aria-pressed", "true");
  await expect.poll(async () => Number(await shots.getByLabel(/: x$/).first().inputValue())).toBeGreaterThan(25);

  // The fifth receiver dragged 40 px straight down: where it was, the row kept.
  const tip = (await page.locator(".section .receiver").nth(4).boundingBox())!;
  const [tipX, tipY] = [tip.x + tip.width / 2, tip.y + tip.height / 2];
  await page.mouse.move(tipX, tipY);
  await page.mouse.down();
  await page.mouse.move(tipX, tipY + 40, { steps: 5 });
  await page.mouse.up();

  // Every mark on the surface; no depth to type, none in the profile's file.
  const placed = await standing(page);
  [...placed.stars, ...placed.tips].forEach(({ reach, surface }) => expect(Math.abs(reach - surface)).toBeLessThan(1.5));
  const receivers = part(page, /^Receivers, /);
  await expect(receivers.getByLabel(/: x$/).nth(4)).toHaveValue("34");
  await expect(receivers.getByLabel(/: depth$/)).toHaveCount(0);
  await expect(shots.getByLabel(/: depth$/)).toHaveCount(0);
  const file = await profileFile(page);
  await expect(file).toHaveValue(/"count": 24,\n\s+"spacing_m": 2,\n\s+"depths_m": null/);
  await expect(file).toHaveValue(/"positions_m": \[[^\]]*\],\n\s+"times_s": null,\n\s+"depths_m": null/);
  await expectNothingRefused(page);
});

test("the chosen shot's domain whole around the model: C-PML's layers hatched around the ground its run computes, that ground faded past the model's frame, all of it in view zoomed out; Stacey's and free edges on the frame's sides", async ({
  page,
}) => {
  await beginDrawing(page, "domain");
  // A ground of one material: its colour bar that colour alone, its value written once.
  const bar = page.locator(".section .colour-bar");
  await expect(bar.locator(".tick")).toHaveText(["400"]);
  await expect(bar.locator("rect.key")).not.toHaveAttribute("fill", /^url\(/);
  // None until the profile has its receivers and a shot, which the run bar asks for: nothing wrong
  // said, no domain drawn.
  await expect(page.getByText("Needs two receivers and a shot")).toBeVisible();
  await page.waitForTimeout(1_000); // a domain would be asked by now
  await expectNothingRefused(page);
  await expect(page.locator(".domain")).toHaveCount(0);
  await expect(page.locator(".domain-mark")).toHaveCount(0); // none named in the legend
  const answered = page.waitForResponse((reply) => reply.url().endsWith("/domain") && reply.ok());
  await placeProfile(page, 26, 2, 24);
  await answered;
  await expectNothingRefused(page);
  await expect(page.locator(".domain .outline")).toHaveCount(2); // its halo and its ink
  const bands = page.locator(".domain .band");
  await expect(bands).toHaveCount(3); // a side each, and along its bottom
  await expect(page.locator(".domain .absorbing-edges")).toHaveCount(0);
  // The legend names what the view holds of the domain: the first view the model's, none of it.
  const named = page.locator(".section .plot-legend > span:has(.domain-mark)");
  await expect(named).toHaveCount(0);
  const drawnAs = (mark: Locator) =>
    mark.evaluate((one) => {
      const style = getComputedStyle(one);
      return [style.stroke, style.strokeDasharray, style.strokeWidth, style.fill, style.fillOpacity];
    });
  // C-PML's layers a hatched space (as absorbing layers are drawn), light under the mesh's lines.
  const [bandFill] = (await drawnAs(bands.first())).slice(3);
  expect(bandFill).toMatch(/^url\("?#modeling-c-pml"?\)$/);
  const hatchGround = await page.locator("pattern#modeling-c-pml rect").evaluate((rect) => getComputedStyle(rect).fillOpacity);
  expect(Number(hatchGround)).toBeLessThan(0.5);
  await expect(page.locator("#modeling-absorbing, .absorbing-hatch")).toHaveCount(0);

  // C-PML's layers lie from the outline in to the model's frame's sides (no station stands on
  // them), never inside it, and along the outline's bottom between them, from deeper than the
  // model; the ground between them and the frame, under the model, its run's, faded. The domain
  // closed along its bottom, past the plot's at first: the first view the model's. Points of the
  // svg (px): y down.
  const pointsOf = (points: string | null) => points!.split(" ").map((point) => point.split(",").map(Number));
  const xs = (points: number[][]) => points.map(([x]) => x);
  const ys = (points: number[][]) => points.map(([, y]) => y);
  const boxOf = async (rect: Locator) => {
    const [x, y, width, height] = await Promise.all(
      ["x", "y", "width", "height"].map(async (name) => Number(await rect.getAttribute(name))),
    );
    return { left: x, top: y, right: x + width, bottom: y + height };
  };
  const frameRect = page.locator(".section rect.frame");
  const frame = await boxOf(frameRect);
  const plotBox = await boxOf(page.locator(".section rect.plot-frame"));
  const [leftBand, rightBand, bottomBand] = await Promise.all(
    [0, 1, 2].map(async (index) => pointsOf(await bands.nth(index).getAttribute("points"))),
  );
  const outline = page.locator(".domain .outline").last();
  const outlinePoints = pointsOf(await outline.getAttribute("points"));
  const outlineBottom = Math.max(...ys(outlinePoints));
  expect(Math.abs(Math.max(...xs(leftBand)) - frame.left)).toBeLessThan(1);
  expect(Math.abs(Math.min(...xs(rightBand)) - frame.right)).toBeLessThan(1);
  expect(Math.abs(Math.min(...xs(leftBand)) - Math.min(...xs(outlinePoints)))).toBeLessThan(1);
  expect(Math.abs(Math.max(...xs(rightBand)) - Math.max(...xs(outlinePoints)))).toBeLessThan(1);
  expect(Math.min(...xs(outlinePoints))).toBeLessThan(frame.left - 5);
  expect(Math.abs(Math.min(...xs(bottomBand)) - frame.left)).toBeLessThan(1);
  expect(Math.abs(Math.max(...xs(bottomBand)) - frame.right)).toBeLessThan(1);
  expect(Math.min(...ys(bottomBand))).toBeGreaterThan(frame.bottom + 5);
  for (const band of [leftBand, rightBand, bottomBand]) expect(Math.abs(Math.max(...ys(band)) - outlineBottom)).toBeLessThan(1);
  const [outlineStart, outlineEnd] = [outlinePoints[0], outlinePoints[outlinePoints.length - 1]];
  expect(Math.hypot(outlineStart[0] - outlineEnd[0], outlineStart[1] - outlineEnd[1])).toBeLessThan(1); // closed
  expect(outlineBottom).toBeGreaterThan(plotBox.bottom);
  const past = page.locator(".section g.past-model");
  await expect(past).toHaveCount(1);
  expect(Number(await past.evaluate((ground) => getComputedStyle(ground).opacity))).toBeLessThan(1);
  const below = await boxOf(past.locator(":scope > g > rect"));
  expect(Math.abs(below.left - frame.left)).toBeLessThan(1);
  expect(Math.abs(below.right - frame.right)).toBeLessThan(1);
  expect(Math.abs(below.top - frame.bottom)).toBeLessThan(1);
  expect(Math.abs(below.bottom - Math.min(...ys(bottomBand)))).toBeLessThan(1);

  // At true scale (its switch at the head's right, the exaggeration then 1×), zoomed out as far as
  // it goes: the whole domain in view, its layers around the model and its bottom.
  const scale = page.locator(".section-card .card-head").getByRole("button", { name: /^True scale/ });
  await scale.click();
  await expect(scale).toHaveText("True scale 1×");
  const box = (await page.getByRole("application").boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + 60);
  for (let wheel = 0; wheel < 4; wheel += 1) {
    await page.mouse.wheel(0, 900);
    await page.waitForTimeout(100);
  }
  // Its outline in sight, off the plot's frame.
  for (const [x, y] of pointsOf(await outline.getAttribute("points"))) {
    expect(x).toBeGreaterThan(plotBox.left + 2);
    expect(x).toBeLessThan(plotBox.right - 2);
    expect(y).toBeLessThan(plotBox.bottom - 2);
  }
  // In view, each named, beside a piece of it drawn as on the section: under the model, the
  // ground its run computes, the waves reaching deeper than the model.
  await expect(named).toHaveText(["Mesh outer edge", "C-PML absorbing layers", "Ground beyond the model"]);
  for (const kind of ["outline", "band"])
    expect(await drawnAs(page.locator(`.domain-mark .${kind}`))).toEqual(await drawnAs(page.locator(`.domain .${kind}`).last()));
  await page.locator(".section-card").screenshot({ path: test.info().outputPath("domain.png") });

  // Under Stacey's condition: no layer, the outline on the frame's sides (px off them, once the
  // server has answered), its edges but the surface marked.
  const offTheFrame = async () => {
    const [sides, shown] = [xs(pointsOf(await outline.getAttribute("points"))), await boxOf(frameRect)];
    return Math.max(Math.abs(Math.min(...sides) - shown.left), Math.abs(Math.max(...sides) - shown.right));
  };
  await tab(page, "SPECFEM2D");
  await page.getByRole("button", { name: "Stacey", exact: true }).click();
  await expect(page.locator(".domain .absorbing-edges")).toHaveCount(1);
  await expect(bands).toHaveCount(0);
  await expect(named).toHaveText(["Mesh outer edge", "Stacey absorbing edges", "Ground beyond the model"]);
  await expect.poll(offTheFrame).toBeLessThan(1);
  expect(await drawnAs(page.locator(".domain-mark .absorbing-edges"))).toEqual(await drawnAs(page.locator(".domain .absorbing-edges").first()));
  await page.locator(".section-card").screenshot({ path: test.info().outputPath("domain-stacey.png") });
  // Free edges: the outline alone, on the frame's sides.
  await page.getByRole("button", { name: "Free", exact: true }).click();
  await expect(page.locator(".domain .absorbing-edges")).toHaveCount(0);
  await expect(bands).toHaveCount(0);
  await expect(page.locator(".domain .outline")).toHaveCount(2);
  await expect(named).toHaveText(["Mesh outer edge", "Ground beyond the model"]);
  await expect.poll(offTheFrame).toBeLessThan(1);

  // A click on the other shot chooses it: its own run's domain asked, over the model's frame as
  // the first's (each shot's run covers the model whole).
  const firstXs = xs(pointsOf(await outline.getAttribute("points")));
  await tool(page, "Select and move");
  const asked = page.waitForResponse(
    (reply) => reply.url().endsWith("/domain") && reply.ok() && JSON.parse(reply.request().postData() ?? "{}").shot === 1,
  );
  const star = (await page.locator(".section .shot").nth(1).boundingBox())!;
  await page.mouse.click(star.x + star.width / 2, star.y + star.height / 2);
  await expect(page.locator(".section .shot").nth(1)).toHaveClass(/chosen/);
  await asked;
  await expect(page.locator(".section .domain")).toHaveAttribute("aria-label", /^Shot 2's domain/);
  const secondXs = xs(pointsOf(await outline.getAttribute("points")));
  expect(Math.min(...secondXs)).toBeCloseTo(Math.min(...firstXs), 0);
  expect(Math.max(...secondXs)).toBeCloseTo(Math.max(...firstXs), 0);
  await expectNothingRefused(page);
});

test("a receiver on the model's side: the ground its run computes past that side and under the model faded and named, its mesh over it and over C-PML's hatch, all of it in view zoomed out", async ({
  page,
  request,
}) => {
  // The blank drawing, its first receiver on the model's left side, saved by PAC's route, then
  // opened: its run's layers begin an element past that side, at the right one.
  const name = "edge";
  const begun = await request.post(`${API_URL}/modeling/drawings`, { data: { name, start: null } });
  expect(begun.status(), await begun.text()).toBe(201);
  const { drawing, profile } = await begun.json();
  profile.receivers = { positions_m: null, count: 10, spacing_m: 1, depths_m: null };
  profile.shots = { ...profile.shots, positions_m: [5, 60] };
  const saved = await request.post(`${API_URL}/modeling/drawings/${name}/save`, { data: { drawing, profile, shot: 0 } });
  expect(saved.status(), await saved.text()).toBe(204);
  const answered = page.waitForResponse((reply) => reply.url().endsWith("/domain") && reply.ok());
  await page.goto("/modeling/drawing");
  await page.getByRole("combobox", { name: "Drawing", exact: true }).selectOption(name);
  await answered;
  await expectNothingRefused(page);

  // Past the model's left side, from where C-PML's layers begin to the frame, its end column; under
  // its bottom, across from there to the right side: both faded, named in the legend. Points of the
  // svg (px): y down.
  const bands = page.locator(".domain .band");
  await expect(bands).toHaveCount(3);
  const numbers = (one: Locator, names: string[]) => Promise.all(names.map(async (named) => Number(await one.getAttribute(named))));
  const [frameLeft, frameTop, frameWidth, frameHeight] = await numbers(page.locator(".section rect.frame"), ["x", "y", "width", "height"]);
  const pointsOf = async (polygon: Locator) =>
    (await polygon.getAttribute("points"))!.split(" ").map((point) => point.split(",").map(Number));
  const leftBand = await pointsOf(bands.first());
  const bottomBand = await pointsOf(bands.last());
  const layersBegin = Math.max(...leftBand.map(([x]) => x));
  expect(layersBegin).toBeLessThan(frameLeft - 2);
  const past = page.locator(".section g.past-model");
  await expect(past).toHaveCount(1);
  expect(Number(await past.evaluate((ground) => getComputedStyle(ground).opacity))).toBeLessThan(1);
  const [besideX, besideWidth] = await numbers(past.locator("foreignObject").first(), ["x", "width"]);
  expect(Math.abs(besideX - layersBegin)).toBeLessThan(1);
  expect(Math.abs(besideX + besideWidth - frameLeft)).toBeLessThan(1);
  const [belowX, belowY, belowWidth, belowHeight] = await numbers(past.locator(":scope > g > rect"), ["x", "y", "width", "height"]);
  expect(Math.abs(belowX - layersBegin)).toBeLessThan(1);
  expect(Math.abs(belowX + belowWidth - (frameLeft + frameWidth))).toBeLessThan(1);
  expect(Math.abs(belowY - (frameTop + frameHeight))).toBeLessThan(1);
  expect(Math.abs(belowY + belowHeight - Math.min(...bottomBand.map(([, y]) => y)))).toBeLessThan(1);
  // C-PML's layers hatched.
  expect(await bands.first().getAttribute("fill")).toBeNull();
  expect(await bands.first().evaluate((band) => getComputedStyle(band).fill)).toMatch(/^url\("?#modeling-c-pml"?\)$/);
  await expect(page.locator("#modeling-absorbing, .absorbing-hatch")).toHaveCount(0);

  // Its mesh shown, zoomed out as far as it goes: the whole domain in view, its bottom too, the
  // mesh's lines over the ground past the model and C-PML's hatch.
  await page.getByRole("button", { name: "Show the mesh" }).click();
  await expect(page.locator(".mesh-lines path.plain")).toHaveAttribute("d", /^M/, { timeout: 120_000 });
  const layered = await page.locator(".section .domain, .section .mesh-lines").evaluateAll((groups) => groups.map((group) => group.getAttribute("class")));
  expect(layered).toEqual(["domain", "mesh-lines"]);
  const box = (await page.getByRole("application").boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + 60);
  for (let wheel = 0; wheel < 4; wheel += 1) {
    await page.mouse.wheel(0, 900);
    await page.waitForTimeout(100);
  }
  const [plotLeft, plotTop, plotWidth, plotHeight] = await numbers(page.locator(".section rect.plot-frame"), ["x", "y", "width", "height"]);
  for (const [x, y] of await pointsOf(page.locator(".domain .outline").last())) {
    expect(x).toBeGreaterThan(plotLeft + 2);
    expect(x).toBeLessThan(plotLeft + plotWidth - 2);
    expect(y).toBeGreaterThan(plotTop - 2);
    expect(y).toBeLessThan(plotTop + plotHeight - 2);
  }
  // All of it in view: each named in the legend.
  await expect(page.locator(".section .plot-legend > span:has(.domain-mark)")).toHaveText([
    "Mesh outer edge",
    "C-PML absorbing layers",
    "Ground beyond the model",
  ]);
  await page.locator(".section-card").screenshot({ path: test.info().outputPath("edge-mesh.png") });
  await expectNothingRefused(page);
});

test("a zoom step over a long profile, its mesh shown, takes the page little more than without it and less than a frame", async ({ page, request }) => {
  // A long profile: 144 receivers 2 m apart over a soft layer and a lens, saved by PAC's route, then
  // opened, its first shot's mesh shown.
  const name = "long";
  const begun = await request.post(`${API_URL}/modeling/drawings`, { data: { name, start: null } });
  expect(begun.status(), await begun.text()).toBe(201);
  const { drawing, profile } = await begun.json();
  drawing.span_m = [0, 300];
  drawing.depth_m = 40;
  drawing.interfaces.push({ points_m: [[0, 6], [300, 9]], smooth: false });
  const elastic = (vsMPerS: number, vpMPerS: number) => ({
    kind: "elastic",
    shear_velocity_m_per_s: vsMPerS,
    compressional_velocity_m_per_s: vpMPerS,
    density_kg_per_m3: 1_900,
  });
  drawing.layers.unshift({ name: "soft", material: elastic(100, 250) });
  drawing.shapes.push({ kind: "circle", name: "lens", center_m: [150, 12], radius_m: 4, material: elastic(300, 700) });
  profile.receivers = { positions_m: Array.from({ length: 144 }, (_, i) => 6 + 2 * i), spacing_m: 2 };
  profile.shots = { ...profile.shots, positions_m: null, end_spacing_count: 1 };
  const saved = await request.post(`${API_URL}/modeling/drawings/${name}/save`, { data: { drawing, profile, shot: 0 } });
  expect(saved.status(), await saved.text()).toBe(204);
  await page.goto("/modeling/drawing");
  await page.getByRole("combobox", { name: "Drawing", exact: true }).selectOption(name);
  await expect(page.locator(".section .receiver")).toHaveCount(144);

  // The page's work for each wheel step (Chrome's tasks on its main thread), a frame drawn after
  // each: zoomed in about the profile's middle, then out again; the mesh hidden, then shown.
  const devTools = await page.context().newCDPSession(page);
  await devTools.send("Performance.enable");
  const taskDurationS = async () =>
    (await devTools.send("Performance.getMetrics")).metrics.find((metric) => metric.name === "TaskDuration")!.value;
  const { x, y } = await at(page, 0.5, 0.3);
  const stepCount = 20;
  const zoomStepMs = async () => {
    await page.mouse.move(x, y);
    const beforeS = await taskDurationS();
    for (let step = 0; step < stepCount; step++) {
      await page.mouse.wheel(0, step < stepCount / 2 ? -120 : 120);
      await page.evaluate(() => new Promise((drawn) => requestAnimationFrame(() => requestAnimationFrame(drawn))));
    }
    return (((await taskDurationS()) - beforeS) / stepCount) * 1_000;
  };
  // Each the least of three tries: the page's work on every step is in each, a shared runner's
  // hiccup (another job, a garbage collection, the mesh's first paint) in one.
  const zoomStepLeastMs = async () => Math.min(await zoomStepMs(), await zoomStepMs(), await zoomStepMs());
  const hiddenMs = await zoomStepLeastMs();
  await page.getByRole("button", { name: "Show the mesh" }).click();
  const plain = page.locator(".mesh-lines path.plain");
  await expect(plain).toHaveAttribute("d", /^M/, { timeout: 120_000 });
  const edgeCount = await plain.evaluate((path) => (path.getAttribute("d") ?? "").split("M").length - 1);
  const shownMs = await zoomStepLeastMs();
  test.info().annotations.push({
    type: "zoom step",
    description: `${shownMs.toFixed(1)} ms with the mesh, ${hiddenMs.toFixed(1)} ms without, ${edgeCount} mesh edges`,
  });
  expect(edgeCount).toBeGreaterThan(5_000);
  // The mesh is drawn once and only moved: whatever the machine's speed, it adds little to a step
  // (1.4 times the step without it here, at full speed and with the CPU four times slower).
  expect(shownMs).toBeLessThan(2 * hiddenMs);
  // A frame, on the machines PAC runs on: GitHub's shared runners do the same work about four times
  // as slowly (20 ms, 2026-12-15).
  if (!process.env.CI) expect(shownMs).toBeLessThan(16);
});

test("a profile being modeled, found by a tab opened afresh with no drawing chosen: its drawing opened, the job followed", async ({
  page,
  context,
}) => {
  await beginDrawing(page, "found");
  // Its profile being modeled, as PAC lists and follows the job, answered here: running until the test
  // ends.
  const job = {
    id: "e2e-model",
    kind: "modeling",
    mode: null,
    target: "found",
    state: "running",
    stopping: false,
    completed: 1,
    total: 2,
    elapsed_s: null,
    error: null,
    errors: [],
    run: null,
  };
  const tab = await context.newPage();
  await tab.route("**/jobs", (route) => route.fulfill({ json: [job] }));
  await tab.route("**/jobs/e2e-model", (route) => route.fulfill({ json: job }));
  await tab.goto("/modeling/drawing");
  await expect(tab.getByRole("combobox", { name: "Drawing", exact: true })).toHaveValue("found");
  await expect(tab.locator(".run-bar")).toContainText("1 / 2 SPECFEM2D runs");
  await expect(tab.getByRole("button", { name: "Modeling…" })).toBeDisabled();
});

test("the section's view tools on the rail, bare icons as every plot's; PAC's cursors over the section", async ({ page }) => {
  await beginDrawing(page, "view-tools");
  const rail = page.getByRole("toolbar", { name: "Tools" });
  const viewTools = ["Select and move", "Zoom"];
  await expectBare(rail.getByRole("button", { name: /^(Select and move|Zoom)$/ }));
  await expectCursors(page, rail, page.getByRole("application", { name: "The section" }), viewTools, CURSORS);
  // The section's head as every plot's: the drawing's name alone on its line, its buttons under it
  // at the right.
  await expectPlotHeads(page.locator(".stage"));
});

test("the drawing as large as the window allows, down to the run bar; its legend whole in its card; nothing said over it, the section keeping its size", async ({
  page,
}) => {
  await beginDrawing(page, "room");
  const card = page.locator(".section-card");
  const foot = card.locator(".plot-foot");
  const bar = page.locator(".run-bar");
  const rail = page.getByRole("toolbar", { name: "Tools" });
  const box = async (locator: Locator) => (await locator.boundingBox())!;
  // Between the section's card and the run bar the page's gap alone (16 px), the bar whole in the
  // window: measured once the page has taken the bar's height as the window left it (its
  // observer's, at the next frame: RunPanel's --run-bar-height).
  const expectDownToTheBar = (said: string) =>
    expect(async () => {
      const taken = await bar.evaluate(
        (element: HTMLElement) =>
          element.parentElement!.style.getPropertyValue("--run-bar-height") === `${element.offsetHeight}px`,
      );
      expect(taken, said).toBe(true);
      const [cardBox, barBox] = [await box(card), await box(bar)];
      const gap = barBox.y - (cardBox.y + cardBox.height);
      expect(gap, said).toBeGreaterThanOrEqual(0);
      expect(gap, said).toBeLessThanOrEqual(17);
      expect(barBox.y + barBox.height, said).toBeLessThanOrEqual(page.viewportSize()!.height);
    }).toPass();
  // Wide, the page at its top: the editor down to the run bar; under the section two lines, kept
  // empty or not: its legend's, what the pointer reads.
  await page.setViewportSize({ width: 1_440, height: 900 });
  await page.evaluate(() => window.scrollTo(0, 0));
  await expectDownToTheBar("1440 px wide");
  expect((await box(foot)).height).toBeLessThanOrEqual(41);
  // Narrow, the panel under the section: the tools at the window's top, the section down to the
  // run bar.
  await page.setViewportSize({ width: 1_024, height: 900 });
  await rail.evaluate((element) => window.scrollTo(0, element.getBoundingClientRect().top + window.scrollY - 8));
  await expectDownToTheBar("1024 px wide");

  // Two receivers and a shot: the shot's domain drawn, its legend whole inside the card at any
  // width: nothing past the card's padding, nothing cut (what the pointer reads, off the plot,
  // empty).
  await page.setViewportSize({ width: 1_440, height: 900 });
  await page.evaluate(() => window.scrollTo(0, 0));
  await tool(page, "Receivers");
  for (const fx of [0.3, 0.7]) {
    const { x, y } = await at(page, fx, 0);
    await page.mouse.click(x, y - 9);
  }
  await tool(page, "Shots");
  const plot = card.locator(".section-plot");
  const unplaced = await box(plot);
  const shot = await at(page, 0.1, 0);
  await page.mouse.click(shot.x, shot.y - 9);
  // Zoomed out, the domain's marks in view: the legend names them.
  const plotBox = await box(plot);
  await page.mouse.move(plotBox.x + plotBox.width / 2, plotBox.y + 60);
  for (let wheel = 0; wheel < 4; wheel += 1) {
    await page.mouse.wheel(0, 900);
    await page.waitForTimeout(100);
  }
  await page.mouse.move(1, 1);
  await expect(card.locator(".plot-legend .domain-mark")).not.toHaveCount(0);
  // Its legend come, the section where it was, as large.
  expect(await box(plot)).toEqual(unplaced);
  const outside = () =>
    card.evaluate((element) => {
      const cardBox = element.getBoundingClientRect();
      const style = getComputedStyle(element);
      const [left, right] = [cardBox.left + parseFloat(style.paddingLeft) - 0.5, cardBox.right - parseFloat(style.paddingRight) + 0.5];
      return [...element.querySelectorAll(".plot-foot, .plot-foot *")]
        .filter((part) => {
          const { left: partLeft, right: partRight, width } = part.getBoundingClientRect();
          return width > 0 && (partLeft < left || partRight > right || part.scrollWidth > part.clientWidth + 1);
        })
        .map((part) => part.getAttribute("class") ?? part.tagName);
    });
  for (const width of [1_440, 1_280, 1_101, 1_024]) {
    await page.setViewportSize({ width, height: 900 });
    await page.mouse.move(1, 1);
    expect(await outside(), `${width} px wide`).toEqual([]);
    // Its colour bar whole above the drawing, at its right.
    await expectColourBarsAbove(card);
    // The pointer over the section, what it reads under it: nothing moves.
    const still = await box(plot);
    const middle = await at(page, 0.5, 0.5);
    await page.mouse.move(middle.x, middle.y);
    await expect(card.locator(".plot-readout")).toContainText("Position");
    expect(await box(plot), `${width} px wide, read`).toEqual(still);
    await page.screenshot({ path: test.info().outputPath(`room-${width}.png`) });
  }
  await page.mouse.move(1, 1);

  // A receiver taken away: the profile waits for a second, said by the run bar; nothing over the
  // drawing, which keeps its size and place; its foot, uncovered, reads as before. Measured once
  // the page has taken the bar's height again (two lines at 1024 px, one at 1440: the editor 26 px
  // shorter until then).
  await page.setViewportSize({ width: 1_440, height: 900 });
  await page.evaluate(() => window.scrollTo(0, 0));
  await expectDownToTheBar("1440 px wide again");
  const before = await box(plot);
  await tool(page, "Receivers");
  const spot = await box(page.locator(".section .receiver").first());
  await page.mouse.click(spot.x + spot.width / 2, spot.y + spot.height / 2, { button: "right" });
  await expect(page.locator(".section .receiver")).toHaveCount(1);
  await expect(page.locator(".run-issue").first()).toContainText("Needs two receivers");
  await expect(card.locator(".callout")).toHaveCount(0);
  expect(await box(plot)).toEqual(before);
  const footBox = await box(foot);
  for (const x of [footBox.x + 2, footBox.x + footBox.width - 2]) {
    const there = await page.evaluate(([x, y]) => document.elementFromPoint(x, y)?.closest(".plot-foot") != null, [x, footBox.y + footBox.height / 2]);
    expect(there).toBe(true);
  }
  await page.screenshot({ path: test.info().outputPath("refused.png") });
});
