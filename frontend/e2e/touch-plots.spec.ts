import { expect, type Locator, type Page, test } from "@playwright/test";
import { API_URL } from "../playwright.config";
import { boxed, computed, inverted, modelProfile, PROFILE } from "./made";
import { inked } from "./plotTools";
import { fingers, PHONE, type Point, SIDEWAYS, WORDS } from "./touch";

// Plots by touch, on a phone: one finger scrolls the page past a plot; two fingers pinch and move its
// view; the zoom tool's box drawn by a finger; a tap selects as a click does; a tap shows what the
// plot reads there, a hold then a slide moves the reading. The picking's lasso drawn by a finger; a
// plot's own scale by − and +.

/** Where the profile from above draws its shots' row and its lanes (ProfilePlot's), in px. */
const SHOT_ROW_PX = 28;
const LANES_LEFT_PX = 84;
const LANES_RIGHT_PX = 16;
/** A line plot's margins (LinePlot's): its y axis's labels at the left, its x axis's at the foot. */
const LINE_LEFT_PX = 54;
const LINE_RIGHT_PX = 12;
const LINE_TOP_PX = 10;
const LINE_BOTTOM_PX = 38;

type Box = { x: number; y: number; width: number; height: number };
const boxOf = async (element: Locator): Promise<Box> => (await element.boundingBox())!;
/** The point at the fractions `fx`, `fy` of `box`. */
const at = (box: Box, fx: number, fy: number): Point => ({ x: box.x + box.width * fx, y: box.y + box.height * fy });
/** What the page shows within `clip`, to tell whether it changed. */
const pixels = (page: Page, clip: Box) => page.screenshot({ clip, animations: "disabled" });
const scrolled = (page: Page) => page.evaluate(() => window.scrollY);
/** A line plot's tick labels: along its y axis, along its x axis. */
const yLabels = (box: Box): Box => ({ x: box.x, y: box.y + LINE_TOP_PX, width: LINE_LEFT_PX - 4, height: box.height - LINE_TOP_PX - LINE_BOTTOM_PX });
const xLabels = (box: Box): Box => ({ x: box.x + LINE_LEFT_PX, y: box.y + box.height - LINE_BOTTOM_PX + 2, width: box.width - LINE_LEFT_PX - LINE_RIGHT_PX, height: 16 });
/** − and + in `scope` as big as the buttons around them: as tall as `beside` (the choice they stand
 * by), their middles on its line; as wide as `tool` (an icon of the box's tools). */
async function expectStepsLike(scope: Locator, beside: Locator, tool: Locator) {
  const [besideBox, toolBox] = [await boxOf(beside), await boxOf(tool)];
  for (const name of [WORDS.scaleDown, WORDS.scaleUp]) {
    const step = await boxOf(scope.getByRole("button", { name }));
    expect(Math.abs(step.height - besideBox.height), `${name}'s height`).toBeLessThanOrEqual(1);
    expect(Math.abs(step.y + step.height / 2 - (besideBox.y + besideBox.height / 2)), `${name}'s middle`).toBeLessThanOrEqual(1);
    expect(Math.abs(step.width - toolBox.width), `${name}'s width`).toBeLessThanOrEqual(1);
  }
}
/** The frequency a readout says. */
const frequencyOf = (text: string | null) => Number(/([\d.]+) Hz/.exec(text ?? "")?.[1] ?? NaN);

test.describe("plots by touch, on a phone", () => {
  test.use(PHONE);
  // A run computed, picked at 2.5 and 5.5 m and inverted there.
  let run = "";
  test.beforeAll(async ({ playwright }) => {
    test.setTimeout(300_000);
    const request = await playwright.request.newContext();
    run = await computed(request);
    await boxed(request, run, 2.5);
    await boxed(request, run, 5.5);
    await inverted(request, run, [2.5, 5.5]);
    await request.dispose();
  });
  const picking = () => `/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`;
  const inversion = () => `/processing/visualization?profile=${PROFILE}&run=${encodeURIComponent(run)}&tab=inversion`;

  test.describe("a phone sideways, its browser's bars shown", () => {
    test.use({ ...SIDEWAYS, viewport: { width: 844, height: 300 } });

    test("the pseudo-sections' three panels keep their least height, the plot taller than the room", async ({ page }) => {
      await page.goto(inversion());
      const canvas = page.locator("section.card", { hasText: "Picked and modeled pseudo-sections" }).locator("canvas").first();
      await canvas.scrollIntoViewIfNeeded();
      await expect(canvas).toBeVisible();
      // Three panels at kit/media.ts's LEAST_PANEL_H (56 px) and their axes (about 170 px), where the
      // room (252 px) would leave each 27.
      expect((await canvas.boundingBox())!.height).toBeGreaterThanOrEqual(3 * 56 + 150);
    });
  });

  /** Visualization's card of the Vs sections. */
  const sectionsCard = (page: Page) => page.locator("section.card", { hasText: "Vs, uncertainty and interface sections" });

  /** The picking page's dispersion image, the pointer chosen among its tools, in view. */
  async function pickingImage(page: Page) {
    await page.goto(picking());
    const grid = page.locator(".pick-grid");
    const image = grid.locator("canvas").first();
    await expect(image).toBeVisible();
    await grid.getByRole("button", { name: "Select", exact: true }).tap();
    await image.scrollIntoViewIfNeeded();
    return image;
  }

  test("one finger on a plot scrolls the page, the plot left as it was", async ({ page }) => {
    const image = await pickingImage(page);
    const box = await boxOf(image);
    const before = await scrolled(page);
    await (await fingers(page)).swipe(at(box, 0.5, 0.9), at(box, 0.5, 0.1));
    await expect.poll(() => scrolled(page)).toBeGreaterThan(before + 100);
    await expect(page.getByRole("button", { name: "Reset zoom" })).toHaveCount(0);
  });

  test("two fingers pinch a plot's view, and move it", async ({ page }) => {
    await page.goto(inversion());
    const profile = page.locator(".viz-column-pair canvas").first();
    await expect(profile).toBeVisible();
    await profile.scrollIntoViewIfNeeded();
    const box = await boxOf(profile);
    const finger = await fingers(page);
    const before = await scrolled(page);
    // Apart: the view zoomed about the fingers' middle, its depths' ticks changed.
    let ticks = await pixels(page, yLabels(box));
    await finger.pinch(at(box, 0.5, 0.45), 60, 180);
    await expect(page.getByRole("button", { name: "Reset zoom" }).first()).toBeVisible();
    expect((await pixels(page, yLabels(box))).equals(ticks)).toBe(false);
    expect(await scrolled(page)).toBe(before);
    // Moved together: the view follows them.
    ticks = await pixels(page, yLabels(box));
    await finger.pinch(at(box, 0.5, 0.4), 100, 100, { x: 0, y: 40 });
    expect((await pixels(page, yLabels(box))).equals(ticks)).toBe(false);
    expect(await scrolled(page)).toBe(before);
    // Over the x axis's labels: x alone.
    ticks = await pixels(page, yLabels(box));
    const across = await pixels(page, xLabels(box));
    await finger.pinch({ x: box.x + box.width / 2, y: box.y + box.height - LINE_BOTTOM_PX / 2 }, 40, 120);
    expect((await pixels(page, xLabels(box))).equals(across)).toBe(false);
    expect((await pixels(page, yLabels(box))).equals(ticks)).toBe(true);
    expect(await scrolled(page)).toBe(before);
  });

  test("the zoom tool: a finger's box zooms", async ({ page }) => {
    await page.goto(inversion());
    const card = sectionsCard(page);
    const section = card.locator("canvas").first();
    await expect(section).toBeVisible();
    await card.getByRole("button", { name: "Zoom", exact: true }).tap();
    await section.scrollIntoViewIfNeeded();
    const box = await boxOf(section);
    const before = await scrolled(page);
    await (await fingers(page)).path([at(box, 0.3, 0.35), at(box, 0.7, 0.75)]);
    await expect(card.getByRole("button", { name: "Reset zoom" })).toBeVisible();
    expect(await scrolled(page)).toBe(before);
  });

  test("a second finger landing drops the zoom tool's box", async ({ page }) => {
    await page.goto(inversion());
    const card = sectionsCard(page);
    const section = card.locator("canvas").first();
    await expect(section).toBeVisible();
    await card.getByRole("button", { name: "Zoom", exact: true }).tap();
    await section.scrollIntoViewIfNeeded();
    const box = await boxOf(section);
    await (await fingers(page)).pathThenSecond([at(box, 0.3, 0.35), at(box, 0.7, 0.75)], at(box, 0.5, 0.2));
    await page.waitForTimeout(300);
    await expect(card.getByRole("button", { name: "Reset zoom" })).toHaveCount(0);
  });

  test("a touch the browser takes back drops the zoom tool's box", async ({ page }) => {
    await page.goto(inversion());
    const card = sectionsCard(page);
    const section = card.locator("canvas").first();
    await expect(section).toBeVisible();
    await card.getByRole("button", { name: "Zoom", exact: true }).tap();
    await section.scrollIntoViewIfNeeded();
    const box = await boxOf(section);
    await (await fingers(page)).pathThenCancel([at(box, 0.3, 0.35), at(box, 0.7, 0.75)]);
    await page.waitForTimeout(300);
    await expect(card.getByRole("button", { name: "Reset zoom" })).toHaveCount(0);
  });

  test("a tap selects as a click does", async ({ page }) => {
    // The Vs section: a tap near 5.5 m shows that window.
    await page.goto(inversion());
    const section = sectionsCard(page).locator("canvas").first();
    await expect(section).toBeVisible();
    await section.scrollIntoViewIfNeeded();
    await (await fingers(page)).tap(at(await boxOf(section), 0.85, 0.6));
    await expect(page).toHaveURL(/xmid=5\.5/);
    // The profile from above: a tap on the second record's star (at 13 m; the profile from −2.225 to
    // 13.225 m) shows that record.
    await page.goto(`/processing/visualization?profile=${PROFILE}&run=`);
    const profile = page.getByRole("application", { name: "The profile from above" });
    await expect(profile).toBeVisible();
    await profile.scrollIntoViewIfNeeded();
    const box = await boxOf(profile);
    const starX = box.x + LANES_LEFT_PX + ((13 + 2.225) / 15.45) * (box.width - LANES_LEFT_PX - LANES_RIGHT_PX);
    await (await fingers(page)).tap({ x: starX, y: box.y + SHOT_ROW_PX });
    await expect(page).toHaveURL(/rec=2\.mseed/);
  });

  test("a tap shows the readout where it lands; a hold then a slide moves it", async ({ page }) => {
    const image = await pickingImage(page);
    const readout = page.locator(".pick-grid figure.plot").first().locator(".plot-readout");
    const box = await boxOf(image);
    const finger = await fingers(page);
    // Tapped again if the page, busy with another worker's job, lets a first tap pass.
    await expect(async () => {
      await finger.tap(at(box, 0.4, 0.5));
      await expect(readout).toContainText("Hz", { timeout: 1_000 });
    }).toPass({ timeout: 10_000 });
    const before = await scrolled(page);
    const first = frequencyOf(await readout.textContent());
    const from = at(box, 0.3, 0.5);
    await finger.hold(from, 700, [{ x: from.x + 80, y: from.y }]);
    await expect.poll(async () => frequencyOf(await readout.textContent())).toBeGreaterThan(first);
    expect(await scrolled(page)).toBe(before);
    await page.waitForTimeout(500);
    await expect(readout).toContainText("Hz");
    // A touch elsewhere ends the reading, whether the plot was first tapped or first held.
    const elsewhere = async () => finger.tap(at(await boxOf(page.getByRole("banner").getByText("Dispersion picking")), 0.5, 0.5));
    await elsewhere();
    await expect(readout).toHaveText("");
    await finger.hold(from, 700);
    await expect(readout).toContainText("Hz");
    await elsewhere();
    await expect(readout).toHaveText("");
  });
});

test.describe("the picking's lasso by a finger, on a phone", () => {
  test.use(PHONE);
  // A run computed, nothing picked yet.
  let run = "";
  test.beforeAll(async ({ playwright }) => {
    test.setTimeout(300_000);
    const request = await playwright.request.newContext();
    run = await computed(request);
    await request.dispose();
  });

  test("a finger's lasso picks a curve", async ({ page }) => {
    await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
    const grid = page.locator(".pick-grid");
    const image = grid.locator("canvas").first();
    await expect(image).toBeVisible();
    await expect(grid.getByRole("button", { name: "Lasso", exact: true })).toHaveAttribute("aria-pressed", "true");
    await image.scrollIntoViewIfNeeded();
    const box = await boxOf(image);
    const before = await scrolled(page);
    // Around most of the image, its ridge inside.
    await (await fingers(page)).path([at(box, 0.2, 0.15), at(box, 0.8, 0.15), at(box, 0.8, 0.85), at(box, 0.2, 0.85), at(box, 0.2, 0.15)]);
    expect(await scrolled(page)).toBe(before);
    const pick = page.getByRole("button", { name: "3 Pick", exact: true });
    await expect(pick).toBeEnabled();
    await pick.tap();
    const picked = page.locator(".card").filter({ has: page.getByRole("heading", { name: "Picked curves" }) });
    await expect(picked.getByText("rayleigh_0")).toBeVisible();
  });

  test("a finger's lasso goes on outside the image, along its border, and back in, as the mouse's", async ({ page }) => {
    await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
    const image = page.locator(".pick-grid canvas").first();
    await expect(image).toBeVisible();
    await image.scrollIntoViewIfNeeded();
    const box = await boxOf(image);
    // Begun in the image's upper part, out across its right side and down beside it, back in to
    // its lower part, lifted there.
    const beside = box.x + box.width + 15;
    await (await fingers(page)).path([at(box, 0.4, 0.3), { x: beside, y: box.y + box.height * 0.3 }, { x: beside, y: box.y + box.height * 0.8 }, at(box, 0.4, 0.8)]);
    const asked = page.waitForRequest((request) => request.url().endsWith("/picks/lasso"));
    await page.getByRole("button", { name: "3 Pick", exact: true }).tap();
    const { lasso_vertices: vertices } = (await asked).postDataJSON() as { lasso_vertices: [number, number][] };
    const frequencies = vertices.map(([frequencyHz]) => frequencyHz);
    const velocities = vertices.map(([, velocityMPerS]) => velocityMPerS);
    // Outside, its points on the image's right border, from where it left to where it came back.
    const right = Math.max(...frequencies);
    const along = velocities.filter((_, i) => frequencies[i] > right - 1e-6);
    expect(Math.max(...along) - Math.min(...along)).toBeGreaterThan(0.8 * (Math.max(...velocities) - Math.min(...velocities)));
  });
});

test.describe("a removal asked over its bin, on a phone", () => {
  test.use(PHONE);

  test("a curve's deletion: its box within the window, Keep it over the bin, its buttons a finger's size; Delete it deletes the curve", async ({
    page,
    request,
  }) => {
    const run = await computed(request);
    await boxed(request, run, 2.5);
    await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
    const curve = page.locator(".curve-list li").filter({ hasText: "rayleigh_0" });
    const binButton = curve.getByRole("button", { name: "Delete rayleigh_0", exact: true });
    await binButton.scrollIntoViewIfNeeded();
    const bin = at(await boxOf(binButton), 0.5, 0.5);
    await page.touchscreen.tap(bin.x, bin.y);
    const asked = curve.getByRole("group", { name: "Delete this curve?" });
    await expect(asked).toBeVisible();
    const box = await boxOf(asked);
    expect(box.x).toBeGreaterThanOrEqual(0);
    expect(box.x + box.width).toBeLessThanOrEqual(page.viewportSize()!.width);
    const [keep, remove] = ["Keep it", "Delete it"].map((name) => asked.getByRole("button", { name, exact: true }));
    for (const button of [keep, remove]) expect((await boxOf(button)).height).toBeGreaterThanOrEqual(40);
    expect(await keep.evaluate((shown, { x, y }) => shown.contains(document.elementFromPoint(x, y)), bin)).toBe(true);
    await remove.tap();
    await expect(curve).toHaveCount(0);
  });

  // What a finger aims at stays put: Auto-pick's longest wavelength, sigpipe's default, comes after
  // the curves (late on a busy server, the CI's), on its own line above them on a phone.
  test("the curves stay put as Auto-pick's longest wavelength comes", async ({ page, request }) => {
    const run = await computed(request);
    await boxed(request, run, 2.5);
    let answer = () => {};
    const answered = new Promise<void>((resolve) => (answer = resolve));
    await page.route("**/dispersion/defaults", async (route) => {
      await answered;
      await route.continue();
    });
    await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
    const binButton = page.locator(".curve-list li").getByRole("button", { name: "Delete rayleigh_0", exact: true });
    await binButton.scrollIntoViewIfNeeded();
    const before = await boxOf(binButton);
    answer();
    await expect(page.getByRole("spinbutton", { name: "Longest wavelength Auto-pick keeps" })).toBeVisible();
    expect(Math.abs((await boxOf(binButton)).y - before.y)).toBeLessThanOrEqual(1);
  });
});

test.describe("a plot's own scale by − and +", () => {
  test.use(PHONE);
  test.beforeAll(async ({ playwright }) => {
    test.setTimeout(300_000);
    const request = await playwright.request.newContext();
    const { drawings } = await (await request.get(`${API_URL}/modeling/drawings`)).json();
    // Its own profile: touch-shell's, made by another worker at the same time, would be refused.
    if (!drawings.includes("touch-scaled")) await modelProfile(request, "touch-scaled", () => {});
    await request.dispose();
  });
  const tab = (name: string) => `/modeling/visualization?profile=touch-scaled&tab=${name}`;

  test("on a phone upright, a record's normalization, its − and + and the tools on one row", async ({ page }) => {
    await page.goto(tab("shots"));
    const views = page.locator(".modeled-profile-views");
    const groups = ["Normalization", "Scale", "What a drag does"].map((name) => views.getByRole("group", { name }).first());
    const tops = await Promise.all(groups.map(async (group) => (await boxOf(group)).y));
    for (const top of tops) expect(Math.abs(top - tops[0])).toBeLessThanOrEqual(1);
  });

  test("− and + scale a record's traces and the waves' motion on a touch screen", async ({ page, browser }) => {
    // A shot's record: its traces' ink.
    await page.goto(tab("shots"));
    const views = page.locator(".modeled-profile-views");
    const traces = views.locator("canvas").nth(1);
    await expect.poll(() => inked(traces)).toBeGreaterThan(0.01);
    await expectStepsLike(views, views.locator(".normalization .segmented button").first(), views.getByRole("button", { name: "Zoom", exact: true }).first());
    const first = await inked(traces);
    await views.getByRole("button", { name: WORDS.scaleUp }).tap();
    await expect(views.getByRole("button", { name: "Reset scale" })).toBeVisible();
    await expect.poll(() => inked(traces)).toBeGreaterThan(first);
    await views.getByRole("button", { name: WORDS.scaleDown }).tap();
    await views.getByRole("button", { name: WORDS.scaleDown }).tap();
    await expect.poll(() => inked(traces)).toBeLessThan(first);
    // The waves: their colour bar's top, 1 over their scale.
    await page.goto(tab("waves"));
    const controls = page.locator(".waves-controls");
    const top = page.locator(".section .colour-bar text.tick").last();
    await expect(top).toHaveText("1");
    await expectStepsLike(controls, controls.locator(".normalization .segmented button").first(), page.getByRole("button", { name: "Zoom", exact: true }).first());
    await controls.getByRole("button", { name: WORDS.scaleUp }).tap();
    await expect(controls.getByRole("button", { name: "Reset scale" })).toBeVisible();
    await expect(top).toHaveText("0.8");
    await controls.getByRole("button", { name: WORDS.scaleDown }).tap();
    await controls.getByRole("button", { name: WORDS.scaleDown }).tap();
    await expect(top).toHaveText("1.25");
    // With a mouse: neither, Ctrl and the wheel scaling (the runner gives a context of its own the
    // describe's touch, unless told).
    const desk = await browser.newContext({ viewport: { width: 1_440, height: 900 }, hasTouch: false, isMobile: false, baseURL: test.info().project.use.baseURL });
    const mouse = await desk.newPage();
    for (const name of ["shots", "waves"]) {
      await mouse.goto(tab(name));
      await expect(mouse.locator(".normalization").first()).toBeVisible();
      await expect(mouse.getByRole("button", { name: WORDS.scaleUp })).toHaveCount(0);
      await expect(mouse.getByRole("button", { name: WORDS.scaleDown })).toHaveCount(0);
    }
    await desk.close();
  });
});
