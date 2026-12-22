import { expect, type Locator, type Page, test } from "@playwright/test";
import { boxed, computed, inverted, PROFILE } from "./made";
import { fingers, PHONE, type Point } from "./touch";

// Plots by touch, on a phone: one finger scrolls the page past a plot; two fingers pinch and move its
// view; the zoom tool's box drawn by a finger; a tap selects as a click does; a tap shows what the
// plot reads there, a hold then a slide moves the reading.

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
    await finger.tap(at(box, 0.4, 0.5));
    await expect(readout).toContainText("Hz");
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
