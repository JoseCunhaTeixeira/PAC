import { type APIRequestContext, expect, type Locator, type Page, test } from "@playwright/test";
import { API_URL } from "../playwright.config";
import { computed, modelProfile, seeded } from "./made";
import { fingers, PHONE, type Point, WORDS } from "./touch";

// The sections by touch, on a phone: the Drawing page's (a tap places and adds, a hold removes, a
// press on what a drag moves drags it, one finger elsewhere scrolls the page, two pinch the view, the
// draft's buttons in place of its keys) and Modeling's Visualization's (a tap reads, two fingers
// pinch, one scrolls).

test.use(PHONE);

type Box = { x: number; y: number; width: number; height: number };

// The sections, by their names: the Drawing page's, and a modeled profile's on Visualization's Model tab.
const DRAWN = "The section";
const MODELED = "The profile's model";

/** The plot frame of the section named `name` on the screen, scrolled to the screen's middle first
 * (measured again after anything scrolls the page: a tool's button tapped). */
async function frameOf(page: Page, name = DRAWN): Promise<Box> {
  const frame = page.getByRole("application", { name, exact: true }).locator(".plot-frame");
  await frame.evaluate((shown) => shown.scrollIntoView({ block: "center" }));
  return (await frame.boundingBox())!;
}
/** Where a fraction of the frame (fx across, fz down) is on the screen. */
const at = (frame: Box, fx: number, fz: number): Point => ({ x: frame.x + fx * frame.width, y: frame.y + fz * frame.height });
const middleOf = async (shown: Locator): Promise<Point> => {
  const box = (await shown.boundingBox())!;
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
};
const scrollY = (page: Page) => page.evaluate(() => window.scrollY);
/** A drawing `name` seeded afresh (`drawn` into where given) and opened on the Drawing page. */
async function opened(page: Page, request: APIRequestContext, name: string, drawn?: Parameters<typeof seeded>[2]) {
  await request.delete(`${API_URL}/modeling/drawings/${name}`);
  await seeded(request, name, drawn);
  await page.goto(`/modeling/drawing?drawing=${name}`);
  await expect(page.locator(".section .shot")).toHaveCount(2);
}
const rail = (page: Page, name: string) => page.getByRole("toolbar", { name: "Tools" }).getByRole("button", { name, exact: true });
const draftPoints = (page: Page) => page.locator(".section .draft circle");

test("a finger on the Drawing page: a tap places a receiver, a hold removes it", async ({ page, request }) => {
  await opened(page, request, "touch-receivers");
  const receivers = page.locator(".section .receiver");
  await expect(receivers).toHaveCount(4);
  await rail(page, "Receivers").tap();
  const frame = await frameOf(page);
  const finger = await fingers(page);
  // Every menu the page is asked for, counted where shown (not prevented).
  await page.evaluate(() => {
    const counted = window as unknown as { menusShown: number };
    counted.menusShown = 0;
    window.addEventListener("contextmenu", (event) => {
      if (!event.defaultPrevented) counted.menusShown += 1;
    });
  });
  const still = await scrollY(page);
  await finger.tap(at(frame, 0.6, 0.5));
  await expect(receivers).toHaveCount(5);
  // The receiver placed: the mark nearest 60 m, held.
  const marks = await Promise.all((await receivers.all()).map(middleOf));
  const placed = marks.reduce((nearest, one) => (Math.abs(one.x - at(frame, 0.6, 0).x) < Math.abs(nearest.x - at(frame, 0.6, 0).x) ? one : nearest));
  await finger.hold(placed, 700);
  await expect(receivers).toHaveCount(4);
  expect(await scrollY(page)).toBe(still);
  expect(await page.evaluate(() => (window as unknown as { menusShown: number }).menusShown)).toBe(0);
});

test("an outline drawn by taps, closed by Done or by a tap on its first point; Cancel drops a draft", async ({ page, request }) => {
  await opened(page, request, "touch-outline");
  const shapes = page.getByLabel("Shapes, the top one first").getByRole("listitem");
  await expect(shapes).toHaveCount(0);
  const finger = await fingers(page);
  const tapAll = async (fractions: [number, number][]) => {
    const frame = await frameOf(page);
    for (const [fx, fz] of fractions) await finger.tap(at(frame, fx, fz));
  };
  // Three taps, the last taken back by Undo point and tapped again, closed by Done.
  await rail(page, "Outline").tap();
  await tapAll([[0.2, 0.3], [0.4, 0.3], [0.3, 0.6]]);
  await expect(draftPoints(page)).toHaveCount(3);
  await page.getByRole("button", { name: WORDS.draftUndo, exact: true }).tap();
  await expect(draftPoints(page)).toHaveCount(2);
  await tapAll([[0.3, 0.6]]);
  await page.getByRole("button", { name: WORDS.draftDone, exact: true }).tap();
  await expect(shapes).toHaveCount(1);
  await expect(draftPoints(page)).toHaveCount(0);
  // Again, closed by a tap on its first point.
  await rail(page, "Outline").tap();
  await tapAll([[0.6, 0.3], [0.8, 0.3], [0.7, 0.6]]);
  await finger.tap(await middleOf(draftPoints(page).first()));
  await expect(shapes).toHaveCount(2);
  // Two taps, then Cancel: no third, the draft's buttons gone with it.
  await rail(page, "Outline").tap();
  await tapAll([[0.2, 0.7], [0.4, 0.7]]);
  await page.getByRole("button", { name: WORDS.draftCancel, exact: true }).tap();
  await expect(draftPoints(page)).toHaveCount(0);
  await expect(shapes).toHaveCount(2);
  await expect(page.getByRole("button", { name: WORDS.draftDone, exact: true })).toHaveCount(0);
});

test("Select: a finger on the ground scrolls the page; on a point it drags it", async ({ page, request }) => {
  await opened(page, request, "touch-select", (drawing) => {
    drawing.surface = { points_m: [[20, 2], [50, 2], [80, 2]], smooth: false };
  });
  await rail(page, "Select and move").tap();
  const x = page.getByLabel("Surface point 2: x", { exact: true });
  await expect(x).toHaveValue("50");
  const finger = await fingers(page);
  // A swipe up from the ground scrolls the page, the drawing as it was.
  const frame = await frameOf(page);
  const still = await scrollY(page);
  await finger.swipe(at(frame, 0.5, 0.8), at(frame, 0.5, 0.3));
  await expect.poll(() => scrollY(page)).toBeGreaterThan(still);
  await expect(x).toHaveValue("50");
  // The surface chosen by a tap on it (three quarters along, clear of the receivers and the shots),
  // its middle point dragged across by a finger, the page still.
  await frameOf(page);
  const surface = (await page.locator(".section .drawn-surface .ink").boundingBox())!;
  await finger.tap({ x: surface.x + 0.75 * surface.width, y: surface.y + surface.height / 2 });
  const handles = page.locator(".section .handle");
  await expect(handles).toHaveCount(3);
  const point = await middleOf(handles.nth(1));
  const kept = await scrollY(page);
  await finger.path([point, { x: point.x + 40, y: point.y }]);
  await expect(x).not.toHaveValue("50");
  expect(await scrollY(page)).toBe(kept);
});

test.describe("with a modeled profile", () => {
  test.beforeAll(async ({ playwright }) => {
    test.setTimeout(300_000);
    const request = await playwright.request.newContext();
    const { drawings } = await (await request.get(`${API_URL}/modeling/drawings`)).json();
    if (!drawings.includes("touch-looked")) await modelProfile(request, "touch-looked", () => {});
    await request.dispose();
  });
  const modelTab = "/modeling/visualization?profile=touch-looked&tab=model";

  test("two fingers pinch the section, on the Drawing page and Modeling's Visualization", async ({ page, request }) => {
    // The Drawing page, the Interface tool in hand: the view zoomed, no point drawn, the page still.
    await opened(page, request, "touch-pinch");
    await rail(page, "Interface").tap();
    let frame = await frameOf(page);
    let finger = await fingers(page);
    let still = await scrollY(page);
    await finger.pinch(at(frame, 0.5, 0.5), 60, 180);
    await expect(page.getByRole("button", { name: "Reset zoom" })).toBeVisible();
    await expect(draftPoints(page)).toHaveCount(0);
    expect(await scrollY(page)).toBe(still);
    // A modeled section, the pointer in hand.
    await page.goto(modelTab);
    frame = await frameOf(page, MODELED);
    finger = await fingers(page);
    still = await scrollY(page);
    await finger.pinch(at(frame, 0.5, 0.5), 60, 180);
    await expect(page.getByRole("button", { name: "Reset zoom" })).toBeVisible();
    expect(await scrollY(page)).toBe(still);
  });

  test("a tap on a modeled section shows its readout; one finger elsewhere scrolls", async ({ page }) => {
    await page.goto(modelTab);
    const frame = await frameOf(page, MODELED);
    const finger = await fingers(page);
    await finger.tap(at(frame, 0.5, 0.5));
    await expect(page.locator("figure.section .plot-readout").first()).toContainText("Vs");
    // A swipe down (the section the page's last: nothing below it to scroll to).
    const still = await scrollY(page);
    await finger.swipe(at(frame, 0.5, 0.3), at(frame, 0.5, 0.8));
    await expect.poll(() => scrollY(page)).toBeLessThan(still);
  });

  test("every action of the keyboard has its button on a touch screen", async ({ page, request }) => {
    // The Drawing page: the draft's Enter, Backspace and Escape; Ctrl+Z, Ctrl+Shift+Z and Ctrl+S.
    await opened(page, request, "touch-keys");
    await rail(page, "Interface").tap();
    const finger = await fingers(page);
    await finger.tap(at(await frameOf(page), 0.3, 0.5));
    await expect(draftPoints(page)).toHaveCount(1);
    for (const name of [WORDS.draftDone, WORDS.draftUndo, WORDS.draftCancel, "Undo", "Redo", "Save"])
      await expect(page.getByRole("button", { name, exact: true })).toBeVisible();
    // ← and →: the windows' arrows, on the picking page and Visualization.
    const run = encodeURIComponent(await computed(request));
    for (const address of [`/processing/dispersion-picking?run=${run}&xmid=2.5`, `/processing/visualization?run=${run}&tab=records&rec=1.mseed`]) {
      await page.goto(address);
      for (const name of ["Previous", "Next"]) await expect(page.getByRole("button", { name, exact: true }).first()).toBeVisible();
    }
    // Ctrl and the wheel: − and +.
    await page.goto("/modeling/visualization?profile=touch-looked&tab=shots");
    for (const name of [WORDS.scaleDown, WORDS.scaleUp]) await expect(page.getByRole("button", { name, exact: true }).first()).toBeVisible();
  });
});
