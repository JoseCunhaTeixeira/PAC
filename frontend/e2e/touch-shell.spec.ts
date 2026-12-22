import { expect, test } from "@playwright/test";
import { fingers, PHONE, SIDEWAYS, TABLET, WORDS } from "./touch";

// PAC's shell by touch: on a phone (upright or sideways) a bar on top names the page and ☰ opens the
// menu over it; a tablet keeps the sidebar. A page's head on a phone: its title whole.

test.describe("a phone upright", () => {
  test.use(PHONE);

  test("a bar on top names the page; ☰ opens every page over it, closed by a page chosen, a tap outside, ✕ or Escape", async ({
    page,
  }) => {
    await page.goto("/processing/active?profile=shots");
    await expect(page.getByRole("complementary")).toHaveCount(0);
    const bar = page.getByRole("banner");
    await expect(bar).toContainText("Active");
    const menu = bar.getByRole("button", { name: WORDS.menu });
    const panel = page.getByRole("dialog");
    // A page chosen.
    await menu.tap();
    await expect(panel.getByRole("link", { name: "Dispersion picking" })).toBeVisible();
    await panel.getByRole("link", { name: "Dispersion picking" }).tap();
    await expect(page).toHaveURL(/dispersion-picking/);
    await expect(panel).toBeHidden();
    await expect(bar).toContainText("Dispersion picking");
    // A tap outside it, on the dimmed page at its right.
    await menu.tap();
    await expect(panel).toBeVisible();
    await page.touchscreen.tap(380, 420);
    await expect(panel).toBeHidden();
    // Its ✕.
    await menu.tap();
    await panel.getByRole("button", { name: WORDS.menuClose }).tap();
    await expect(panel).toBeHidden();
    // Escape.
    await menu.tap();
    await expect(panel).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(panel).toBeHidden();
    // The other app, from its switch in the panel: its page opened, the panel closed.
    await menu.tap();
    await panel.getByRole("button", { name: "Modeling" }).tap();
    await expect(page).toHaveURL(/\/modeling\//);
    await expect(panel).toBeHidden();
  });

  test("a page's title whole, its line under it, its art left out", async ({ page }) => {
    await page.goto("/processing/passive-active?profile=noise");
    const hero = page.locator(".page-hero");
    const title = hero.getByRole("heading", { level: 1 });
    await expect(title).toHaveText("Passive-active computing");
    expect(await title.evaluate((h1) => h1.scrollWidth - h1.clientWidth)).toBeLessThanOrEqual(1);
    const line = hero.locator(".page-sub");
    expect(await line.evaluate((sub) => sub.scrollHeight - sub.clientHeight)).toBeLessThanOrEqual(1);
    await expect(hero.locator(".page-hero-art")).toBeHidden();
  });

  test("the menu stays open as the phone turns; a tablet's size brings the sidebar back", async ({ page }) => {
    await page.goto("/processing/active?profile=shots");
    await page.getByRole("banner").getByRole("button", { name: WORDS.menu }).tap();
    const panel = page.getByRole("dialog");
    await expect(panel).toBeVisible();
    await page.setViewportSize({ width: 844, height: 390 });
    await expect(panel).toBeVisible();
    await page.setViewportSize({ width: 1_180, height: 820 });
    await expect(panel).toHaveCount(0);
    await expect(page.getByRole("complementary")).toBeVisible();
    await expect(page.getByRole("button", { name: WORDS.menu })).toHaveCount(0);
  });

  test("the fingers' helpers: a swipe scrolls a page", async ({ page }) => {
    await page.goto("/processing/active?profile=shots");
    await expect(page.getByText("Acquisition")).toBeVisible();
    const finger = await fingers(page);
    await finger.swipe({ x: 200, y: 700 }, { x: 200, y: 300 });
    await expect.poll(() => page.evaluate(() => window.scrollY)).toBeGreaterThan(100);
  });
});

test.describe("a phone sideways", () => {
  test.use(SIDEWAYS);

  test("the bar on top and the page's head compact", async ({ page }) => {
    await page.goto("/processing/active?profile=shots");
    const bar = page.getByRole("banner");
    await expect(bar).toContainText("Active");
    expect((await bar.boundingBox())!.height).toBeLessThanOrEqual(48);
    expect((await page.locator(".page-hero").boundingBox())!.height).toBeLessThanOrEqual(80);
    await bar.getByRole("button", { name: WORDS.menu }).tap();
    await expect(page.getByRole("dialog")).toBeVisible();
    await page.keyboard.press("Escape");
    await expect(page.getByRole("dialog")).toBeHidden();
  });
});

test.describe("a tablet", () => {
  test.use(TABLET);

  test("keeps the sidebar, its icons alone, and no menu button", async ({ page }) => {
    await page.goto("/processing/active?profile=shots");
    const sidebar = page.getByRole("complementary");
    await expect(sidebar).toBeVisible();
    expect((await sidebar.boundingBox())!.width).toBeLessThan(100);
    await expect(page.getByRole("button", { name: WORDS.menu })).toHaveCount(0);
  });
});
