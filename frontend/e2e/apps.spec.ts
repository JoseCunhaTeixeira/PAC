import { expect, type Locator, type Page, test } from "@playwright/test";

// PAC's two apps, the switch atop the sidebar picking one: each app's pages in the sidebar, and a
// switch back opening the app's last page.

// Each app's pages, in its sidebar's order: their names and addresses (each app its own
// Visualization).
const PAGES = {
  Processing: [
    ["Home", "/"],
    ["AI agent", "/agent"],
    ["Active", "/active"],
    ["Passive", "/passive"],
    ["Passive-active", "/passive-active"],
    ["Dispersion picking", "/dispersion-picking"],
    ["Seismic inversion", "/seismic-inversion"],
    ["Petrophysical inversion", "/petro-inversion"],
    ["Visualization", "/visualization"],
  ],
  Modeling: [
    ["Computing", "/modeling"],
    ["Visualization", "/modeling/visualization"],
  ],
};

const sidebar = (page: Page) => page.getByRole("complementary");
const segment = (page: Page, name: "Processing" | "Modeling") =>
  page.getByRole("group", { name: "App" }).getByRole("button", { name, exact: true });

// No job running here: a page with nothing chosen would show the one of its kind that another
// spec runs meanwhile.
test.beforeEach(async ({ page }) => {
  await page.route("**/jobs", (route) => route.fulfill({ json: [] }));
});

async function shows(page: Page, app: "Processing" | "Modeling") {
  await expect(segment(page, app)).toHaveAttribute("aria-pressed", "true");
  const links = sidebar(page).locator("a.sidebar-link");
  await expect
    .poll(() => links.evaluateAll((all) => all.map((link) => [link.textContent, link.getAttribute("href")])))
    .toEqual(PAGES[app]);
}

test("the switch: each app's sidebar, and each app's last page opened again", async ({ page }) => {
  await page.goto("/visualization");
  await shows(page, "Processing");
  await sidebar(page).screenshot({ path: test.info().outputPath("processing-sidebar.png") });

  await segment(page, "Modeling").click();
  await expect(page).toHaveURL(/\/modeling$/);
  await shows(page, "Modeling");
  await sidebar(page).screenshot({ path: test.info().outputPath("modeling-sidebar.png") });

  // Back on Processing: its last page, then another page of it kept as its last.
  await segment(page, "Processing").click();
  await expect(page).toHaveURL(/\/visualization$/);
  await shows(page, "Processing");
  await sidebar(page).getByRole("link", { name: "Active", exact: true }).click();
  await expect(page).toHaveURL(/\/active$/);
  await segment(page, "Modeling").click();
  await expect(page).toHaveURL(/\/modeling$/);
  await segment(page, "Processing").click();
  await expect(page).toHaveURL(/\/active$/);
});

test("a page opened by its address shows its app", async ({ page }) => {
  // Modeling's Visualization, its row the one marked (not Computing's, the app's first).
  await page.goto("/modeling/visualization");
  await shows(page, "Modeling");
  const current = sidebar(page).locator('a.sidebar-link[aria-current="page"]');
  await expect(current).toHaveCount(1);
  await expect(current).toHaveAttribute("href", "/modeling/visualization");
  await page.goto("/modeling");
  await shows(page, "Modeling");
  // Processing never opened in this tab: its first page.
  await segment(page, "Processing").click();
  await expect(page).toHaveURL(/\/$/);
  await shows(page, "Processing");
});

test("the theme chosen comes back on a new visit", async ({ page }) => {
  await page.goto("/");
  const html = page.locator("html");
  await page.getByRole("button", { name: "Dark mode" }).click();
  await expect(html).toHaveAttribute("data-theme", "dark");
  await page.reload();
  await expect(html).toHaveAttribute("data-theme", "dark");
  await page.getByRole("button", { name: "Light mode" }).click();
  await page.reload();
  await expect(html).toHaveAttribute("data-theme", "light");
});

test("the sidebar collapses to its icons and expands, as chosen on every visit, its logo in one place, centred over the icons; a narrow window shows its icons alone", async ({
  page,
}) => {
  const menuOf = (visit: Page) => ({
    menu: sidebar(visit),
    active: sidebar(visit).getByRole("link", { name: "Active", exact: true }),
  });
  await page.goto("/active");
  const { menu, active } = menuOf(page);
  await expect(menu).toHaveCSS("width", "264px");
  await expect(active).not.toHaveAttribute("data-tip");
  await menu.screenshot({ path: test.info().outputPath("expanded-sidebar.png") });
  const logo = menu.getByRole("img", { name: "DeepWave logo" });
  const SAME_PLACE_PX = 1; // Two middles in the same place: under a pixel apart.
  const middleOf = async (shown: Locator) => {
    const box = (await shown.boundingBox())!;
    return box.x + box.width / 2;
  };
  const logoExpanded = await middleOf(logo);

  // Collapsed: the icons alone, each page named on its hover; the button where it was, under the
  // pointer, to expand again.
  const toggle = menu.getByRole("button", { name: /sidebar$/ });
  const expanded = (await toggle.boundingBox())!;
  await menu.getByRole("button", { name: "Collapse sidebar" }).click();
  await expect(menu).toHaveCSS("width", "72px");
  const collapsed = (await toggle.boundingBox())!;
  expect(Math.abs(collapsed.y - expanded.y)).toBeLessThan(1);
  expect(Math.abs(collapsed.x + collapsed.width / 2 - (expanded.x + expanded.width / 2))).toBeLessThan(4);
  await expect(active.locator("span")).toBeHidden();
  // The logo centred over the icons, where it stood expanded.
  const logoCollapsed = await middleOf(logo);
  expect(Math.abs(logoCollapsed - (await middleOf(active.locator("svg"))))).toBeLessThan(SAME_PLACE_PX);
  expect(Math.abs(logoCollapsed - logoExpanded)).toBeLessThan(SAME_PLACE_PX);
  await active.hover();
  await expect(page.getByRole("tooltip")).toHaveText("Active");
  await page.screenshot({ path: test.info().outputPath("collapsed-hover.png"), clip: { x: 0, y: 240, width: 320, height: 120 } });
  await page.mouse.move(700, 450);
  await menu.screenshot({ path: test.info().outputPath("collapsed-sidebar.png") });

  // Kept on a new visit (another tab), and expanded there again.
  const visit = await page.context().newPage();
  await visit.goto("/active");
  const again = menuOf(visit);
  await expect(again.menu).toHaveCSS("width", "72px");
  await again.menu.getByRole("button", { name: "Expand sidebar" }).click();
  await expect(again.menu).toHaveCSS("width", "264px");
  await expect(again.active.locator("span")).toBeVisible();
  await expect(again.active).not.toHaveAttribute("data-tip");

  // A narrow window: the icons alone, nothing to expand.
  await visit.setViewportSize({ width: 800, height: 900 });
  await expect(again.menu).toHaveCSS("width", "72px");
  await expect(again.active).toHaveAttribute("data-tip", "Active");
  await expect(again.menu.getByRole("button", { name: /sidebar$/ })).toHaveCount(0);
  await again.menu.screenshot({ path: test.info().outputPath("narrow-sidebar.png") });
});

test("each page's browser tab names its app, the home page's and the AI agent's none", async ({ page }) => {
  // Both apps have a Visualization: their tabs differ by the app.
  for (const [path, title] of [
    ["/", "PAC - Home"],
    ["/agent", "PAC - AI agent"],
    ["/active", "PAC - Processing - Active computing"],
    ["/visualization", "PAC - Processing - Visualization"],
    ["/modeling", "PAC - Modeling - Computing"],
    ["/modeling/visualization", "PAC - Modeling - Visualization"],
  ]) {
    await page.goto(path);
    await expect(page).toHaveTitle(title);
  }
});

test("PAC writes in its own fonts, the same on every computer: the page in Inter, code in JetBrains Mono, both loaded before a plot draws a word", async ({
  page,
}) => {
  // Every word a canvas draws, in which font, and whether that font was loaded then: a canvas
  // never draws its words again once its font comes.
  await page.addInitScript(() => {
    const drawn: [string, boolean][] = [];
    (window as unknown as { drawnFonts: [string, boolean][] }).drawnFonts = drawn;
    const fillText = CanvasRenderingContext2D.prototype.fillText;
    CanvasRenderingContext2D.prototype.fillText = function (this: CanvasRenderingContext2D, ...args) {
      drawn.push([this.font, document.fonts.check(this.font)]);
      return fillText.apply(this, args);
    };
  });
  await page.goto("/active?profile=shots");
  const geometry = page
    .locator(".card")
    .filter({ has: page.getByRole("heading", { name: "MASW windows" }) })
    .locator("figure.plot.geometry");
  await expect(geometry.locator(".plot-legend")).toContainText("receivers");
  const fonts = await page.evaluate(() => ({
    page: getComputedStyle(document.body).fontFamily,
    code: getComputedStyle(document.documentElement).getPropertyValue("--font-mono").trim(),
    loaded: [...document.fonts].filter((face) => face.status === "loaded").map((face) => face.family.replaceAll('"', "")),
  }));
  expect(fonts.page).toBe('"Inter Variable", sans-serif');
  expect(fonts.code).toBe('"JetBrains Mono Variable", monospace');
  expect(fonts.loaded).toEqual(expect.arrayContaining(["Inter Variable", "JetBrains Mono Variable"]));
  const drawn = await page.evaluate(() => (window as unknown as { drawnFonts: [string, boolean][] }).drawnFonts);
  expect(drawn.length).toBeGreaterThan(0);
  expect(drawn.filter(([font, loaded]) => !font.includes("Inter Variable") || !loaded)).toEqual([]);
});

test("an unknown address says so, and leads home", async ({ page }) => {
  await page.goto("/no-such-page");
  await expect(page.getByText("No page at this address")).toBeVisible();
  await page.getByRole("link", { name: "Open the home page" }).click();
  await expect(page).toHaveURL(/\/$/);
});
