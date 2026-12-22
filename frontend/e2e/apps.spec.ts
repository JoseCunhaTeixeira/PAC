import { expect, type Locator, type Page, test } from "@playwright/test";

// PAC's two apps, the switch atop the sidebar picking one (neither on the home page): each app's
// pages in the sidebar, and a switch back opening the app's last page.

// Each app's pages, in its sidebar's order: their names and addresses (each app its own
// Visualization).
const PAGES = {
  Processing: [
    ["AI agent", "/processing/agent"],
    ["Active", "/processing/active"],
    ["Passive", "/processing/passive"],
    ["Passive-active", "/processing/passive-active"],
    ["Dispersion picking", "/processing/dispersion-picking"],
    ["Seismic inversion", "/processing/seismic-inversion"],
    ["Petrophysical inversion", "/processing/petro-inversion"],
    ["Visualization", "/processing/visualization"],
  ],
  Modeling: [
    ["Drawing", "/modeling/drawing"],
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
  await page.goto("/processing/visualization");
  await shows(page, "Processing");
  await sidebar(page).screenshot({ path: test.info().outputPath("processing-sidebar.png") });

  await segment(page, "Modeling").click();
  await expect(page).toHaveURL(/\/modeling\/drawing$/);
  await shows(page, "Modeling");
  await sidebar(page).screenshot({ path: test.info().outputPath("modeling-sidebar.png") });

  // Back on Processing: its last page, then another page of it kept as its last.
  await segment(page, "Processing").click();
  await expect(page).toHaveURL(/\/processing\/visualization$/);
  await shows(page, "Processing");
  await sidebar(page).getByRole("link", { name: "Active", exact: true }).click();
  await expect(page).toHaveURL(/\/processing\/active$/);
  await segment(page, "Modeling").click();
  await expect(page).toHaveURL(/\/modeling\/drawing$/);
  await segment(page, "Processing").click();
  await expect(page).toHaveURL(/\/processing\/active$/);
});

test("a page opened by its address shows its app", async ({ page }) => {
  // Modeling's Visualization, its row the one marked (not Drawing's, the app's first).
  await page.goto("/modeling/visualization");
  await shows(page, "Modeling");
  const current = sidebar(page).locator('a.sidebar-link[aria-current="page"]');
  await expect(current).toHaveCount(1);
  await expect(current).toHaveAttribute("href", "/modeling/visualization");
  await page.goto("/modeling/drawing");
  await shows(page, "Modeling");
  // Processing never opened in this tab: its first page.
  await segment(page, "Processing").click();
  await expect(page).toHaveURL(/\/processing\/active$/);
  await shows(page, "Processing");
});

test("the home page, by the logo: no app chosen, no page listed; an app's segment opens its last page", async ({ page }) => {
  await page.goto("/modeling/visualization");
  await sidebar(page).getByRole("link", { name: /^DeepWave logo/ }).click();
  await expect(page).toHaveURL(/:\d+\/$/);
  for (const app of ["Processing", "Modeling"] as const) await expect(segment(page, app)).toHaveAttribute("aria-pressed", "false");
  await expect(sidebar(page).locator("a.sidebar-link")).toHaveCount(0);
  await sidebar(page).screenshot({ path: test.info().outputPath("home-sidebar.png") });
  await segment(page, "Modeling").click();
  await expect(page).toHaveURL(/\/modeling\/visualization$/);
  await shows(page, "Modeling");
  await page.goto("/");
  await segment(page, "Processing").click();
  await expect(page).toHaveURL(/\/processing\/active$/);
  await shows(page, "Processing");
});

test("a press held moves no page: a button's own nudge is not the page moving, and what the page's scroll does not move (the sidebar) is not held", async ({
  page,
}) => {
  await page.goto("/");
  // A button of the page's at its end, the page scrolled to it.
  await page.evaluate(() => {
    const button = document.createElement("button");
    button.textContent = "Held";
    document.querySelector(".app-main")!.append(button);
  });
  const held = page.getByRole("button", { name: "Held" });
  await held.scrollIntoViewIfNeeded();
  const scrolledPx = await page.evaluate(() => window.scrollY);
  expect(scrolledPx).toBeGreaterThan(0);
  const stays = async () => expect(Math.abs((await page.evaluate(() => window.scrollY)) - scrolledPx)).toBeLessThan(0.5);
  // Pressed as a hand presses it, a moment: the page stays while it is held, and after.
  const box = (await held.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.waitForTimeout(300);
  await stays();
  await page.mouse.up();
  await stays();
  // The sidebar's buttons, pressed as long, again and again: the page stays where it is.
  for (const name of ["Dark mode", "Light mode", "Dark mode", "Light mode"]) {
    await sidebar(page).getByRole("button", { name }).click({ delay: 300 });
    await stays();
  }
});

test("the brand's name centred on the sidebar, its lines from their left; its icons' hovers beside them where it shows them alone, its foot's buttons none", async ({
  page,
}) => {
  await page.goto("/");
  const side = sidebar(page);
  const name = side.locator(".sidebar-brand div");
  const [nameBox, sideBox] = [(await name.boundingBox())!, (await side.boundingBox())!];
  // The sidebar's middle: its inside, its right border (1 px) aside.
  expect(Math.abs(nameBox.x + nameBox.width / 2 - (sideBox.x + (sideBox.width - 1) / 2))).toBeLessThan(1);
  const [title, subtitle] = [(await name.locator("strong").boundingBox())!, (await name.locator("small").boundingBox())!];
  expect(Math.abs(title.x - subtitle.x)).toBeLessThan(0.5);
  const tip = page.getByRole("tooltip");
  const besideIt = async (element: Locator, text: string) => {
    await element.hover();
    await expect(tip).toHaveText(text);
    const [box, tipBox] = [(await element.boundingBox())!, (await tip.boundingBox())!];
    const gapPx = tipBox.x - (box.x + box.width);
    expect(gapPx > 0 && gapPx < 16 && tipBox.y < box.y + box.height && tipBox.y + tipBox.height > box.y).toBe(true);
  };
  // The foot's buttons, their icons alone: no hover, in either width.
  const noHover = async (name: string) => {
    await side.getByRole("button", { name }).hover();
    await page.waitForTimeout(400);
    await expect(tip).toHaveCount(0);
  };
  for (const name of ["Dark mode", "Light mode", "Collapse sidebar"]) await noHover(name);
  await side.getByRole("button", { name: "Collapse sidebar" }).click();
  await besideIt(segment(page, "Modeling"), "Modeling");
  for (const name of ["Dark mode", "Light mode", "Expand sidebar"]) await noHover(name);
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
  await page.goto("/processing/active");
  const { menu, active } = menuOf(page);
  await expect(menu).toHaveCSS("width", "264px");
  await expect(active).not.toHaveAttribute("data-tip");
  // The apps' switch named, without a hover.
  await expect(segment(page, "Modeling")).not.toHaveAttribute("data-tip");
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
  // The apps' switch, its icons alone, each named on its hover.
  await segment(page, "Modeling").hover();
  await expect(page.getByRole("tooltip")).toHaveText("Modeling");
  await page.screenshot({ path: test.info().outputPath("collapsed-hover.png"), clip: { x: 0, y: 240, width: 320, height: 120 } });
  await page.mouse.move(700, 450);
  await menu.screenshot({ path: test.info().outputPath("collapsed-sidebar.png") });

  // Kept on a new visit (another tab), and expanded there again.
  const visit = await page.context().newPage();
  await visit.goto("/processing/active");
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

test("a page takes the whole room beside the sidebar: its margins the same on both sides, the sidebar expanded or collapsed", async ({
  page,
}) => {
  await page.setViewportSize({ width: 1_920, height: 1_080 });
  await page.goto("/processing/active?profile=shots");
  const card = page.locator(".card").first();
  const MARGIN_PX = 1; // Two margins the same: under a pixel apart.
  // From the left of the room the page is given (beside the sidebar) to the card's, and from the
  // card's right to the room's (its scroll bar left out).
  const margins = async () => {
    const box = (await card.boundingBox())!;
    const room = await page.locator(".page").first().evaluate((shown) => {
      const parent = shown.parentElement!;
      const left = parent.getBoundingClientRect().left + parent.clientLeft;
      return { left, right: left + parent.clientWidth };
    });
    return [box.x - room.left, room.right - (box.x + box.width)];
  };
  const expanded = await margins();
  expect(Math.abs(expanded[0] - expanded[1])).toBeLessThan(MARGIN_PX);
  await sidebar(page).getByRole("button", { name: "Collapse sidebar" }).click();
  await expect(sidebar(page)).toHaveCSS("width", "72px");
  const collapsed = await margins();
  expect(Math.abs(collapsed[0] - expanded[0])).toBeLessThan(MARGIN_PX);
  expect(Math.abs(collapsed[1] - expanded[1])).toBeLessThan(MARGIN_PX);
});

test("every page's title and subtitle show whole in a 1 024 px window", async ({ page }) => {
  await page.setViewportSize({ width: 1_024, height: 768 });
  const paths = ["/processing/agent", "/processing/active", "/processing/passive-active", "/processing/passive", "/processing/dispersion-picking", "/processing/seismic-inversion", "/processing/petro-inversion", "/processing/visualization", "/modeling/drawing", "/modeling/visualization", "/modeling/soils", "/modeling/wavelets"];
  for (const path of paths) {
    await page.goto(path);
    for (const text of await page.locator(".page-hero h1, .page-hero .page-sub").all()) {
      const [cut, said] = await text.evaluate((shown) => [shown.scrollWidth > shown.clientWidth || shown.scrollHeight > shown.clientHeight, shown.textContent]);
      expect(cut, `${path}: ${said}`).toBe(false);
    }
    // Within the header, whose height stays.
    const hero = (await page.locator(".page-hero").boundingBox())!;
    const sub = (await page.locator(".page-hero .page-sub").boundingBox())!;
    expect(hero.height).toBe(118);
    expect(sub.y + sub.height).toBeLessThanOrEqual(hero.y + hero.height);
  }
});

test.describe("reduced motion asked", () => {
  test.use({ reducedMotion: "reduce" });

  test("no page's art moves: no animation left in it, by CSS or by the SVG's own", async ({ page }) => {
    const paths = ["/", "/processing/agent", "/processing/active", "/processing/passive-active", "/processing/passive", "/processing/dispersion-picking", "/processing/seismic-inversion", "/processing/petro-inversion", "/processing/visualization", "/modeling/drawing", "/modeling/visualization", "/modeling/soils", "/modeling/wavelets"];
    for (const path of paths) {
      await page.goto(path);
      const art = page.locator(".page-art, .hero-art");
      await expect(art).toHaveCount(1);
      const moving = await art.evaluate((one) => ({
        byCss: one.getAnimations({ subtree: true }).filter((animation) => animation.playState === "running").length,
        bySvg: [...one.querySelectorAll("animate, animateMotion, animateTransform, set")].map((animation) => animation.tagName),
      }));
      expect(moving, path).toEqual({ byCss: 0, bySvg: [] });
    }
  });
});

test("each page's browser tab names its app, the home page's and the AI agent's none", async ({ page }) => {
  // Both apps have a Visualization: their tabs differ by the app.
  for (const [path, title] of [
    ["/", "PAC - Home"],
    ["/processing/agent", "PAC - AI agent"],
    ["/processing/active", "PAC - Processing - Active computing"],
    ["/processing/visualization", "PAC - Processing - Visualization"],
    ["/modeling/drawing", "PAC - Modeling - Drawing"],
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
  await page.goto("/processing/active?profile=shots");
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

test("an address no page answers opens its app's first page, else the home page", async ({ page }) => {
  for (const [asked, opened] of [
    ["/processing", /\/processing\/active$/],
    ["/processing/no-such-page", /\/processing\/active$/],
    ["/modeling", /\/modeling\/drawing$/],
    ["/modeling/no-such-page", /\/modeling\/drawing$/],
    ["/no-such-page", /:\d+\/$/],
  ] as const) {
    await page.goto(asked);
    await expect(page).toHaveURL(opened);
  }
});

test("the selectors of what a page shows or edits say nothing on hover: its profile, run, drawing", async ({ page }) => {
  /** The field of the selector named `name` (its hint after it, where it has one): its label and
   * its box, neither with a hover. */
  const saysNothing = async (name: string) => {
    const field = page.locator("label.field").filter({ has: page.getByRole("combobox", { name: new RegExp(`^${name}`) }) });
    await expect(field).toBeVisible();
    await expect(field.locator("[data-tip]")).toHaveCount(0);
  };
  await page.goto("/processing/active");
  await saysNothing("Profile");
  await page.goto("/processing/visualization");
  await page.getByRole("combobox", { name: "Profile", exact: true }).selectOption("shots");
  for (const name of ["Profile", "Run"]) await saysNothing(name);
  await page.goto("/modeling/drawing");
  await saysNothing("Begin from");
});
