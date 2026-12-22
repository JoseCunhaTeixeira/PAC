import { type Browser, expect, type Locator, type Page, test } from "@playwright/test";
import { API_URL } from "../playwright.config";
import { atThePicks, choosing, picking, say } from "./assistant";
import { boxed, computed, inverted, modelProfile, seeded } from "./made";
import { fingers, misfits, PHONE, SEVEN_INCH, SIDEWAYS, smallTargets, TABLET, WORDS } from "./touch";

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

  test("the run bar on a phone upright: packed at the screen's foot", async ({ page }) => {
    // Computed from the page: the bar as it stands after a run, its outcome and links under its
    // settings (a run another test makes while the page is open shows there too).
    await page.goto("/processing/active?profile=shots");
    const bar = page.locator(".run-bar");
    await bar.getByRole("button", { name: "Compute", exact: true }).tap();
    await expect(bar.locator(".run-bar-last").getByRole("link", { name: "Review" })).toBeVisible({ timeout: 120_000 });
    const box = (await bar.boundingBox())!;
    expect(Math.abs(box.y + box.height - 844)).toBeLessThanOrEqual(2);
    expect(box.height).toBeLessThanOrEqual(180);
    for (const control of await bar.locator("button, input, a[href]").all()) {
      const inside = (await control.boundingBox())!;
      expect(inside.x).toBeGreaterThanOrEqual(0);
      expect(inside.x + inside.width).toBeLessThanOrEqual(390);
      expect(inside.y + inside.height).toBeLessThanOrEqual(844);
    }
  });

  test("the chat on a phone: the conversation fills the screen, its box at the foot", async ({ page }) => {
    await page.goto("/processing/agent");
    const box = (await page.getByLabel("Your request").boundingBox())!;
    expect(box.y + box.height).toBeLessThanOrEqual(844);
    expect(844 - (box.y + box.height)).toBeLessThanOrEqual(24);
    const log = (await page.locator(".chat-scroll").boundingBox())!;
    const bar = (await page.getByRole("banner").boundingBox())!;
    expect(log.y).toBeGreaterThanOrEqual(bar.y + bar.height);
    expect(log.y + log.height).toBeLessThanOrEqual(box.y);
    // Its head's title on one line, the agent's buttons under it where they do not fit beside it.
    const title = page.locator(".chat-hero").getByRole("heading", { level: 1 });
    expect(await title.evaluate((h1) => h1.getBoundingClientRect().height / parseFloat(getComputedStyle(h1).fontSize))).toBeLessThan(2);
    // The page itself still: the conversation scrolls, most of the screen.
    expect(await page.evaluate(() => document.documentElement.scrollHeight - window.innerHeight)).toBeLessThanOrEqual(0);
    expect(log.height).toBeGreaterThanOrEqual((box.y - (bar.y + bar.height)) / 2);
  });

  test("a popup fills a phone's screen", async ({ page }) => {
    const filling = async (dialog: Locator) => {
      await expect(dialog).toBeVisible();
      const box = (await dialog.boundingBox())!;
      for (const [value, expected] of [
        [box.x, 0],
        [box.y, 0],
        [box.width, 390],
        [box.height, 844],
      ])
        expect(Math.abs(value - expected)).toBeLessThanOrEqual(1);
      await expect(dialog.getByRole("button", { name: "Close", exact: true }).last()).toBeInViewport();
    };
    await page.goto("/processing/agent");
    await page.getByRole("button", { name: /Scripted/ }).click();
    const settings = page.locator("dialog.settings-dialog");
    await filling(settings);
    await settings.getByRole("button", { name: "Close", exact: true }).click();
    // The assistant's choosing page, and over it a window's Pick by hand.
    await atThePicks(page);
    await filling(choosing(page));
    const window = choosing(page).locator(".question-window").filter({ has: page.locator(".question-window-picture") }).first();
    await window.getByRole("button", { name: "Pick by hand", exact: true }).click();
    await filling(picking(page));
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

test.describe("a phone sideways, its run bar", () => {
  test.use(SIDEWAYS);

  test("the run bar on a phone sideways: its controls on one row", async ({ page }) => {
    await page.goto("/processing/passive?profile=noise");
    const bar = page.locator(".run-bar");
    const main = bar.getByRole("button", { name: "Compute" });
    await expect(main).toBeVisible();
    const [button, info] = [(await main.boundingBox())!, (await bar.locator(".run-bar-next > *").first().boundingBox())!];
    expect(Math.abs(button.y + button.height / 2 - (info.y + info.height / 2))).toBeLessThanOrEqual(8);
    expect((await bar.boundingBox())!.height).toBeLessThanOrEqual(64);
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

test.describe("a phone upright, on what PAC made", () => {
  test.use(PHONE);
  // A run computed, picked at 2.5 and 5.5 m and inverted there; a drawing seeded; a profile modeled
  // (made again by the worker a failure restarts: the drawings once).
  let run = "";
  test.beforeAll(async ({ playwright }) => {
    test.setTimeout(300_000);
    const request = await playwright.request.newContext();
    run = await computed(request);
    await boxed(request, run, 2.5);
    await boxed(request, run, 5.5);
    await inverted(request, run, [2.5, 5.5]);
    const { drawings } = await (await request.get(`${API_URL}/modeling/drawings`)).json();
    if (!drawings.includes("touch-sized")) await seeded(request, "touch-sized");
    if (!drawings.includes("touch-modeled")) await modelProfile(request, "touch-modeled", () => {});
    await request.dispose();
  });
  const pages = () => {
    const at = encodeURIComponent(run);
    return {
      home: "/",
      active: "/processing/active?profile=shots",
      passive: "/processing/passive?profile=noise",
      "passive-active": "/processing/passive-active?profile=noise",
      picking: `/processing/dispersion-picking?run=${at}&xmid=2.5`,
      inversion: `/processing/seismic-inversion?run=${at}`,
      petro: `/processing/petro-inversion?run=${at}`,
      ...Object.fromEntries(["records", "dispersion", "inversion", "petro"].map((tab) => [`visualization ${tab}`, `/processing/visualization?profile=shots&run=${at}&tab=${tab}`])),
      agent: "/processing/agent",
      drawing: "/modeling/drawing?drawing=touch-sized",
      ...Object.fromEntries(["model", "meshes", "shots", "waves"].map((tab) => [`modeling ${tab}`, `/modeling/visualization?profile=touch-modeled&tab=${tab}`])),
    };
  };

  /** Each page on a screen of its own (a context each), `look` run on it once loaded. */
  async function eachPage(browser: Browser, screen: typeof PHONE, look: (page: Page, name: string) => Promise<void>) {
    const context = await browser.newContext({ ...screen, baseURL: test.info().project.use.baseURL });
    const page = await context.newPage();
    for (const [name, address] of Object.entries(pages())) {
      await page.goto(address);
      await page.waitForLoadState("networkidle");
      await look(page, name);
    }
    await context.close();
  }

  test("every page fits a phone upright, sideways, a tablet and a 7-inch one: nothing sideways, every plot and control within its card", async ({ browser }) => {
    test.setTimeout(400_000);
    const found: Record<string, string[]> = {};
    for (const [screenName, screen] of Object.entries({ phone: PHONE, sideways: SIDEWAYS, tablet: TABLET, "7-inch": SEVEN_INCH }))
      await eachPage(browser, screen, async (page, name) => {
        const wrong = await misfits(page);
        if (wrong.length) found[`${screenName} ${name}`] = wrong;
      });
    expect(found).toEqual({});
  });

  test("on a phone sideways, no plot taller than the screen less its bars", async ({ browser }) => {
    test.setTimeout(300_000);
    const found: Record<string, string[]> = {};
    await eachPage(browser, SIDEWAYS, async (page, name) => {
      const tall = await page.evaluate(() => {
        const bar = (selector: string) => document.querySelector(selector)?.getBoundingClientRect().height ?? 0;
        const room = window.innerHeight - bar(".top-bar") - bar(".run-bar");
        return [...document.querySelectorAll("canvas, svg")]
          .filter((plot) => !plot.closest("button, a, svg *") && plot.getBoundingClientRect().width >= 100)
          .map((plot) => plot.getBoundingClientRect().height)
          .filter((height) => height > room + 1)
          .map((height) => `a plot ${Math.round(height)} px tall, ${Math.round(room)} px between the bars`);
      });
      if (tall.length) found[name] = tall;
    });
    expect(found).toEqual({});
  });

  test("the Drawing page on a phone sideways: its section between the bars, as tall as they leave", async ({ browser }) => {
    const context = await browser.newContext({ ...SIDEWAYS, baseURL: test.info().project.use.baseURL });
    const page = await context.newPage();
    await page.goto(pages().drawing);
    const frame = page.locator(".section-plot");
    await expect(frame).toBeVisible();
    // The editor brought under the top bar, as a finger would scroll it.
    await page.evaluate(() => {
      const editor = document.querySelector(".modeling-editor")!.getBoundingClientRect().top;
      window.scrollBy(0, editor - document.querySelector(".top-bar")!.getBoundingClientRect().bottom);
    });
    const [box, top, foot] = [
      (await frame.boundingBox())!,
      (await page.locator(".top-bar").boundingBox())!,
      (await page.locator(".run-bar").boundingBox())!,
    ];
    expect(box.y).toBeGreaterThanOrEqual(top.y + top.height - 1);
    expect(box.y + box.height).toBeLessThanOrEqual(foot.y + 1);
    expect(box.height).toBeGreaterThanOrEqual(0.45 * 390);
    // Its run bar on one line, a profile modeled: what will run, the outcome, its links, the button.
    await page.goto("/modeling/drawing?drawing=touch-modeled");
    await expect(page.locator(".run-bar").getByText("Profile modeled")).toBeVisible();
    expect((await page.locator(".run-bar").boundingBox())!.height).toBeLessThanOrEqual(64);
    await context.close();
  });

  test("every control a finger's size on every page, the phone's menu open too, and on a tablet", async ({ page, browser }) => {
    test.setTimeout(300_000);
    const found: Record<string, string[]> = {};
    for (const [name, address] of Object.entries(pages())) {
      await page.goto(address);
      await page.waitForLoadState("networkidle");
      const small = await smallTargets(page);
      if (small.length) found[name] = small;
    }
    // The menu's links, open over the last page.
    await page.locator(".top-bar").getByRole("button", { name: WORDS.menu }).tap();
    const inMenu = await smallTargets(page);
    if (inMenu.length) found.menu = inMenu;
    await eachPage(browser, TABLET, async (tablet, name) => {
      const small = await smallTargets(tablet);
      if (small.length) found[`tablet ${name}`] = small;
    });
    expect(found).toEqual({});
  });

  test("fields keep their text selectable on a touch screen (an older iPhone types only where it can select)", async ({ page }) => {
    for (const address of [pages().active, pages().drawing]) {
      await page.goto(address);
      await page.waitForLoadState("networkidle");
      const unselectable = await page.evaluate(() =>
        [...document.querySelectorAll<HTMLElement>("input:not([type=checkbox]):not([type=radio]):not([type=range]):not([type=hidden]), textarea")]
          .filter((field) => field.getBoundingClientRect().width > 0 && getComputedStyle(field).userSelect === "none")
          .map((field) => field.getAttribute("aria-label") ?? field.id ?? field.tagName),
      );
      expect(unselectable, address).toEqual([]);
    }
  });

  test("a quick second tap on a button does not zoom the page (iOS's double tap)", async ({ page }) => {
    await page.goto(pages().drawing);
    await page.waitForLoadState("networkidle");
    const zoomable = await page.evaluate(() =>
      [...document.querySelectorAll<HTMLElement>("button, a[href], [role=tab], summary, label")]
        .filter((target) => target.getBoundingClientRect().width > 0 && getComputedStyle(target).touchAction !== "manipulation")
        .map((target) => target.getAttribute("aria-label") ?? target.textContent?.trim().slice(0, 30) ?? target.tagName),
    );
    expect(zoomable).toEqual([]);
  });

  test("a tip's hold ended by a second finger landing leaves the console quiet", async ({ page }) => {
    const said: string[] = [];
    page.on("console", (message) => {
      if (message.type() === "warning" || message.type() === "error") said.push(message.text());
    });
    await page.goto(pages().drawing);
    const receivers = page.getByRole("button", { name: "Receivers", exact: true });
    await receivers.scrollIntoViewIfNeeded();
    const box = (await receivers.boundingBox())!;
    const middle = { x: box.x + box.width / 2, y: box.y + box.height / 2 };
    await (await fingers(page)).holdThenSecond(middle, { x: middle.x + 120, y: middle.y + 200 });
    await page.waitForTimeout(300);
    expect(said.filter((text) => /preventDefault/i.test(text))).toEqual([]);
  });

  test("on a phone sideways, a plot follows the room as a run bar comes and grows", async ({ browser }) => {
    const context = await browser.newContext({ ...SIDEWAYS, baseURL: test.info().project.use.baseURL });
    const page = await context.newPage();
    // The picking's image, still (the Waves tab, playing, draws again each frame).
    await page.goto(pages().picking);
    await page.waitForLoadState("networkidle");
    const measured = () =>
      page.evaluate(() => {
        const bar = (selector: string) => document.querySelector(selector)?.getBoundingClientRect().height ?? 0;
        return {
          room: Math.floor(document.documentElement.clientHeight - bar(".top-bar") - bar(".run-bar")),
          heights: [...document.querySelectorAll("canvas")].map((plot) => plot.getBoundingClientRect().height),
        };
      });
    // The plots the room sizes: as tall as it (the picking's image).
    const before = await measured();
    const sized = before.heights.flatMap((height, i) => (Math.abs(height - before.room) <= 1 ? [i] : []));
    expect(sized.length).toBeGreaterThan(0);
    const over = async () => {
      const now = await measured();
      return Math.max(...sized.map((i) => now.heights[i] - now.room));
    };
    // A run bar drawn once the plots are (as a job's start draws it), then grown (its outcome, its
    // links): the plots follow at once, not at PAC's next poll, seconds later (the image's least
    // height, MIN_FIT_PLOT_H, below the room left).
    await page.locator("section.card", { has: page.locator("canvas") }).first().evaluate((card) => {
      const bar = document.createElement("div");
      bar.className = "run-bar";
      bar.style.height = "20px";
      card.after(bar);
    });
    await page.waitForTimeout(300);
    expect(await over()).toBeLessThanOrEqual(1);
    await page.locator(".run-bar").evaluate((bar: HTMLElement) => {
      bar.style.height = "30px";
    });
    await page.waitForTimeout(300);
    expect(await over()).toBeLessThanOrEqual(1);
    await context.close();
  });

  test("fields are 16 px on a touch screen, so a phone does not zoom into them", async ({ page }) => {
    for (const address of [pages().active, pages().drawing]) {
      await page.goto(address);
      await page.waitForLoadState("networkidle");
      const small = await page.evaluate(() =>
        [...document.querySelectorAll<HTMLElement>("input:not([type=checkbox]):not([type=radio]):not([type=range]):not([type=hidden]), select, textarea")]
          .filter((field) => field.getBoundingClientRect().width > 0 && parseFloat(getComputedStyle(field).fontSize) < 16)
          .map((field) => `${field.getAttribute("aria-label") ?? field.id ?? field.tagName} ${getComputedStyle(field).fontSize}`),
      );
      expect(small, address).toEqual([]);
    }
  });

  test("a hold on a control shows its tip, gone 2 s after the finger lifts; a tap acts without one", async ({ page }) => {
    await page.goto(pages().drawing);
    const receivers = page.getByRole("button", { name: "Receivers", exact: true });
    const shots = page.getByRole("button", { name: "Shots", exact: true });
    await receivers.scrollIntoViewIfNeeded();
    const finger = await fingers(page);
    const middle = async (button: typeof receivers) => {
      const box = (await button.boundingBox())!;
      return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
    };
    await finger.hold(await middle(receivers), 700);
    const tip = page.getByRole("tooltip");
    await expect(tip).toContainText(WORDS.tipPlace);
    await page.waitForTimeout(1_000);
    await expect(tip).toBeVisible();
    await page.waitForTimeout(1_500);
    await expect(tip).toHaveCount(0);
    await expect(receivers).toHaveAttribute("aria-pressed", "false");
    await finger.tap(await middle(shots));
    await expect(shots).toHaveAttribute("aria-pressed", "true");
    await page.waitForTimeout(500);
    await expect(tip).toHaveCount(0);
  });

  test("a tap between the windows' rail's cells opens the nearest window", async ({ page }) => {
    await page.goto(pages().picking);
    const cells = page.getByRole("listbox", { name: "Windows along the profile" }).getByRole("option");
    await expect(cells).toHaveCount(3);
    const [middle, last] = [(await cells.nth(1).boundingBox())!, (await cells.nth(2).boundingBox())!];
    // In the gap after the middle cell, past the finger's reach (Chromium moves a tap a few px onto a
    // button by itself), nearer the middle cell than the last.
    const gap = last.x - (middle.x + middle.width);
    expect(gap).toBeGreaterThan(20);
    const x = middle.x + middle.width + 10;
    expect(x).toBeLessThan((middle.x + middle.width / 2 + last.x + last.width / 2) / 2);
    await (await fingers(page)).tap({ x, y: middle.y + middle.height / 2 });
    await expect(page).toHaveURL(/xmid=5\.5/);
  });

  test("what a mouse sees on hover a touch screen shows: a layer's Copy and Remove, a conversation's Delete", async ({ page }) => {
    await page.goto(pages().inversion);
    await page.getByRole("button", { name: "Fixed", exact: true }).tap();
    const actions = page.locator(".layer-actions").first();
    await expect(actions.getByRole("button", { name: /^Copy / })).toBeVisible();
    await expect.poll(() => actions.evaluate((shown) => getComputedStyle(shown).opacity)).toBe("1");
    await page.goto(pages().agent);
    await say(page, "Kept.");
    await expect(page.locator('[data-kind="answer"]')).toHaveCount(1);
    await page.getByRole("button", { name: /Conversations/ }).tap();
    const row = page.getByRole("menu", { name: "Conversations" }).locator(".chat-menu-row").filter({ hasText: "Kept." }).first();
    await expect(row.getByRole("button", { name: "Delete", exact: true })).toBeVisible();
  });

  test("a text naming a mouse's click says a finger's words on a touch screen", async ({ page }) => {
    await page.goto(pages().drawing);
    await expect(page.getByRole("button", { name: "Add points", exact: true })).toHaveAttribute("data-tip", new RegExp(WORDS.tipPoint));
    await expect(page.getByRole("button", { name: "Outline", exact: true })).toHaveAttribute("data-tip", new RegExp(WORDS.tipOutline));
    await expect(page.getByRole("button", { name: "Receivers", exact: true })).toHaveAttribute("data-tip", new RegExp(WORDS.tipPlace));
    await expect(page.getByRole("button", { name: "Shots", exact: true })).toHaveAttribute("data-tip", new RegExp(WORDS.tipPlace));
    await page.goto(pages().picking);
    await expect(page.locator(".card-title", { hasText: "Windows" })).toHaveAttribute("data-tip", WORDS.pickingOne);
  });
});
