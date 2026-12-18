import { expect, type Locator, type Page, type Route, test } from "@playwright/test";
import { API_URL } from "../playwright.config";

// The AI agent's assistant on the backend's stored profile "shots", in active mode: PACo's own
// sets and questions, asked for the backend's scripted model (e2e/backend.py), which starts the
// line on "Take shots, active.", keeps the row a "Row n: …" names and notes anything else. Its
// questions open on the choosing page from the chat's button; the picks' windows open in a
// picking popup over it.

const START = "Take shots, active.";
// The longest a set or the line takes to come, on a slow runner.
const ASKED_MS = 120_000;

const chooseButton = (page: Page) => page.getByRole("button", { name: "Choose", exact: true });
const picksButton = (page: Page) => page.getByRole("button", { name: "Check the picks", exact: true });
const choosing = (page: Page) => page.locator("dialog.question-dialog");
const picking = (page: Page) => page.locator("dialog.picking-popup");
const userMessages = (page: Page) => page.locator('[data-kind="user"]');
// A window of the picks: its picture, a click on which leaves it out (or back in).
const windowPictures = (dialog: Locator) => dialog.locator(".question-window-picture");
// The picks' windows with a picture, which PACo's checks judge as the backend's stand-in does
// (e2e/backend.py): the last refused, the one before marked, every other passed.
const judgedWindows = (page: Page) =>
  choosing(page).locator(".question-window").filter({ has: page.locator(".question-window-picture") });

async function say(page: Page, text: string) {
  const box = page.getByLabel("Your request");
  await box.fill(text);
  await box.press("Enter");
}

/** The chat, a line started: its first set asked, the chat's button there. */
async function started(page: Page) {
  await page.goto("/processing/agent");
  await say(page, START);
  await expect(chooseButton(page)).toBeVisible({ timeout: ASKED_MS });
}

/** Each set's first row kept until the picks are asked: each set's button, as it read. */
async function firstRowsKept(page: Page): Promise<string[]> {
  await started(page);
  const words: string[] = [];
  while (!(await picksButton(page).isVisible())) {
    await chooseButton(page).click();
    await choosing(page).getByRole("radio").first().check();
    const button = choosing(page).locator(".question-foot").getByRole("button");
    words.push((await button.textContent()) ?? "");
    await button.click();
    await expect(userMessages(page)).toHaveCount(words.length + 1);
    await expect(chooseButton(page).or(picksButton(page))).toBeVisible({ timeout: ASKED_MS });
  }
  return words;
}

/** The picks asked, open on the choosing page. */
async function atThePicks(page: Page) {
  await firstRowsKept(page);
  await picksButton(page).click();
  await expect(choosing(page)).toBeVisible();
}

/** A lasso drawn around most of the popup's window image, its ridges inside. */
async function lasso(page: Page) {
  const canvas = picking(page).locator(".pick-grid canvas").first();
  await canvas.scrollIntoViewIfNeeded();
  const box = (await canvas.boundingBox())!;
  const at = (x: number, y: number) => [box.x + box.width * x, box.y + box.height * y] as const;
  const corners = [at(0.2, 0.15), at(0.8, 0.15), at(0.8, 0.85), at(0.2, 0.85), at(0.2, 0.15)];
  await page.mouse.move(...corners[0]);
  await page.mouse.down();
  for (const corner of corners.slice(1)) await page.mouse.move(...corner, { steps: 6 });
  await page.mouse.up();
}

test("the chat's button opens the choosing page while its question waits", async ({ page }) => {
  await page.goto("/processing/agent");
  await say(page, START);
  // While the set is made, no button: the answer runs.
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
  await expect(chooseButton(page)).toHaveCount(0);
  await expect(chooseButton(page)).toBeVisible({ timeout: ASKED_MS });
  await chooseButton(page).click();
  await expect(choosing(page)).toBeVisible();
  const href = await choosing(page).locator(".question-picture image").first().getAttribute("href");
  expect((await page.request.get(href!)).status()).toBe(200);
  await choosing(page).getByRole("button", { name: "Close", exact: true }).click();
  await expect(choosing(page)).toBeHidden();
  // A message of yours that answers nothing: the question still waits, its button under the
  // answer.
  await say(page, "What does the mute do?");
  await expect(page.getByText("Noted: What does the mute do?")).toBeVisible();
  await expect(chooseButton(page)).toHaveCount(1);
  await chooseButton(page).click();
  await expect(choosing(page)).toBeVisible();
});

test("a late answer from the server never shows an earlier question", async ({ page }) => {
  await started(page);
  // The conversation's events answered 2.5 s late, as by a backend busy imaging.
  await page.route(
    (url) => url.pathname.endsWith("/events"),
    async (route) => {
      const response = await route.fetch();
      await new Promise((resolve) => setTimeout(resolve, 2_500));
      await route.fulfill({ response });
    },
  );
  await chooseButton(page).click();
  const title = choosing(page).locator("h2");
  const first = (await title.textContent()) ?? "";
  await choosing(page).getByRole("radio").first().check();
  const sent = page.waitForRequest((request) => request.method() === "POST" && request.url().endsWith("/messages"));
  await choosing(page).locator(".question-foot").getByRole("button").click();

  // The row sent with its question as the chat's event names it.
  expect((await sent).postDataJSON().answering).toEqual({
    question: expect.stringMatching(/^shots\/assistant\/\d+\/questions\/1\.json$/),
    row: 1,
  });
  // Its message shown once, then the next step's set.
  await expect(chooseButton(page)).toBeVisible({ timeout: ASKED_MS });
  await expect(userMessages(page)).toHaveCount(2);
  await chooseButton(page).click();
  await expect(title).not.toHaveText(first);
});

test("an answer links each run its tools read inverted, its models and its sections, in Visualization", async ({
  page,
}) => {
  // The answer's runs stood in for: the scripted model inverts nothing.
  const folder = "shots/20261216-120000-abcd";
  await page.route(
    (url) => url.pathname.endsWith("/events"),
    async (route) => {
      const response = await route.fetch();
      const body = await response.json();
      for (const event of body.events) {
        if (event.kind === "answer") event.runs = [{ folder, stage: "inversion" }, { folder, stage: "petro" }];
      }
      await route.fulfill({ response, json: body });
    },
  );
  await page.goto("/processing/agent");
  await say(page, "Is it inverted?");
  const run = `/processing/visualization?run=${encodeURIComponent(folder)}`;
  const models = page.getByRole("link", { name: "See the models", exact: true });
  await expect(models).toHaveAttribute("href", `${run}&tab=inversion`);
  await expect(page.getByRole("link", { name: "See the sections", exact: true })).toHaveAttribute(
    "href",
    `${run}&tab=petro`,
  );
  await models.click();
  await expect(page).toHaveURL(/\/processing\/visualization\?run=shots%2F20261216-120000-abcd&tab=inversion$/);
});

test("the box is greyed while PACo computes", async ({ page }) => {
  await page.goto("/processing/agent");
  await say(page, START);
  const box = page.getByLabel("Your request");
  // While the set is made: nothing sent, Stop there.
  await expect(box).toBeDisabled();
  await expect(box).toHaveAttribute("placeholder", "PACo is computing. Stop it to change course.");
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
  // The set asked: the box takes a message again.
  await expect(chooseButton(page)).toBeVisible({ timeout: ASKED_MS });
  await expect(box).toBeEnabled();
});

test("the chat keeps your place while an answer comes", async ({ page }) => {
  await page.goto("/processing/agent");
  // A long message and its answer: the log scrolls.
  await say(page, Array.from({ length: 30 }, (_, i) => `Paragraph ${i + 1}.`).join("\n\n"));
  await expect(page.locator('[data-kind="answer"]')).toHaveCount(1);
  const log = page.getByRole("log");
  const latest = page.getByRole("button", { name: "Latest", exact: true });
  // A line started, then read from above while its set is made.
  await say(page, START);
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
  await expect(async () => {
    await log.evaluate((box) => {
      box.scrollTop = 100;
    });
    await expect(latest).toBeVisible({ timeout: 1_000 });
  }).toPass({ timeout: 10_000 });
  const kept = await log.evaluate((box) => box.scrollTop);
  // The set came: your place kept, the button's dot saying something came.
  await expect(chooseButton(page)).toHaveCount(1, { timeout: ASKED_MS });
  expect(Math.abs((await log.evaluate((box) => box.scrollTop)) - kept)).toBeLessThanOrEqual(1);
  await expect(latest.locator(".chat-to-bottom-dot")).toBeVisible();
  // Down to the latest, followed again: neither the button nor its dot.
  await latest.click();
  await expect
    .poll(() => log.evaluate((box) => box.scrollHeight - box.clientHeight - box.scrollTop))
    .toBeLessThanOrEqual(1);
  await expect(latest).toHaveCount(0);
});

test("a set imaged with a lower segment selection says so, and a failed window why, on hover", async ({ page }) => {
  // The set's question as PACo writes one where the line's selection kept no segment: its own
  // selection, and a window that failed in the first row.
  const why = "The FK selection kept none of the 30 segments (|FK ratio| > 0.2). Lower its threshold.";
  await page.route(`${API_URL}/agent/questions/**`, async (route) => {
    const response = await route.fetch();
    const question = await response.json();
    const [first, ...others] = question.rows;
    const failed = { ...first, pictures: [null, ...first.pictures.slice(1)], errors: first.pictures.map((_: unknown, place: number) => (place === 0 ? why : null)) };
    question.rows = [failed, ...others];
    question.lowered = {
      row: { label: "Threshold 0.1", detail: "by f-k energy", settings: { "SelectionFK.threshold": 0.1 } },
      threshold: 0.2,
      failed_count: 7,
      window_count: 120,
    };
    await route.fulfill({ response, json: question });
  });
  await started(page);
  await chooseButton(page).click();

  const chip = choosing(page).locator(".question-steps .chip", { hasText: "Segment selection threshold 0.1" });
  await expect(chip).toHaveAttribute("data-tip", "This set only: threshold 0.2 kept no segment in 7 of 120 windows");
  await expect(choosing(page).locator("tbody tr").first().locator(".question-none")).toHaveAttribute(
    "data-tip",
    `Failed: ${why}`,
  );
});

test("the choosing page never opens by itself", async ({ page }) => {
  await started(page);
  // The question waits, the chat polled meanwhile: the page stays closed until the button.
  await page.waitForTimeout(2_000);
  await expect(choosing(page)).toBeHidden();
  await expect(page.getByLabel("Your request")).toBeEditable();
});

test("keeping a row closes the page and sends its answer", async ({ page }) => {
  await started(page);
  await chooseButton(page).click();
  const keep = choosing(page).getByRole("button", { name: "Send", exact: true });
  await expect(keep).toBeDisabled();
  const second = choosing(page).getByRole("radio").nth(1);
  await second.check();
  const answer = (await second.getAttribute("aria-label"))!;
  expect(answer).toMatch(/^Row 2: \S/);
  await keep.click();
  await expect(choosing(page)).toBeHidden();
  await expect(userMessages(page).last()).toHaveText(answer);
  // The next step's set asked: nothing left running for the next test.
  await expect(chooseButton(page).or(picksButton(page))).toBeVisible({ timeout: ASKED_MS });
});

test("a remark alone is the answer", async ({ page }) => {
  await started(page);
  await chooseButton(page).click();
  const other = choosing(page).getByRole("textbox", { name: "Remark" });
  await other.fill("  Go back to the window length.  ");
  await choosing(page).getByRole("button", { name: "Send", exact: true }).click();
  await expect(choosing(page)).toBeHidden();
  await expect(userMessages(page).last()).toHaveText("Go back to the window length.");
  await expect(page.getByText("Noted: Go back to the window length.")).toBeVisible();
});

test("close returns to the chat, and the button opens the page again as it was left", async ({ page }) => {
  await started(page);
  await page.getByLabel("Your request").fill("A draft of mine");
  await chooseButton(page).click();
  const third = choosing(page).getByRole("radio").nth(2);
  await third.check();
  await choosing(page).getByRole("textbox", { name: "Remark" }).fill("Nearer shots too");
  await page.keyboard.press("Escape");
  await expect(choosing(page)).toBeHidden();
  // The chat as it was: its draft, its button.
  await expect(page.getByLabel("Your request")).toHaveValue("A draft of mine");
  await chooseButton(page).click();
  await expect(third).toBeChecked();
  await expect(choosing(page).getByRole("textbox", { name: "Remark" })).toHaveValue("Nearer shots too");
});

test("a remark is sent alone, in place of the row chosen", async ({ page }) => {
  await started(page);
  await chooseButton(page).click();
  await choosing(page).getByRole("radio").nth(1).check();
  await choosing(page).getByRole("textbox", { name: "Remark" }).fill("  Nearer shots next.  ");
  await choosing(page).getByRole("button", { name: "Send", exact: true }).click();
  await expect(choosing(page)).toBeHidden();
  await expect(userMessages(page).last()).toHaveText("Nearer shots next.");
  // No row kept: the set still waits.
  await expect(page.getByText("Noted: Nearer shots next.")).toBeVisible();
  await expect(chooseButton(page)).toHaveCount(1);
});

test("at the picks a remark is sent alone, nothing inverted", async ({ page }) => {
  await atThePicks(page);
  const dialog = choosing(page);
  await expect(dialog.getByRole("button", { name: "Invert", exact: true })).toBeEnabled();
  await dialog.getByRole("textbox", { name: "Remark" }).fill("Pick 20 to 40 m again below 30 Hz.");
  await expect(dialog.getByRole("button", { name: "Invert", exact: true })).toHaveCount(0);
  await dialog.getByRole("button", { name: "Send", exact: true }).click();
  await expect(userMessages(page).last()).toHaveText("Pick 20 to 40 m again below 30 Hz.");
  await expect(page.getByText("Noted: Pick 20 to 40 m again below 30 Hz.")).toBeVisible();
  await expect(picksButton(page)).toHaveCount(1);
});

test("the button reads Compute on the set that computes the line", async ({ page }) => {
  const words = await firstRowsKept(page);
  // Each set asks the next step, the last computes the line.
  expect(words.length).toBeGreaterThan(1);
  expect(words).toEqual([...Array<string>(words.length - 1).fill("Send"), "Compute"]);
});

test("the answer bar's button lines up with its box", async ({ page }) => {
  await started(page);
  await chooseButton(page).click();
  const box = (await choosing(page).getByRole("textbox", { name: "Remark" }).boundingBox())!;
  const button = (await choosing(page).locator(".question-foot").getByRole("button").boundingBox())!;
  expect(Math.abs(box.y + box.height - (button.y + button.height))).toBeLessThanOrEqual(1);
});

test("the picks show every window, mark some left out, and invert", async ({ page }) => {
  await atThePicks(page);
  const dialog = choosing(page);
  // The line's picked pseudo-section, then every window along the line.
  await expect(dialog.locator(".question-section")).toBeVisible();
  const detail = await dialog.locator(".question-windows-count").textContent();
  const windowCount = Number(/(\d+) windows/.exec(detail ?? "")?.[1]);
  await expect(dialog.locator(".question-window")).toHaveCount(windowCount);
  // Each picture served: the windows' pictures of the line's run, as a set's.
  for (const image of await dialog.locator(".question-picture image").all())
    expect((await page.request.get((await image.getAttribute("href"))!)).status()).toBe(200);
  const pictures = windowPictures(dialog);
  const [first, second] = [pictures.nth(0), pictures.nth(1)];
  await first.click();
  await second.click();
  await expect(first).toHaveAttribute("aria-pressed", "true");
  await second.click();
  await expect(second).toHaveAttribute("aria-pressed", "false");
  const leftOut = (await first.getAttribute("data-xmid-m"))!;
  // The last refused by PACo's checks: left out from the start.
  const refused = (await pictures.last().getAttribute("data-xmid-m"))!;
  // Closed and opened again: the marks kept.
  await dialog.getByRole("button", { name: "Close", exact: true }).click();
  await picksButton(page).click();
  await expect(first).toHaveAttribute("aria-pressed", "true");
  await dialog.getByRole("button", { name: "Invert", exact: true }).click();
  await expect(dialog).toBeHidden();
  await expect(userMessages(page).last()).toHaveText(`Invert, leaving out ${leftOut} m and ${refused} m`);
});

test("a refused window starts left out and a click takes it back", async ({ page }) => {
  await atThePicks(page);
  const dialog = choosing(page);
  const refused = judgedWindows(page).last();
  await expect(refused.locator(".question-window-badge")).toHaveText("Refused");
  await expect(judgedWindows(page).locator(".question-window-badge")).toHaveText(["Marked", "Refused"]);
  // The windows' head counts them.
  await expect(dialog.locator(".question-windows-count")).toContainText("1 refused, 1 marked");
  const picture = refused.locator(".question-window-picture");
  await expect(picture).toHaveAttribute("aria-pressed", "true");
  await picture.click();
  await expect(picture).toHaveAttribute("aria-pressed", "false");
  await dialog.getByRole("button", { name: "Invert", exact: true }).click();
  await expect(userMessages(page).last()).toHaveText("Invert, leaving none out");
});

test("a window's marks show on its hover", async ({ page }) => {
  await atThePicks(page);
  const windows = judgedWindows(page);
  const count = await windows.count();
  const [marked, refused] = [windows.nth(count - 2), windows.nth(count - 1)];
  const picture = (window: Locator) => window.locator(".question-window-picture");
  // What the check is, then each mark's line, then what a click does.
  await expect(picture(refused)).toHaveAttribute(
    "data-tip",
    "Refused\n40 % of its wavelength range at 330-345 m/s: the air wave.\nLeft out\nClick to invert it again",
  );
  await expect(picture(marked)).toHaveAttribute(
    "data-tip",
    "Marked\nProminence 1.2, under 1.5: a faint ridge.\nClick to leave it out",
  );
  await expect(picture(windows.first())).toHaveAttribute("data-tip", "Click to leave it out");
  // Picked by hand here: yours, passed, and back in.
  await refused.getByRole("button", { name: "Pick by hand", exact: true }).click();
  await picking(page).getByRole("textbox", { name: "Mode number" }).fill("0");
  await lasso(page);
  await picking(page).getByRole("button", { name: "3 Pick", exact: true }).click();
  await picking(page).getByRole("button", { name: "Close", exact: true }).click();
  await expect(picture(refused)).toHaveAttribute("data-tip", "Picked by you\nClick to leave it out");
  await expect(picture(refused)).toHaveAttribute("aria-pressed", "false");
  await expect(refused.locator(".question-window-badge")).toHaveCount(0);
});

test("pick by hand opens the picking popup over the choosing page, and a lassoed curve shows on the window's picture", async ({
  page,
}) => {
  await atThePicks(page);
  const window = choosing(page).locator(".question-window").filter({ has: page.locator(".question-window-picture") }).first();
  await window.getByRole("button", { name: "Pick by hand", exact: true }).click();
  await expect(picking(page)).toBeVisible();
  await expect(choosing(page)).toBeVisible();
  // A curve of a mode of its own lassoed: shown in the popup, then on the window's picture.
  await picking(page).getByRole("textbox", { name: "Mode number" }).fill("1");
  await lasso(page);
  await picking(page).getByRole("button", { name: "3 Pick", exact: true }).click();
  await expect(picking(page).locator(".curve-list").getByText("rayleigh_1")).toBeVisible();
  await expect(window.locator('[data-mode="1"]')).toHaveCount(1);
  await picking(page).getByRole("button", { name: "Close", exact: true }).click();
  await expect(picking(page)).toBeHidden();
  await expect(choosing(page)).toBeVisible();
});

test("a lasso in the picking popup draws though the page's selection holds its image, and selects nothing", async ({
  page,
}) => {
  await atThePicks(page);
  const pickable = choosing(page).locator(".question-window").filter({ has: page.locator(".question-window-picture") }).first();
  await pickable.getByRole("button", { name: "Pick by hand", exact: true }).click();
  const canvas = picking(page).locator(".pick-grid canvas").first();
  await canvas.scrollIntoViewIfNeeded();
  const image = (await canvas.boundingBox())!;
  const title = (await picking(page).locator(".modal-head h2").boundingBox())!;
  const pick = picking(page).getByRole("button", { name: "3 Pick", exact: true });
  const picked = () => page.waitForRequest((request) => request.method() === "POST" && request.url().endsWith("/picks/lasso"));
  await picking(page).getByRole("textbox", { name: "Mode number" }).fill("1");

  // The image in the page's selection (a drag from the title down past it, a slip of the hand):
  // a lasso on it still draws, never the browser's drag of the selection, and picks.
  await page.mouse.move(title.x - 20, title.y + title.height / 2);
  await page.mouse.down();
  await page.mouse.move(image.x + image.width / 2, image.y + image.height + 20, { steps: 10 });
  await page.mouse.up();
  expect(await page.evaluate(() => document.getSelection()?.toString())).toContain("xmid");
  await lasso(page);
  await expect(pick).toBeEnabled();
  let sent = picked();
  await pick.click();
  await sent;
  // After a double-click on the image, too.
  await canvas.dblclick({ position: { x: image.width / 2, y: image.height / 2 } });
  await lasso(page);
  await expect(pick).toBeEnabled();
  sent = picked();
  await pick.click();
  await sent;
  // A drag from the image across the popup's title selects nothing.
  await page.evaluate(() => document.getSelection()?.removeAllRanges());
  await page.mouse.move(image.x + image.width / 2, image.y + image.height / 2);
  await page.mouse.down();
  await page.mouse.move(title.x + title.width / 2, title.y + title.height / 2, { steps: 10 });
  await page.mouse.up();
  expect(await page.evaluate(() => document.getSelection()?.isCollapsed ?? true)).toBe(true);
});

test("a wrong reach holds Auto-pick back in the picking popup, as on the picking page", async ({ page }) => {
  await atThePicks(page);
  const window = choosing(page).locator(".question-window").filter({ has: page.locator(".question-window-picture") }).first();
  await window.getByRole("button", { name: "Pick by hand", exact: true }).click();
  const autoPick = picking(page).getByRole("button", { name: "Auto-pick rayleigh_0" });
  const reach = picking(page).getByRole("spinbutton", { name: "Longest wavelength Auto-pick keeps" });
  await reach.fill("0");
  await expect(autoPick).toBeDisabled();
  await reach.fill("");
  await expect(autoPick).toBeEnabled();
});

test("the picking popup changes nothing while a job works on the line's run, and is free again once it stops", async ({
  page,
  request,
}) => {
  await atThePicks(page);
  // The line's run, the profile's newest; an inversion of its first window long enough to be
  // watched (a million iterations a chain), stopped once seen.
  const profiles: { profile: string; runs: { folder: string }[] }[] = await (await request.get(`${API_URL}/runs`)).json();
  const run = profiles.find((one) => one.profile === "shots")!.runs[0].folder;
  const window = judgedWindows(page).first();
  const xmidM = Number(await window.locator(".question-window-picture").getAttribute("data-xmid-m"));
  const prior = {
    kind: "fixed",
    layers: [
      { max_shear_velocity_m_per_s: 400, max_thickness_m: 5 },
      { max_shear_velocity_m_per_s: 400, min_thickness_m: null, max_thickness_m: null },
    ],
  };
  const sampling = { iteration_count: 1_000_000, burn_in_count: 100, chain_count: 2 };
  const posted = await request.post(`${API_URL}/jobs/inversion`, {
    data: { folder: run, positions_m: [xmidM], workers: 1, modes: [0], prior, sampling },
  });
  expect(posted.ok()).toBe(true);
  let job = await posted.json();
  await expect
    .poll(async () => (job = await (await request.get(`${API_URL}/jobs/${job.id}`)).json()).state, { timeout: 60_000 })
    .toBe("running");
  const held = picking(page).getByText(/^In use by an inversion job\./);
  const autoPick = picking(page).getByRole("button", { name: "Auto-pick rayleigh_0" });
  const deletion = picking(page).locator(".curve-list button").first();
  try {
    await window.getByRole("button", { name: "Pick by hand", exact: true }).click();
    await expect(held).toBeVisible();
    await expect(autoPick).toBeDisabled();
    await expect(deletion).toBeDisabled();
    await page.screenshot({ path: test.info().outputPath("popup-held.png") });
  } finally {
    await request.post(`${API_URL}/jobs/${job.id}/stop`);
  }
  await expect(held).toHaveCount(0, { timeout: 15_000 });
  await expect(autoPick).toBeEnabled();
  await expect(deletion).toBeEnabled();
});

test("the left-out marks outlive a message answered meanwhile", async ({ page }) => {
  await atThePicks(page);
  const pictures = windowPictures(choosing(page));
  await pictures.first().click();
  await expect(pictures.first()).toHaveAttribute("aria-pressed", "true");
  await choosing(page).getByRole("button", { name: "Close", exact: true }).click();
  // The page made again once the answer came: its marks as they were.
  await say(page, "What does a pick show?");
  await expect(page.getByText("Noted: What does a pick show?")).toBeVisible();
  await picksButton(page).click();
  await expect(pictures.first()).toHaveAttribute("aria-pressed", "true");
});

test("escape in the picking popup closes it alone, the left-out marks kept", async ({ page }) => {
  await atThePicks(page);
  const pictures = windowPictures(choosing(page));
  await pictures.first().click();
  const window = choosing(page).locator(".question-window").filter({ has: page.locator(".question-window-picture") }).nth(1);
  await window.getByRole("button", { name: "Pick by hand", exact: true }).click();
  await expect(picking(page)).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(picking(page)).toBeHidden();
  await expect(choosing(page)).toBeVisible();
  await expect(pictures.first()).toHaveAttribute("aria-pressed", "true");
});

test("a step's set opens read-only from the run's history, the row kept marked", async ({ page }) => {
  // A line PACo computed, each set's first row kept: its run the newest, its history its steps.
  const answered = await firstRowsKept(page);
  await page.goto("/processing/visualization");
  await page.getByRole("combobox", { name: "Profile", exact: true }).selectOption("shots");
  await expect(page.locator(".viz-run-title .badge", { hasText: /^PACo$/ })).toHaveAttribute("data-tip", "Made with PACo");
  await expect(page.locator("summary", { hasText: "Why these settings" })).toHaveCount(0);
  await page.locator("summary", { hasText: /^History$/ }).click();
  // A row a moment: when, where, who and what. Each set answered the user's, its set to see; a
  // step of one row kept by PACo (the line's 12 receivers offer one window length), and the line
  // it computed, PACo's, no set to see.
  const history = page.locator("table.viz-history");
  await expect(history.locator("thead th")).toHaveText(["When", "Where", "Who", "What"]);
  const rows = history.locator("tbody tr");
  const at = (where: string) => rows.filter({ has: page.locator("td:nth-child(2)", { hasText: new RegExp(`^${where}$`) }) });
  const by = (who: string) => rows.filter({ has: page.locator(".badge", { hasText: new RegExp(`^${who}$`) }) });
  await expect(by("User")).toHaveCount(answered.length);
  await expect(at("Window length").locator(".badge")).toHaveText("PACo");
  await expect(at("Line").locator(".badge")).toHaveText("PACo");
  await expect(by("PACo").getByRole("button", { name: "See the set" })).toHaveCount(0);
  const step = by("User").first().getByRole("button", { name: "See the set" });
  await expect(step).toBeVisible();
  await step.click();
  // The set as it was asked, nothing to send: its first row kept, marked.
  const dialog = choosing(page);
  await expect(dialog).toBeVisible();
  await expect(dialog.locator(".question-foot")).toHaveCount(0);
  const kept = dialog.locator("tr.selected");
  await expect(kept).toHaveCount(1);
  await expect(kept).toContainText("Kept");
  await expect(dialog.getByRole("radio").first()).toBeChecked();
  for (const radio of await dialog.getByRole("radio").all()) await expect(radio).toBeDisabled();
  await dialog.getByRole("button", { name: "Close", exact: true }).click();
  await expect(dialog).toBeHidden();
});

test("a kept row's label hides the images scrolled under it, as every row's does", async ({ page }) => {
  await started(page);
  await chooseButton(page).click();
  const dialog = choosing(page);
  await dialog.getByRole("radio").nth(1).check();
  // Scrolled along, the images pass under the rows' labels: each label solid, the kept one too.
  await dialog.locator(".question-table-wrap").evaluate((wrap) => {
    wrap.scrollLeft = 260;
  });
  const labels = dialog.locator("tbody th");
  await expect(labels.first()).toBeVisible();
  for (const label of await labels.all()) {
    const background = await label.evaluate((cell) => getComputedStyle(cell).backgroundColor);
    expect(background, "a label's background lets what scrolls under it show").not.toMatch(/rgba\(.*,\s*0(\.\d+)?\)|\/\s*0(\.\d+)?\)/);
  }
});

/** The pixels of the page's `clip` that hold a colour (an image's), not white, greys or a faint
 * tint: decoded on the page itself. */
async function colouredPixels(page: Page, clip: { x: number; y: number; width: number; height: number }) {
  const png = (await page.screenshot({ clip })).toString("base64");
  return page.evaluate(async (base64) => {
    const bitmap = await createImageBitmap(await (await fetch(`data:image/png;base64,${base64}`)).blob());
    const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
    const context = canvas.getContext("2d")!;
    context.drawImage(bitmap, 0, 0);
    const { data } = context.getImageData(0, 0, bitmap.width, bitmap.height);
    let count = 0;
    for (let index = 0; index < data.length; index += 4) {
      const channels = [data[index], data[index + 1], data[index + 2]];
      if (Math.max(...channels) - Math.min(...channels) > 40) count += 1;
    }
    return count;
  }, png);
}

test("no image shows between the table's top edge and the header stuck to it, at a zoom between device pixels", async ({
  browser,
}) => {
  // At 125 %, the table's top edge falls between device pixels, as a browser's zoom may set it.
  const context = await browser.newContext({ deviceScaleFactor: 1.25, viewport: { width: 1_440, height: 900 } });
  const page = await context.newPage();
  await started(page);
  await chooseButton(page).click();
  const wrap = choosing(page).locator(".question-table-wrap");
  await expect(wrap.locator("tbody image").first()).toBeVisible();
  await page.waitForLoadState("networkidle");
  const box = (await wrap.boundingBox())!;
  const label = (await wrap.locator("tbody th").first().boundingBox())!;
  // A strip from the edge into the header, short of its words, over the images' columns.
  const strip = { x: label.x + label.width, y: box.y, width: box.x + box.width - label.x - label.width - 2, height: 5 };
  const seen: number[] = [];
  for (let offset = 30; offset <= 130; offset += 2) {
    await wrap.evaluate((element, scrolled) => {
      element.scrollTo(0, scrolled);
    }, offset);
    if ((await colouredPixels(page, strip)) > 0) seen.push(offset);
  }
  expect(seen, "the offsets scrolled down at which an image shows above the header").toEqual([]);
  await context.close();
});

const settings = (page: Page) => page.locator("dialog.settings-dialog");
const choiceField = (page: Page, label: string) => settings(page).getByRole("textbox", { name: new RegExp(`^${label}`) });
const settingsButton = (page: Page, name: string) => settings(page).getByRole("button", { name, exact: true });
const advancedFold = (page: Page) => settings(page).locator("summary", { hasText: "Advanced settings" });
// Why a choice was refused, under its field.
const choiceError = (page: Page, label: string) =>
  settings(page)
    .locator(".field", { has: page.getByRole("textbox", { name: new RegExp(`^${label}`) }) })
    .getByRole("alert");

/** The agent's settings popup, opened from the chat's model badge. */
async function openSettings(page: Page) {
  await page.getByRole("button", { name: /Scripted/ }).click();
  await expect(settings(page)).toBeVisible();
}

test("the assistant's choices change in the agent's settings, one field or all back to PACo's", async ({ page }) => {
  await page.goto("/processing/agent");
  await openSettings(page);
  const segments = choiceField(page, "Segments, passive line");
  const reset = settingsButton(page, "Segments, passive line: back to PACo's value");
  await expect(segments).toBeHidden(); // folded until opened
  await advancedFold(page).click();
  await expect(segments).toHaveValue("3, 5, 7, 10, 15");
  await expect(reset).toBeHidden(); // an arrow only beside a value not PACo's

  await segments.fill("3, 20");
  await settingsButton(page, "Save").click();
  await expect(settings(page)).toBeHidden();
  await openSettings(page);
  await expect(advancedFold(page)).toContainText("1 changed");
  await advancedFold(page).click();
  await expect(segments).toHaveValue("3, 20");

  await reset.click();
  await expect(segments).toHaveValue("3, 5, 7, 10, 15");
  await segments.fill("4");
  await settingsButton(page, "Defaults").click();
  await expect(segments).toHaveValue("3, 5, 7, 10, 15");
  await settingsButton(page, "Save").click();
  await expect(settings(page)).toBeHidden();
  await openSettings(page);
  await expect(advancedFold(page)).not.toContainText("changed");
  await advancedFold(page).click();
  await expect(segments).toHaveValue("3, 5, 7, 10, 15");
  await expect(reset).toBeHidden();
});

test("the chat keeps its conversation on a return to the page once the settings were saved", async ({ page }) => {
  await page.goto("/processing/agent");
  const context = settings(page).getByRole("spinbutton", { name: /^Context/ });
  await openSettings(page);
  await context.fill("20000");
  await settingsButton(page, "Save").click();
  await expect(settings(page)).toBeHidden();
  await say(page, "Hello there.");
  await expect(page.locator('[data-kind="answer"]')).toHaveCount(1);

  // Away to another page and back: the same conversation.
  const sidebar = page.getByRole("complementary");
  await sidebar.getByRole("link", { name: "Visualization", exact: true }).click();
  await sidebar.getByRole("link", { name: "AI agent", exact: true }).click();
  await expect(userMessages(page)).toHaveText(["Hello there."]);

  // The model's settings back, for the tests after.
  await openSettings(page);
  await context.fill("");
  await settingsButton(page, "Save").click();
  await expect(settings(page)).toBeHidden();
});

test("an answer's table is drawn as a table, its cells as the rest of the answer", async ({ page }) => {
  await page.goto("/processing/agent");
  await say(page, "Profiles:\n| Profile | Kind |\n|---|:---:|\n| `ge_active_p1` | active |\n| sreg | **passive** |");

  const answer = page.locator('[data-kind="answer"]');
  await expect(answer).toHaveCount(1);
  await expect(answer.locator("table thead th")).toHaveText(["Profile", "Kind"]);
  await expect(answer.locator("table tbody tr")).toHaveCount(2);
  await expect(answer.locator("table tbody td code")).toHaveText("ge_active_p1");
  await expect(answer.locator("table tbody td strong")).toHaveText("passive");
  await expect(answer).not.toContainText("|");
});

test("saving another model says the conversations end: before the save, after it, and in another tab", async ({ page, context }) => {
  await page.goto("/processing/agent");
  await say(page, "Here.");
  await expect(page.locator('[data-kind="answer"]')).toHaveCount(1);
  const other = await context.newPage();
  await other.goto("/processing/agent");
  await say(other, "There.");
  await expect(other.locator('[data-kind="answer"]')).toHaveCount(1);

  const contextField = settings(page).getByRole("spinbutton", { name: /^Context/ });
  const cleared = /The conversations were cleared/;
  await openSettings(page);
  await expect(settings(page).getByText("Saving clears the conversations")).toHaveCount(0);
  await contextField.fill("20000");
  await expect(settings(page).getByText("Saving clears the conversations")).toBeVisible();
  await settingsButton(page, "Save").click();
  await expect(settings(page)).toBeHidden();
  await expect(page.locator(".chat-error")).toHaveText(cleared);

  // The other tab's next message: in a new conversation, said.
  await say(other, "Still there?");
  await expect(other.locator('[data-kind="answer"]')).toHaveCount(1);
  await expect(userMessages(other)).toHaveText(["Still there?"]);
  await expect(other.locator(".chat-error")).toHaveText(cleared);
  await other.close();

  // The model's settings back, for the tests after.
  await openSettings(page);
  await contextField.fill("");
  await settingsButton(page, "Save").click();
  await expect(settings(page)).toBeHidden();
});

test("a message sent shows at once, the turn before it no longer drawn as running", async ({ page }) => {
  await page.goto("/processing/agent");
  await say(page, "First.");
  await expect(page.locator('[data-kind="answer"]')).toHaveCount(1);
  // The conversation read late (a slow link): the message shows before the server's events hold it.
  const late = async (route: Route) => {
    await new Promise((done) => setTimeout(done, 3_000));
    await route.continue();
  };
  await page.route("**/agent/sessions/*/events*", late);
  await say(page, "Second.");

  await expect(userMessages(page)).toHaveText(["First.", "Second."], { timeout: 1_500 });
  await expect(page.locator(".chat-turn", { hasText: "First." }).locator(".chat-thinking")).toHaveCount(0);
  await expect(page.locator(".chat-turn", { hasText: "Second." }).locator(".chat-thinking")).toBeVisible();
  await page.unroute("**/agent/sessions/*/events*", late);
  await expect(page.locator('[data-kind="answer"]')).toHaveCount(2);
  await expect(userMessages(page)).toHaveText(["First.", "Second."]);
});

test("a message sent twice before it is taken is sent once", async ({ page }) => {
  await page.goto("/processing/agent");
  const conversations = async () => ((await (await page.request.get(`${API_URL}/agent/sessions`)).json()) as unknown[]).length;
  const before = await conversations();
  const box = page.getByLabel("Your request");
  await box.fill("Once only.");
  await box.press("Enter");
  await box.press("Enter");

  await expect(page.locator('[data-kind="answer"]')).toHaveCount(1);
  // One conversation made, the message in it once.
  expect(await conversations()).toBe(before + 1);
  await expect(userMessages(page)).toHaveText(["Once only."]);
});

test("a choice PACo refuses is said under its field and nothing is saved", async ({ page }) => {
  await page.goto("/processing/agent");
  await openSettings(page);
  await advancedFold(page).click();
  const lengths = choiceField(page, "Window lengths");

  await lengths.fill("2, 5");
  await settingsButton(page, "Save").click();
  await expect(settings(page).getByRole("alert").filter({ hasText: "Input should be greater than or equal to 3" })).toBeVisible();
  await choiceField(page, "Farthest shot, passive-active line").fill("1, 1,5, 2");
  await advancedFold(page).click(); // folded again: the refusal opens it
  await settingsButton(page, "Save").click();
  await expect(settings(page).getByRole("alert").filter({ hasText: "Write 1.5, not 1,5; a space after each comma" })).toBeVisible();

  await settingsButton(page, "Cancel").click();
  await openSettings(page);
  await advancedFold(page).click();
  await expect(lengths).toHaveValue("5, 7, 9, 11, 13, 15, 17, 21, 25, 33, 41, 47");
});

test("a refusal out of view is brought into view on Save, its field ready to be typed", async ({ page }) => {
  await page.setViewportSize({ width: 1_280, height: 680 }); // the popup's settings scroll
  await page.goto("/processing/agent");
  await openSettings(page);
  await advancedFold(page).click();
  const places = choiceField(page, "Windows per set");

  await places.fill("1");
  await choiceField(page, "Segment selection, passive line").scrollIntoViewIfNeeded();
  await expect(places).not.toBeInViewport();
  await settingsButton(page, "Save").click();
  await expect(choiceError(page, "Windows per set")).toBeInViewport();
  await expect(places).toBeFocused();
});

test("a standard mute's slowest over its fastest is said under the fastest", async ({ page }) => {
  await page.goto("/processing/agent");
  await openSettings(page);
  await advancedFold(page).click();

  await choiceField(page, "Standard mute, slowest").fill("2000");
  await settingsButton(page, "Save").click();
  await expect(choiceError(page, "Standard mute, fastest")).toHaveText("Input should be greater than the slowest");
  await expect(choiceError(page, "Standard mute, fastest")).toBeInViewport();
  await expect(settings(page).locator(".settings-advanced .refusals")).toHaveCount(0);
});

test("each choice shows PACo's whole value in its field, a longer list ending in an ellipsis", async ({ page }) => {
  await page.goto("/processing/agent");
  await openSettings(page);
  await advancedFold(page).click();
  const fields = settings(page).locator(".settings-advanced").getByRole("textbox");
  await expect(fields.first()).toBeVisible();

  // An input's client width is its text's room, its padding aside.
  const cut = await fields.evaluateAll((inputs) =>
    inputs.filter((input) => input.scrollWidth > input.clientWidth).map((input) => input.id),
  );
  expect(cut).toEqual([]);
  await expect(choiceField(page, "Window lengths")).toHaveCSS("text-overflow", "ellipsis");
  // The images' band and phase velocities, the presets'.
  await expect(choiceField(page, "Images, lowest frequency")).toHaveValue("0");
  await expect(choiceField(page, "Images, highest frequency")).toHaveValue("100");
  await expect(choiceField(page, "Images, slowest phase velocity")).toHaveValue("1");
  await expect(choiceField(page, "Images, fastest phase velocity")).toHaveValue("1000");
});

test("the assistant's workers are PACo's rule's until changed, and back to it", async ({ page }) => {
  await page.goto("/processing/agent");
  // The model's badge opens the settings, no hover said over it.
  await expect(page.getByRole("button", { name: /Scripted/ })).not.toHaveAttribute("data-tip");
  await openSettings(page);
  await advancedFold(page).click();
  const workers = choiceField(page, "Workers");
  const back = settingsButton(page, "Workers: back to PACo's value");
  const rule = await workers.inputValue();
  const other = rule === "1" ? "2" : "1";
  await expect(back).toBeHidden();

  await workers.fill(other);
  await settingsButton(page, "Save").click();
  await expect(settings(page)).toBeHidden();
  await openSettings(page);
  await expect(advancedFold(page)).toContainText("1 changed");
  await advancedFold(page).click();
  await expect(workers).toHaveValue(other);

  await back.click();
  await expect(workers).toHaveValue(rule);
  await settingsButton(page, "Save").click();
  await expect(settings(page)).toBeHidden();
  await openSettings(page);
  await expect(advancedFold(page)).not.toContainText("changed");
});

test("workers out of 1 to the machine's cores are said under their field", async ({ page }) => {
  await page.goto("/processing/agent");
  await openSettings(page);
  await advancedFold(page).click();
  const workers = choiceField(page, "Workers");
  await expect(workers).not.toHaveValue("");

  await workers.fill("0");
  await settingsButton(page, "Save").click();
  await expect(choiceError(page, "Workers")).toHaveText(/^A whole number from 1 to \d+$/);
  await expect(workers).toBeFocused();
  await workers.fill("100000");
  await settingsButton(page, "Save").click();
  await expect(choiceError(page, "Workers")).toHaveText(/^At most \d+, this machine's cores$/);
});

test("workers over what the memory holds call for a caution by their name", async ({ page }) => {
  // A machine of 16 cores whose half memory holds 4 workers of 1 GB, whatever runs the test.
  await page.route("**/agent/workers", (route) =>
    route.request().method() === "GET"
      ? route.fulfill({ json: { worker_count: 4, default_worker_count: 4, memory_worker_count: 4 } })
      : route.continue(),
  );
  await page.route("**/machine", async (route) => {
    const machine = await (await route.fetch()).json();
    await route.fulfill({ json: { ...machine, core_count: 16 } });
  });
  await page.goto("/processing/agent");
  await openSettings(page);
  await advancedFold(page).click();
  const workers = choiceField(page, "Workers");
  const caution = settings(page)
    .locator(".field", { has: page.getByRole("textbox", { name: /^Workers/ }) })
    .getByRole("img", { name: "Warning" });
  await expect(workers).toHaveValue("4");
  await expect(caution).toBeHidden();

  await workers.fill("5");

  await expect(caution).toBeVisible();
  await expect(caution).toHaveAttribute("data-tip", /^Over what the memory holds\n/);
  // Beside the arrow back, never under it.
  const sign = (await caution.boundingBox())!;
  const arrow = (await settingsButton(page, "Workers: back to PACo's value").boundingBox())!;
  expect(sign.x + sign.width).toBeLessThanOrEqual(arrow.x);
  await workers.fill("4");
  await expect(caution).toBeHidden();
});
