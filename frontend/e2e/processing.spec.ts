import { execFileSync, spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { createInterface } from "node:readline";
import { expect, type Locator, type Page, test } from "@playwright/test";
import { API_URL, DATA, PAC } from "../playwright.config";
import {
  expectArrowsOnTitles,
  expectCursors,
  pointerDrag,
  expectLegendsWhole,
  expectPlotHeads,
  expectStillUnderPointer,
  expectTools,
  hoverInView,
  TOOLS,
  wheelToMiddle,
} from "./plotTools";
import { boxed, computed, inverted, PROFILE } from "./made";

// Processing's pages on the backend's small stored profiles (e2e/backend.py: "shots", 12
// receivers and a shot at each end; "noise", passive): a profile opened by its address, a run
// computed on the Active page and its next links, its curves lassoed window after window while
// the windows are stepped (each pick saved on, and shown over, the window whose image is shown),
// its curves inverted, and the run reviewed in Visualization. The run and the window worked on
// are the address's, shared by the picking and inversion pages.

const profileField = (page: Page) => page.getByRole("combobox", { name: "Profile", exact: true });
const windowTitle = (page: Page) => page.locator(".pick-grid h2").first();
// The lasso's third step: its button names its number too.
const pickButton = (page: Page) => page.getByRole("button", { name: "3 Pick", exact: true });
const pickedCurves = (page: Page) => page.locator(".card").filter({ has: page.getByRole("heading", { name: "Picked curves" }) });

// A profile plot's shots' and receivers' rows, px under its drawing's top, and its lanes' ends
// (profileDraw's LANE: shotY, receiverY, left and right), on a profile with shots.
const SHOT_ROW_PX = 28;
const RECEIVER_ROW_PX = 62;
const LANES_LEFT_PX = 84;
const LANES_RIGHT_PX = 16;

/** What the hover beside the pointer says along a profile plot's receivers' row (`canvas`, its
 * drawing), the pointer moved across it until one shows; null where none does. */
async function hoverAlongReceivers(page: Page, canvas: Locator): Promise<string | null> {
  const box = (await canvas.boundingBox())!;
  const hover = page.locator(".hover-tooltip");
  for (let x = box.x + LANES_LEFT_PX; x < box.x + box.width - LANES_RIGHT_PX; x += 3) {
    await page.mouse.move(x, box.y + RECEIVER_ROW_PX);
    if (await hover.isVisible()) return hover.innerText();
  }
  return null;
}

/** Whether a profile plot's legend (`plot`, its figure) stands on one line: its entries side by
 * side, none under another. */
async function legendOnOneLine(plot: Locator): Promise<boolean> {
  const tops = await plot
    .locator(".plot-legend > *, .plot-legend .rail-legend > *")
    .evaluateAll((entries) => entries.map((entry) => Math.round(entry.getBoundingClientRect().top)));
  return new Set(tops).size === 1;
}

/** Holds the page's requests that `matches` until the returned function is called: an answer
 * that comes late. */
async function hold(page: Page, matches: (url: URL) => boolean): Promise<() => void> {
  let release = () => {};
  const released = new Promise<void>((resolve) => (release = resolve));
  await page.route(matches, async (route) => {
    await released;
    await route.continue();
  });
  return release;
}

/** A lasso drawn around most of the window's image, its ridge inside. */
async function lasso(page: Page, button: "left" | "right" = "left") {
  // The image whole in the window: a corner past its edge would be dropped, cutting the lasso.
  const box = await wheelToMiddle(page, page.locator(".pick-grid canvas").first());
  const at = (x: number, y: number) => [box.x + box.width * x, box.y + box.height * y] as const;
  const corners = [at(0.2, 0.15), at(0.8, 0.15), at(0.8, 0.85), at(0.2, 0.85), at(0.2, 0.15)];
  await page.mouse.move(...corners[0]);
  await page.mouse.down({ button });
  for (const corner of corners.slice(1)) await page.mouse.move(...corner, { steps: 6 });
  await page.mouse.up({ button });
}

/** A run of the backend's processing folder made of run `run`, as sigpipe's profile runner leaves it
 * while it computes it and held by it (e2e/growing.py): its first window finished. `next` has it
 * finish its next window ("finish"), or the others and the run ("end"), and waits until it has. */
async function growing(run: string) {
  const helper = spawn(
    "uv",
    ["run", "--no-sync", "--project", PAC, "python", new URL("growing.py", import.meta.url).pathname, `${DATA}/processing`, run],
    { stdio: ["pipe", "pipe", "inherit"] },
  );
  const said = createInterface({ input: helper.stdout })[Symbol.asyncIterator]();
  const line = async () => String((await said.next()).value);
  const folder = await line();
  return {
    folder,
    next: async (word: "finish" | "end") => {
      helper.stdin.write(`${word}\n`);
      await line();
    },
    stop: () => helper.kill(),
  };
}

/** A run of the backend's processing folder made of run `run` as PACo's old workflow wrote one
 * (e2e/old_workflow_run.py: each shot's own trigger and mute, a window's own shots and band, the
 * images of the window lengths it tried and its record, workflow.json): its folder. */
function oldWorkflowRun(run: string) {
  const script = new URL("old_workflow_run.py", import.meta.url).pathname;
  return execFileSync("uv", ["run", "--no-sync", "--project", PAC, "python", script, `${DATA}/processing`, run], {
    encoding: "utf8",
  }).trim();
}

test("a computing page shows the profile its address names, and its form only on that profile's records", async ({
  page,
}) => {
  await page.goto("/processing/active");
  await profileField(page).selectOption(PROFILE);
  await expect(page.getByRole("heading", { name: "MASW windows" })).toBeVisible();

  // Another profile chosen, its records slow to come: no form meanwhile, not even the last
  // profile's under the new one's name.
  const release = await hold(page, (url) => url.pathname === "/profiles/noise");
  await profileField(page).selectOption("noise");
  await expect(page.getByRole("status", { name: "Reading the profile…" })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Acquisition" })).toHaveCount(0);
  await expect(page.getByRole("heading", { name: "MASW windows" })).toHaveCount(0);
  release();
  // The passive profile's records: no shot to compute the Active page's windows with.
  await expect(page.getByText("No shot positions")).toBeVisible();
  await expect(page).toHaveURL(/\/processing\/active\?profile=noise$/);

  // Opened by its address, the profile it names.
  await page.goto(`/processing/active?profile=${PROFILE}`);
  await expect(profileField(page)).toHaveValue(PROFILE);
  await expect(page.getByRole("heading", { name: "MASW windows" })).toBeVisible();
});

test("a job running, found by a tab opened afresh on its computing page with no profile chosen: its profile shown, the job followed", async ({
  page,
}) => {
  // The Active page's job running on the stored profile, as PAC lists and follows it, answered
  // here: running until the test ends.
  const job = {
    id: "e2e-compute",
    kind: "processing",
    mode: "active",
    target: PROFILE,
    state: "running",
    stopping: false,
    completed: 1,
    total: 3,
    elapsed_s: null,
    error: null,
    errors: [],
    run: null,
  };
  await page.route("**/jobs", (route) => route.fulfill({ json: [job] }));
  await page.route("**/jobs/e2e-compute", (route) => route.fulfill({ json: job }));
  await page.goto("/processing/active");
  await expect(profileField(page)).toHaveValue(PROFILE);
  await expect(page).toHaveURL(new RegExp(`/processing/active\\?profile=${PROFILE}$`));
  await expect(page.locator(".run-bar")).toContainText("1 / 3 windows");
  await expect(page.getByRole("button", { name: "Computing…" })).toBeDisabled();
});

test("a plot's tools: the pointer chosen, its drag moving the view, a right drag nothing; the zoom; bare icons, PAC's cursors", async ({
  page,
}) => {
  await page.goto(`/processing/active?profile=${PROFILE}`);
  const card = page.locator(".card").filter({ has: page.getByRole("heading", { name: "MASW windows" }) });
  const tools = card.getByRole("group", { name: "What a drag does" });
  await expectTools(tools, TOOLS, "Select");
  const plot = card.locator(".geometry canvas");
  await expectCursors(page, tools, plot);
  // The windows counted and drawn before any picture of the plot is taken.
  await expect(card.locator("figure.plot.geometry .plot-legend")).toContainText(/\d windows?$/);
  // Zoomed in by the wheel, the way back beside the tools: a right drag moves nothing drawn, the
  // pointer's drag moves the view.
  const box = (await plot.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.wheel(0, -400);
  await expect(card.getByRole("button", { name: "Reset zoom" })).toBeVisible();
  // What the plot draws with the pointer where a drag ends (its hover drawn too), before and after
  // the drag.
  const [from, to] = [box.x + box.width / 2, box.x + box.width / 2 - 120];
  const y = box.y + box.height / 2;
  const drawnAtEnd = async () => {
    await page.mouse.move(to, y);
    return plot.evaluate((canvas) => (canvas as HTMLCanvasElement).toDataURL());
  };
  const rightDrag = async () => {
    await page.mouse.move(from, y);
    await page.mouse.down({ button: "right" });
    await page.mouse.move(to, y, { steps: 4 });
    await page.mouse.up({ button: "right" });
  };
  await tools.getByRole("button", { name: "Select", exact: true }).click();
  const zoomed = await drawnAtEnd();
  await rightDrag();
  expect(await drawnAtEnd()).toBe(zoomed);
  await pointerDrag(page, plot, { x: from, y }, { x: to, y });
  expect(await drawnAtEnd()).not.toBe(zoomed);
});

test("the Active page's previews head as every plot: the record muted, its spectrum filtered", async ({ page }) => {
  await page.goto(`/processing/active?profile=${PROFILE}`);
  await page.getByRole("button", { name: "Mute", exact: true }).click();
  await page.getByRole("button", { name: "IIR", exact: true }).click();
  await expect(page.locator(".plot-head").filter({ hasText: "· muted" })).toBeVisible();
  await expect(page.locator(".plot-head").filter({ hasText: "· its spectrum" })).toBeVisible();
  await expectPlotHeads(page.locator("main"));
  await expectStillUnderPointer(page, page.locator("main"));
});

test("a trigger left empty is each file's own: its field says it, the preview moves by it, Compute sends none", async ({ page }) => {
  // The profile files saying a trigger of 0.3 s, as a SEG-2 file's DELAY does (its MiniSEED files
  // say none).
  await page.route(
    (url) => url.pathname === `/profiles/${PROFILE}`,
    async (route) => {
      const response = await route.fetch();
      const profile = (await response.json()) as { records: { trigger_time_s: number | null }[] };
      for (const record of profile.records) record.trigger_time_s = 0.3;
      await route.fulfill({ response, json: profile });
    },
  );
  await page.goto(`/processing/active?profile=${PROFILE}`);
  const muting = page.locator(".row", { has: page.getByRole("group", { name: "Muting" }) });
  await muting.getByRole("button", { name: "Mute", exact: true }).click();
  const trigger = muting.getByLabel("Trigger delay", { exact: true });
  await expect(trigger).toHaveValue("");
  await expect(trigger).toHaveAttribute("placeholder", "0.3");
  // The preview: each trace's first 0.3 s, before the shot, dropped by the shift and veiled.
  const gather = page.locator(".plot-head", { hasText: "· muted" }).locator("xpath=following-sibling::figure[1]");
  const box = (await gather.locator("canvas").boundingBox())!;
  await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.15);
  await expect(gather.locator(".plot-readout")).toContainText("Muted");
  // Compute sends it as none, which sigpipe's Shift takes as each file's own (the job not run).
  await muting.getByLabel("Slowest", { exact: true }).fill("100");
  await page.route(
    (url) => url.pathname === "/jobs/processing",
    (route) => route.fulfill({ status: 422, contentType: "application/json", body: JSON.stringify({ detail: "Not run by this test." }) }),
  );
  const sent = page.waitForRequest((request) => request.method() === "POST" && new URL(request.url()).pathname === "/jobs/processing");
  await page.getByRole("button", { name: "Compute" }).click();
  const { processing } = (await sent).postDataJSON() as { processing: { records: { steps: { step: string }[] } } };
  expect(processing.records.steps.find(({ step }) => step === "Shift")).toEqual({ step: "Shift", trigger_time_s: null });
  await page.unrouteAll({ behavior: "ignoreErrors" });
});

test("the profile's geometry says what the pointer is on in a hover beside it, its legend the whole foot", async ({ page }) => {
  await page.goto(`/processing/active?profile=${PROFILE}`);
  const card = page.locator(".card").filter({ has: page.getByRole("heading", { name: "MASW windows" }) });
  const plot = card.locator("figure.plot.geometry");
  await expect(plot.locator(".plot-legend")).toContainText("receivers");
  await expect(plot.locator(".plot-readout")).toHaveCount(0);
  expect(await legendOnOneLine(plot)).toBe(true);
  expect(await hoverAlongReceivers(page, plot.locator("canvas"))).toMatch(/^Receiver \d+/);
  // Every receiver in one window: its count said as one.
  await card.getByRole("spinbutton", { name: "Length" }).fill("12");
  await expect(plot.locator(".plot-legend")).toContainText(/\D1 window$/);
});

test("a profile's records alone under the profile from above, as a run's: each mark said in a hover, a star's click showing its record", async ({
  page,
}) => {
  await page.goto(`/processing/visualization?profile=${PROFILE}&run=`);
  const profile = page.getByRole("application", { name: "The profile from above" });
  await expect(profile).toBeVisible();
  const plot = page.locator("figure.plot", { has: profile });
  await expect(plot.locator(".plot-readout")).toHaveCount(0);
  expect(await hoverAlongReceivers(page, profile)).toMatch(/^Receiver \d+\n-?\d+(\.\d+)? m$/);
  // The second record's shot, at 13 m: the profile runs from the first's, at −2 m, to it, profileSpan's
  // 1.5 % around (−2.225 to 13.225 m).
  const box = (await profile.boundingBox())!;
  const starX = box.x + LANES_LEFT_PX + ((13 + 2.225) / 15.45) * (box.width - LANES_LEFT_PX - LANES_RIGHT_PX);
  await page.mouse.move(starX, box.y + SHOT_ROW_PX);
  const hover = plot.locator(".hover-tooltip");
  await expect(hover).toContainText("2.mseed");
  await expect(hover).toContainText("13 m");
  await expect(hover).toContainText("click to show it");
  await page.mouse.click(starX, box.y + SHOT_ROW_PX);
  await expect(page.locator(".viz-unit-title strong")).toHaveText("2.mseed · shot at 13 m");
  await expect(page).toHaveURL(/rec=2\.mseed/);
  // The profile in its own card, as a run's, the record's under it.
  await expect(page.locator(".card.viz-stage", { has: profile }).locator(".viz-unit-head")).toHaveCount(0);
});

test("a run computed on the Active page, its next links carrying it", async ({ page }) => {
  await page.goto(`/processing/active?profile=${PROFILE}`);
  await expect(profileField(page)).toHaveValue(PROFILE);
  await page.getByLabel("Length", { exact: true }).fill("6");
  await page.getByLabel("Step", { exact: true }).fill("3");
  await expect(page.getByText("3 windows to compute")).toBeVisible();
  await page.getByRole("button", { name: "Compute" }).click();
  await expect(page.getByText(/3\/3 windows computed/)).toBeVisible({ timeout: 60_000 });

  const review = new URL((await page.getByRole("link", { name: "Review" }).getAttribute("href"))!, API_URL);
  const run = review.searchParams.get("run")!;
  expect(run.startsWith(`${PROFILE}/`)).toBe(true);
  await expect(page.getByRole("link", { name: "Pick the curves" })).toHaveAttribute(
    "href",
    `/processing/dispersion-picking?run=${encodeURIComponent(run)}`,
  );
  await page.getByRole("link", { name: "Pick the curves" }).click();
  await expect(page.getByRole("combobox", { name: "Run", exact: true })).toHaveValue(run);
});

test("the picking page fits a 1 024 px window: nothing scrolls sideways, its window's arrows and tools in view", async ({
  page,
  request,
}) => {
  const run = await computed(request);
  const xmidsM = (await (await request.get(`${API_URL}/dispersion/${encodeURIComponent(run)}/windows`)).json()) as number[];
  await page.setViewportSize({ width: 1_024, height: 768 });
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=${xmidsM[0]}`);
  await expect(windowTitle(page)).toHaveText(`xmid ${xmidsM[0]} m`);
  await expect(page.locator(".pick-grid canvas").first()).toBeVisible();

  const width = await page.evaluate(() => document.documentElement.clientWidth);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  const grid = page.locator(".pick-grid");
  for (const part of [grid.getByRole("button", { name: "Next" }), grid.getByRole("button", { name: "Zoom", exact: true }), grid.locator("canvas").first()]) {
    const box = (await part.boundingBox())!;
    expect(box.x + box.width).toBeLessThanOrEqual(width);
  }
  // Its plots' heads as every plot's.
  await expectPlotHeads(page.locator("main"));
});

test("a doubtful value on the Active page gets a caution sign, its reason its hover", async ({ page }) => {
  await page.goto(`/processing/active?profile=${PROFILE}`);
  await expect(profileField(page)).toHaveValue(PROFILE);
  // A field of a row by its label, its words the sign's hover (data-tip), as Steps' shows them.
  const cautioned = async (row: Locator, label: string, doubtful: string, said: string) => {
    const field = row.getByLabel(label, { exact: true });
    const sign = row.locator(".field").filter({ has: page.getByLabel(label, { exact: true }) }).getByRole("img", { name: "Warning" });
    await expect(sign).toHaveCount(0);
    await field.fill(doubtful);
    await field.press("Tab");
    await expect(sign).toBeVisible();
    await expect(sign).toHaveAttribute("data-tip", said);
  };
  const row = (control: string) => page.locator(".row", { has: page.getByRole("group", { name: control }) });
  // An extra zero or three: the filter's order, the image's fastest velocity, the images' root,
  // the mute's taper.
  await row("Filtering").getByRole("button", { name: "IIR", exact: true }).click();
  await cautioned(row("Filtering"), "Order", "1000", "Above 16, the filter rings");
  await cautioned(page.locator(".row", { hasText: "Phase velocities" }), "To", "10000000", "Faster than near-surface waves");
  await row("Dispersion image stacking").getByRole("button", { name: "Root", exact: true }).click();
  await cautioned(row("Dispersion image stacking"), "Root n", "100", "Above 10, the stack keeps little but the signs");
  await row("Muting").getByRole("button", { name: "Mute", exact: true }).click();
  await cautioned(row("Muting"), "Taper", "100000", "Longer than the record");
});

test("a job's windows refused say why in plain words; those that failed keep their error and its traceback", async ({ page }) => {
  await page.goto(`/processing/active?profile=${PROFILE}`);
  await expect(profileField(page)).toHaveValue(PROFILE);
  await expect(page.getByText(/[1-9]\d* windows? to compute/)).toBeVisible();
  // sigpipe's refusal under its own name (what the window's data cannot give, said so by the code
  // that caught it) and a failure.
  const error = (xmidM: number, errorType: string, message: string, refused: boolean) => ({
    xmid_m: xmidM,
    error_type: errorType,
    message,
    traceback: `Traceback (most recent call last):\n${errorType}: ${message}`,
    refused,
  });
  // Their middles as every page writes a place: thousands grouped, a float's sum to the millimetre.
  const errors = [
    error(12_345.5, "NoSegmentSelected", "No trace kept in the window.", true),
    error(0.1 + 0.2, "RuntimeError", "The worker died.", false),
  ];
  await page.route("**/jobs/processing", (route) =>
    route.fulfill({
      status: 202,
      json: { id: "ended", kind: "processing", mode: "active", target: PROFILE, state: "succeeded", stopping: false, completed: 3, total: 3, elapsed_s: 1, error: null, run: null, errors },
    }),
  );
  await page.locator(".run-bar button.large").last().click();
  await expect(page.locator(".run-bar")).toContainText("1/3 windows computed in 1.0 s, 1 refused, 1 failed");
  const listed = page.locator(".run-errors");
  await expect(listed.locator("strong")).toHaveText("2 windows: 1 refused, 1 failed");
  // A refusal its words alone, nothing to open; a failure its type, and its traceback folded.
  await expect(listed.getByText("xmid 12\u202f345.5 m: No trace kept in the window.", { exact: true })).toBeVisible();
  await expect(listed.locator("details")).toHaveCount(1);
  await expect(listed.locator("details summary")).toHaveText("xmid 0.3 m, RuntimeError: The worker died.");
});

test("a wrong window value asks the server nothing: the bar says it once, the windows drawn kept", async ({ page }) => {
  await page.goto(`/processing/active?profile=${PROFILE}`);
  await expect(profileField(page)).toHaveValue(PROFILE);
  await expect(page.locator(".run-bar")).toContainText(/[1-9]\d* windows? to compute/);
  const asked: string[] = [];
  page.on("request", (request) => {
    if (request.url().endsWith(`/profiles/${PROFILE}/windows`)) asked.push(request.url());
  });
  // A fraction, then more than the profile's receivers.
  const length = page.getByLabel("Length", { exact: true });
  for (const wrong of ["5.5", "500"]) {
    await length.fill(wrong);
    await length.press("Tab");
    await expect(length).toHaveAttribute("aria-invalid", "true");
    await expect(page.locator(".run-bar")).toContainText("1 value to fix");
    await expect(page.locator(".run-bar")).not.toContainText("Needs");
  }
  await page.waitForTimeout(600); // past the preview's wait
  expect(asked).toHaveLength(0);
});

test("Compute clicked twice while the server is slow to answer starts one job", async ({ page }) => {
  await page.goto(`/processing/active?profile=${PROFILE}`);
  await expect(profileField(page)).toHaveValue(PROFILE);
  await page.getByLabel("Length", { exact: true }).fill("6");
  await page.getByLabel("Step", { exact: true }).fill("3");
  await expect(page.getByText("3 windows to compute")).toBeVisible();
  const started: string[] = [];
  page.on("request", (request) => {
    if (request.method() === "POST" && request.url().endsWith("/jobs/processing")) started.push(request.url());
  });
  const release = await hold(page, (url) => url.pathname === "/jobs/processing");
  // The bar's last button: Compute, then Starting… (its name changes).
  const compute = page.locator(".run-bar button.large").last();
  await expect(compute).toHaveText("Compute");

  // A double click, then a click while the first is on its way: nothing more sent.
  await compute.dblclick();
  await expect(compute).toBeDisabled();
  await expect(compute).toHaveText("Starting…");
  await compute.click({ force: true });
  release();
  await expect(page.getByText(/3\/3 windows computed/)).toBeVisible({ timeout: 60_000 });
  expect(started).toHaveLength(1);
  await page.unrouteAll({ behavior: "ignoreErrors" });
});

test("a computing job says it reads the records until it counts its windows, never 0 / 0", async ({ page }) => {
  await page.goto(`/processing/active?profile=${PROFILE}`);
  await expect(profileField(page)).toHaveValue(PROFILE);
  await expect(page.getByText(/windows? to compute/)).toBeVisible();
  // The job stood in: its records read for two answers (nothing counted), then its windows counted.
  const job = { id: "e2e-reading", kind: "processing", mode: "active", target: PROFILE, stopping: false, elapsed_s: null, error: null, errors: [], run: null };
  let asked = 0;
  await page.route("**/jobs/processing", (route) => route.fulfill({ status: 202, json: { ...job, state: "running", completed: 0, total: 0 } }));
  await page.route("**/jobs/e2e-reading", (route) => {
    asked += 1;
    return route.fulfill({ json: { ...job, state: "running", completed: asked > 2 ? 1 : 0, total: asked > 2 ? 3 : 0 } });
  });
  const bar = page.locator(".run-bar-info");

  await page.locator(".run-bar button.large").last().click();

  await expect(bar).toContainText("Reading the records");
  await expect(bar).not.toContainText("0 / 0");
  await expect(bar).toContainText("1 / 3 windows");
  await page.unrouteAll({ behavior: "ignoreErrors" });
});

test("an image of many velocity steps: a sign by Steps, the caution on its hover", async ({ page }) => {
  await page.goto(`/processing/active?profile=${PROFILE}`);
  await expect(profileField(page)).toHaveValue(PROFILE);
  const steps = page.getByLabel("Steps", { exact: true });
  const sign = page.locator(".field").filter({ has: steps }).getByRole("img", { name: "Warning" });
  await expect(sign).toHaveCount(0);
  await steps.fill("100000");
  await expect(sign).toBeVisible();
  await hoverInView(page, sign);
  await expect(page.locator(".tip-layer")).toHaveText("Above 3000 steps, each window's image is slow to show");
  await steps.fill("1000");
  await expect(sign).toHaveCount(0);
});

test("the Active page marks what the server would refuse before Compute: a low cut over the high cut in force, a Mute that keeps everything", async ({
  page,
}) => {
  await page.goto(`/processing/active?profile=${PROFILE}`);
  await expect(profileField(page)).toHaveValue(PROFILE);
  const compute = page.locator(".run-bar button.large").last();
  await expect(compute).toBeEnabled();

  // A low cut above the high cut the filter keeps when none is typed (0.95 × Nyquist), then
  // above one typed.
  await page.getByRole("group", { name: "Filtering" }).getByRole("button", { name: "IIR", exact: true }).click();
  const lowCut = page.getByLabel("Low cut", { exact: true });
  for (const [low, high] of [["480", ""], ["70", "60"]]) {
    await page.getByLabel("High cut", { exact: true }).fill(high);
    await lowCut.fill(low);
    await lowCut.blur();
    await expect(lowCut).toHaveAttribute("aria-invalid", "true");
    await expect(compute).toBeDisabled();
  }
  await lowCut.fill("5");
  await lowCut.blur();
  await expect(lowCut).not.toHaveAttribute("aria-invalid", "true");
  await expect(compute).toBeEnabled();

  // A Mute with no time nor velocity, no record moved by a trigger: what Compute needs said.
  const muting = page.locator(".row", { has: page.getByRole("group", { name: "Muting" }) });
  await muting.getByRole("button", { name: "Mute", exact: true }).click();
  for (const label of ["Trigger delay", "From", "To", "Slowest", "Fastest"]) await muting.getByLabel(label, { exact: true }).fill("");
  await expect(page.locator(".run-bar")).toContainText("Needs a time or a velocity to mute");
  await expect(compute).toBeDisabled();
  await muting.getByLabel("Slowest", { exact: true }).fill("100");
  await expect(page.locator(".run-bar")).not.toContainText("Needs");
  await expect(compute).toBeEnabled();
});

test("a Compute the server refuses says so on the run bar, its reason brought into view from there", async ({ page }) => {
  await page.setViewportSize({ width: 1_280, height: 900 });
  await page.goto(`/processing/active?profile=${PROFILE}`);
  await expect(profileField(page)).toHaveValue(PROFILE);
  // A refusal the page cannot foresee: the server's word.
  await page.route(
    (url) => url.pathname === "/jobs/processing",
    (route) => route.fulfill({ status: 422, contentType: "application/json", body: JSON.stringify({ detail: "The records changed meanwhile." }) }),
  );
  await page.getByRole("button", { name: "Compute" }).click();

  const issue = page.locator(".run-bar").getByRole("button", { name: "Cannot start" });
  await expect(issue).toBeInViewport();
  await issue.click();
  await expect(page.locator(".run-error")).toBeInViewport();
  await expect(page.locator(".run-error")).toContainText("Cannot start the job");
  await expect(page.locator(".run-error")).toContainText("The records changed meanwhile.");
  await page.unrouteAll({ behavior: "ignoreErrors" });
});

test("the Seismic inversion page counts one window as one", async ({ page, request }) => {
  const run = await computed(request);
  await boxed(request, run, 2.5);
  await page.goto(`/processing/seismic-inversion?run=${encodeURIComponent(run)}`);
  const modes = page.getByRole("group", { name: "Modes" });
  await expect(modes.locator("small")).toHaveText("1 window");
  await expect(page.locator(".rail-head .muted")).toHaveText(/^\d of 1 window$/);
  await expect(modes.locator(".chip")).toHaveAttribute("data-tip", "rayleigh_0\nInvert its curves in 1 window");
});

test("an inversion whose every window failed is said as a failure: no check mark, nothing to see", async ({
  page,
  request,
}) => {
  const run = await computed(request);
  await boxed(request, run, 2.5);
  // The job's answers stood in: its one window failed (its curve deleted meanwhile).
  const job = { id: "e2e-all-failed", kind: "inversion", mode: null, target: run, stopping: false, error: null, run: null };
  const failure = { xmid_m: 2.5, error_type: "ValueError", message: "No curve picked at xmid 2.5 m.", traceback: "", refused: true };
  await page.route("**/jobs/inversion", (route) =>
    route.fulfill({ status: 202, json: { ...job, state: "running", completed: 0, total: 1, elapsed_s: null, errors: [] } }),
  );
  await page.route("**/jobs/e2e-all-failed", (route) =>
    route.fulfill({ json: { ...job, state: "succeeded", completed: 1, total: 1, elapsed_s: 0.1, errors: [failure] } }),
  );
  await page.goto(`/processing/seismic-inversion?run=${encodeURIComponent(run)}`);
  await page.getByRole("button", { name: "All", exact: true }).click();
  // Its curve deleted meanwhile, from another tab.
  expect((await request.delete(`${API_URL}/dispersion/${encodeURIComponent(run)}/windows/2.5/picks/0`)).ok()).toBe(true);

  await page.getByRole("button", { name: "Invert" }).click();

  const outcome = page.locator(".run-bar-last");
  await expect(outcome).toContainText("0/1 windows inverted");
  await expect(outcome).toContainText("1 refused");
  await expect(outcome.locator(".run-bad")).toBeVisible();
  await expect(outcome.locator(".run-ok, .run-warn")).toHaveCount(0);
  await expect(page.getByRole("link", { name: "See the models" })).toHaveCount(0);
  // The run read again as the job ended: the window no longer offered.
  await expect(page.getByText("No curve picked in this run")).toBeVisible();
  await page.unrouteAll({ behavior: "ignoreErrors" });
});

test("the lasso's steps and Auto-pick beside the image, over the picked curves, an OR between them; under it on a phone", async ({
  page,
  request,
}) => {
  const run = await computed(request);
  // Where each is, all at the same moment: the image's redraw after a resize moves what is under it.
  const rects = async (...locators: Locator[]) => {
    const elements = await Promise.all(locators.map((locator) => locator.elementHandle()));
    return page.evaluate(
      (all) =>
        all.map((element) => {
          const rect = element!.getBoundingClientRect();
          return { x: rect.left, y: rect.top, width: rect.width, height: rect.height };
        }),
      elements,
    );
  };
  const image = page.locator(".pick-grid canvas").first();
  const lasso = page.getByRole("button", { name: "Lasso a ridge" });
  const inOrder = async () => {
    const [step, or, autoPick, picked] = await rects(
      lasso,
      page.locator(".pick-or"),
      page.getByRole("button", { name: "Auto-pick rayleigh_0" }),
      page.getByRole("heading", { name: "Picked curves" }),
    );
    expect(step.y + step.height).toBeLessThanOrEqual(or.y);
    expect(or.y + or.height).toBeLessThanOrEqual(autoPick.y);
    expect(autoPick.y + autoPick.height).toBeLessThan(picked.y);
  };
  // On a desktop, beside the image (the user's), one under another: the lasso's steps, the OR,
  // Auto-pick, then the picked curves.
  await page.setViewportSize({ width: 1_440, height: 900 });
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
  await expect(image).toBeVisible();
  const [wide, beside] = await rects(image, lasso);
  expect(beside.x).toBeGreaterThan(wide.x + wide.width);
  await inOrder();
  // The small boxes' text centred.
  for (const field of [
    page.getByRole("textbox", { name: "Mode number" }),
    page.getByRole("spinbutton", { name: "Longest wavelength Auto-pick keeps" }),
  ]) {
    await expect(field).toHaveCSS("text-align", "center");
  }
  // On a phone, the page one column: under the image, still one under another.
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.locator(".pick-grid")).toHaveCSS("grid-template-columns", /^[\d.]+px$/);
  const [narrow, under] = await rects(image, lasso);
  expect(under.y).toBeGreaterThan(narrow.y + narrow.height);
  await inOrder();
});

test("the image's two λ lines named on hover alone: 2 receiver spacings and 3 window lengths", async ({ page, request }) => {
  // Every text the picking image writes.
  await page.addInitScript(() => {
    const drawn: string[] = [];
    (window as unknown as { drawnTexts: string[] }).drawnTexts = drawn;
    const fillText = CanvasRenderingContext2D.prototype.fillText;
    CanvasRenderingContext2D.prototype.fillText = function (this: CanvasRenderingContext2D, ...args) {
      if (this.canvas.closest(".pick-grid")) drawn.push(args[0]);
      return fillText.apply(this, args);
    };
  });
  const run = await computed(request);
  const lines = await (await request.get(`${API_URL}/dispersion/${encodeURIComponent(run)}/windows/2.5/picks`)).json();
  await page.setViewportSize({ width: 1_440, height: 900 });
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
  const canvas = page.locator(".pick-grid canvas").first();
  await expect(canvas).toBeVisible();
  const readout = page.locator(".pick-grid .plot-readout").first();
  const box = (await canvas.boundingBox())!;
  // The image's frequency and velocity under the pointer, at two places: its scales.
  let last = "";
  const read = async (x: number, y: number) => {
    await page.mouse.move(x, y);
    await expect.poll(async () => (await readout.textContent()) ?? "").not.toBe(last);
    last = (await readout.textContent())!;
    expect(last, "the image's own values, off its lines and curves").toMatch(/^Frequency/);
    return [Number(/Frequency ([\d.]+) Hz/.exec(last)![1]), Number(/velocity ([\d.]+) m\/s/.exec(last)![1])];
  };
  const [x1, y1, x2, y2] = [box.x + 0.3 * box.width, box.y + 0.3 * box.height, box.x + 0.7 * box.width, box.y + 0.7 * box.height];
  const [f1, v1] = await read(x1, y1);
  const [f2, v2] = await read(x2, y2);
  const frequencyAt = (x: number) => f1 + ((x - x1) * (f2 - f1)) / (x2 - x1);
  const yOf = (velocityMPerS: number) => y1 + ((velocityMPerS - v1) * (y2 - y1)) / (v2 - v1);
  // A place on each line v = f λ well inside the plot: its hover says what the line is.
  for (const [wavelengthM, said] of [
    [lines.min_wavelength_m, "λ = 2 receiver spacings"],
    [lines.max_wavelength_m, "λ = 3 window lengths"],
  ] as const) {
    const inside = Array.from({ length: 41 }, (_, k) => box.x + (0.12 + (0.8 * k) / 40) * box.width)
      .map((x) => [x, yOf(frequencyAt(x) * wavelengthM)] as const)
      .filter(([, y]) => y > box.y + 0.12 * box.height && y < box.y + 0.85 * box.height);
    expect(inside.length, `${said}: its line within the image`).toBeGreaterThan(0);
    const [x, y] = inside[Math.floor(inside.length / 2)];
    await page.mouse.move(x, y);
    await expect(readout).toContainText(said);
  }
  // Nothing written on the lines (the user's: the hover is enough), the image's own texts written.
  const drawn = await page.evaluate(() => (window as unknown as { drawnTexts: string[] }).drawnTexts);
  expect(drawn).toContain("Frequency (Hz)");
  expect(drawn.filter((text) => /λ|spacing|window/i.test(text))).toEqual([]);
});

test("a refused pick is said under the pick bar, in view, and goes with its window", async ({ page, request }) => {
  const run = await computed(request);
  await page.setViewportSize({ width: 1_024, height: 768 });
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
  const refused = "The lasso is too small to pick a curve. Draw it around a ridge.";
  await page.route("**/picks/lasso", (route) =>
    route.fulfill({ status: 422, contentType: "application/json", body: JSON.stringify({ detail: refused }) }),
  );

  await lasso(page);
  await pickButton(page).scrollIntoViewIfNeeded();
  await pickButton(page).click();

  const said = page.locator(".pick-grid .callout", { hasText: refused });
  await expect(said).toBeInViewport();
  // Under the pick bar, nothing above it moved.
  const bar = await page.locator(".pick-bar").boundingBox();
  expect((await said.boundingBox())!.y).toBeGreaterThan(bar!.y);
  // The next window: its own, the refusal gone.
  await page.keyboard.press("ArrowRight");
  await expect(page.locator(".pick-grid h2").first()).toHaveText("xmid 5.5 m");
  await expect(page.locator(".pick-grid")).not.toHaveClass(/pick-stale/);
  await expect(page.locator(".callout", { hasText: refused })).toHaveCount(0);
  await page.unrouteAll({ behavior: "ignoreErrors" });
});

test("a profile kept for the page whose records are gone since is said so, never refused as unknown", async ({ page }) => {
  // The profile the tab kept for Active: its profile erased since, as the address gives it.
  await page.goto("/processing/active?profile=erased_profile");

  await expect(page.locator(".callout").filter({ hasText: "erased_profile has no records now." })).toBeVisible();
  await expect(page.getByText("The profile could not be read")).toHaveCount(0);
  await expect(page.getByText("Unknown profile")).toHaveCount(0);
});

/** The frames, over `durationMs`, in which the page showed nothing between its toolbar and its
 * run bar: no loading mark, no text, no plot. */
async function framesWithNothing(page: Page, durationMs: number): Promise<number> {
  return page.evaluate(async (duration) => {
    const said = (element: Element) =>
      element.matches(".skeleton, canvas, svg") ||
      [...element.childNodes].some((node) => node.nodeType === Node.TEXT_NODE && node.textContent?.trim());
    let empty = 0;
    const end = performance.now() + duration;
    while (performance.now() < end) {
      await new Promise((resolve) => requestAnimationFrame(resolve));
      const shown = [...document.querySelectorAll(".page *")].some(
        (element) =>
          !element.closest(".page-hero, .page-toolbar, .run-bar") &&
          element.getBoundingClientRect().height > 0 &&
          said(element),
      );
      if (!shown) empty += 1;
    }
    return empty;
  }, durationMs);
}

test("a slow server: the pages that choose a run or a profile show a loading mark until they read", async ({
  page,
  request,
}) => {
  const run = await computed(request);
  // Every answer of the server a second late.
  await page.route(`${API_URL}/**`, async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 1_000));
    await route.fallback();
  });

  for (const address of [
    `/processing/dispersion-picking?run=${encodeURIComponent(run)}`,
    `/processing/seismic-inversion?run=${encodeURIComponent(run)}`,
    `/processing/petro-inversion?run=${encodeURIComponent(run)}`,
    "/processing/active",
  ]) {
    await page.goto(address);
    expect.soft(await framesWithNothing(page, 3_500), address).toBe(0);
  }
  await page.unrouteAll({ behavior: "ignoreErrors" });
});

test("curves lassoed window after window, each on the window shown; inverted, then reviewed", async ({
  page,
  request,
}) => {
  const run = await computed(request);
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}`);
  const rail = page.getByRole("listbox", { name: "Windows along the profile" }).getByRole("option");
  await expect(rail).toHaveCount(3);
  await rail.first().click();
  await expect(windowTitle(page)).toHaveText("xmid 2.5 m");
  await expectTools(page.locator(".pick-grid").getByRole("group", { name: "What a drag does" }), ["Lasso", ...TOOLS], "Lasso");

  // Auto-pick keeps every wavelength, as sigpipe's picking does, until set otherwise; a reach
  // under a window length is wrong and holds it back (the user's: at least 1), an empty one is any.
  const autoPick = page.getByRole("button", { name: "Auto-pick rayleigh_0" });
  const reach = page.getByRole("spinbutton", { name: "Longest wavelength Auto-pick keeps" });
  await expect(reach).toHaveValue("");
  await reach.fill("0.5");
  await reach.blur();
  await expect(autoPick).toBeDisabled();
  await expect(reach).toHaveAttribute("data-tip", "≥ 1 window length");
  await reach.fill("1");
  await expect(autoPick).toBeEnabled();
  await reach.fill("");
  await expect(autoPick).toBeEnabled();
  await page.screenshot({ path: test.info().outputPath("auto-pick.png"), fullPage: true });
  // The window's head as every plot's: its title on its line, with only the arrows to the windows
  // before and after at its right (the user's); its tools under it at the right.
  await expectPlotHeads(page.locator(".pick-grid"));
  await expectStillUnderPointer(page, page.locator(".pick-grid"));
  await expectArrowsOnTitles(page.locator(".pick-grid"));

  // The automatic picking finding no mode 0 (its answer stood in for): said under its button, the
  // window to be picked by hand; asked with the reach set.
  const noMode = (url: URL) => url.pathname.endsWith("/picks/auto");
  let asked: unknown = null;
  await page.route(noMode, (route) => {
    asked = route.request().postDataJSON();
    return route.fulfill({ status: 422, contentType: "application/json", body: JSON.stringify({ detail: "No mode." }) });
  });
  await autoPick.click();
  const failed = page.locator(".callout", { hasText: "Auto-pick found no rayleigh_0" });
  await expect(failed).toContainText("Lasso a mode on the image to pick it by hand.");
  expect(asked).toEqual({ max_wavelength_in_window_lengths: null });
  await page.unroute(noMode);

  // A curve lassoed on the first window.
  await lasso(page);
  await pickButton(page).click();
  await expect(pickedCurves(page).getByText("rayleigh_0")).toBeVisible();
  // Named in the image's foot, as every plot's legend: its mark its line on the image's dark, seen
  // whatever its colour (the first curve's white).
  const imageLegend = page.locator(".pick-grid figure.plot .plot-legend");
  await expect(imageLegend).toHaveText("rayleigh_0");
  await expect(imageLegend.locator("i.on-image")).toHaveCount(1);
  // A second curve lassoed on it, the window's next free mode's: its button on the rail counts its
  // two curves, as the legend says.
  await expect(page.getByRole("textbox", { name: "Mode number" })).toHaveValue("1");
  await lasso(page);
  await pickButton(page).click();
  await expect(pickedCurves(page).getByText("rayleigh_1")).toBeVisible();
  await expect(rail.first()).toHaveText("2");
  await expect(page.locator(".rail-legend")).toContainText("> 1 mode picked");

  // A lasso drawn, then the next window asked, its image slow to come: the card stays the first
  // window's, titled so, until the next one's image is in; the lasso drawn on the first goes.
  await lasso(page);
  await expect(pickButton(page)).toBeEnabled();
  const releaseImage = await hold(
    page,
    (url) => url.pathname.startsWith("/dispersion/") && url.pathname.endsWith("/windows/5.5/image"),
  );
  await page.keyboard.press("ArrowRight");
  await expect(windowTitle(page)).toHaveText("xmid 2.5 m");
  await expect(pickButton(page)).toBeDisabled();
  releaseImage();
  await expect(windowTitle(page)).toHaveText("xmid 5.5 m");
  await expect(pickedCurves(page).getByText("None yet.")).toBeVisible();
  await expect(pickButton(page)).toBeDisabled();

  // A curve lassoed on the second window, its answer late: the third window shown meanwhile
  // keeps its own curves (none), the second's saved on the second.
  await lasso(page);
  const releasePick = await hold(page, (url) => url.pathname.endsWith("/picks/lasso"));
  await pickButton(page).click();
  await page.keyboard.press("ArrowRight");
  await expect(windowTitle(page)).toHaveText("xmid 8.5 m");
  releasePick();
  await expect(page.getByText("2/3 picked")).toBeVisible();
  await expect(pickedCurves(page).getByText("None yet.")).toBeVisible();
  await expect(pickedCurves(page).getByText("rayleigh_0")).toHaveCount(0);
  const picks = (await (
    await request.get(`${API_URL}/dispersion/${encodeURIComponent(run)}/picked`)
  ).json()) as { xmid_m: number; modes: number[] }[];
  expect(picks.map(({ xmid_m, modes }) => [xmid_m, modes])).toEqual([
    [2.5, [0, 1]],
    [5.5, [0]],
    [8.5, []],
  ]);
  // Stepped back by the step arrows, which name the window they lead to; then by the key.
  const previous = page.getByRole("button", { name: "Previous", exact: true });
  await previous.hover();
  await expect(page.getByRole("tooltip")).toContainText("xmid 5.5 m");
  await previous.click();
  await expect(windowTitle(page)).toHaveText("xmid 5.5 m");
  // Alt+← is the browser's (back): it steps no window, the next → steps from where it was.
  await page.evaluate(() =>
    document.body.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowLeft", altKey: true, bubbles: true })),
  );
  await page.keyboard.press("ArrowRight");
  await expect(windowTitle(page)).toHaveText("xmid 8.5 m");
  await page.keyboard.press("ArrowLeft");
  await expect(windowTitle(page)).toHaveText("xmid 5.5 m");
  await expect(pickedCurves(page).getByText("rayleigh_0")).toBeVisible();
  // The window in the address, with the run.
  await expect(page).toHaveURL(/[?&]xmid=5\.5(&|$)/);

  // The inversion page, from the menu: the run worked on.
  await page.getByRole("complementary").getByRole("link", { name: "Seismic inversion" }).click();
  await expect(page).toHaveURL(new RegExp(`/processing/seismic-inversion\\?run=${encodeURIComponent(run)}`));
  await expect(page.getByRole("combobox", { name: "Run", exact: true })).toHaveValue(run);
  // The first window's button counts its two curves to invert, as on the picking page; none once
  // rayleigh_1 is left out, one curve left.
  const windows = page.getByRole("listbox", { name: "Windows along the profile" }).getByRole("option");
  await expect(windows.first()).toHaveText("2");
  await expect(page.locator(".rail-legend")).toContainText("> 1 mode picked");
  await page.getByRole("group", { name: "Modes" }).getByText("rayleigh_1").click();
  await expect(windows.first()).toHaveText("");
  await expect(page.locator(".rail-legend")).not.toContainText("> 1 mode picked");
  await page.getByRole("group", { name: "Layers" }).getByRole("button", { name: "Fixed" }).click();
  // Vp/Vs above the ratio sigpipe checks: a sign by the field's name, its box as it was, the
  // caution on the sign's hover.
  const ratio = page.getByLabel("Vp/Vs", { exact: true });
  // The input's place in its field (px), its size and its padding: the page above may still move.
  const inField = () =>
    ratio.evaluate((input) => {
      const [box, field] = [input.getBoundingClientRect(), input.closest(".field")!.getBoundingClientRect()];
      return [box.x - field.x, box.y - field.y, box.width, box.height, getComputedStyle(input).paddingRight];
    });
  const ratioBox = await inField();
  const kept = await ratio.inputValue();
  await ratio.fill("2.4");
  const ratioSign = page.locator(".field").filter({ has: ratio }).getByRole("img", { name: "Warning" });
  await expect(ratioSign).toBeVisible();
  expect(await inField()).toEqual(ratioBox);
  await ratioSign.hover();
  await expect(page.locator(".tip-layer")).toHaveText(/^Above [\d.]+, modes may be misidentified$/);
  await ratio.fill(kept);
  await expect(ratioSign).toHaveCount(0);
  // A count is a whole number: a fraction refused in its field, as the server would refuse it.
  for (const count of ["Iterations", "Burn-in", "Chains"]) {
    const field = page.getByLabel(count, { exact: true });
    await field.fill("2.5");
    await field.press("Tab"); // an issue shows once the field is left
    await expect(field).toHaveAttribute("aria-invalid", "true");
  }
  await expect(page.getByText("A whole number")).toHaveCount(3);
  // Iterations leaving no kept model after the burn-in (a quarter, left empty): marked, as the
  // server would refuse them.
  const iterations = page.getByLabel("Iterations", { exact: true });
  await page.getByLabel("Burn-in", { exact: true }).fill("");
  for (const [count, wrong] of [["100", true], ["199", false]] as const) {
    await iterations.fill(count);
    await iterations.press("Tab");
    if (wrong) await expect(iterations).toHaveAttribute("aria-invalid", "true");
    else await expect(iterations).not.toHaveAttribute("aria-invalid", "true");
  }
  await page.getByLabel("Iterations", { exact: true }).fill("1000");
  await page.getByLabel("Burn-in", { exact: true }).fill("100");
  await page.getByLabel("Chains", { exact: true }).fill("2");
  await page.getByRole("button", { name: "All", exact: true }).click();
  await expect(page.getByText("2 windows to invert")).toBeVisible();
  await page.getByRole("button", { name: "Invert" }).click();
  await expect(page.getByText(/2\/2 windows inverted/)).toBeVisible({ timeout: 120_000 });

  // Reviewed in Visualization: its inversion's windows.
  await page.getByRole("link", { name: "See the models" }).click();
  await expect(page).toHaveURL(/\/processing\/visualization\?/);
  const stages = page.getByRole("tablist", { name: "Stages" });
  await expect(stages.getByRole("tab", { name: /Seismic inversion/ })).toHaveAttribute("aria-selected", "true");
  await expect(stages.getByRole("tab", { name: /Seismic inversion/ })).toContainText("2/3");
  await page.screenshot({ path: test.info().outputPath("visualization.png") });
  // Each entry of the profile's legend begins with a capital, as every text a plot shows.
  const entries = page.locator(".rail-legend-group > span");
  await expect(entries.first()).toBeVisible();
  for (const entry of await entries.allTextContents()) expect(entry).toMatch(/^[^a-z]/);
  // The profile says what the pointer is on in a hover beside it; its legend the whole foot, on one
  // line, the dispersion's stage's too (an image's states and a curve's).
  const profile = page.locator("figure.plot", { has: page.locator(".rail-legend") });
  await expect(profile.locator(".plot-readout")).toHaveCount(0);
  expect(await legendOnOneLine(profile)).toBe(true);
  expect(await hoverAlongReceivers(page, profile.locator("canvas"))).toMatch(/^Receiver \d+/);
  // Every plot's head one: its title alone on its line, its buttons on the next at the right (the
  // sections' too); the window's profile and curve starting level.
  await expectPlotHeads(page.locator("main"), page.locator(".viz-plots-2").first().locator(":scope > *"));
  // The window card's arrows on its title's line, at its right (the user's).
  await expectArrowsOnTitles(page.locator("main"));
  // Every legend whole across its plot (the user's: the Vs profile's Uncertainty and Interfaces
  // on one line), what the pointer reads at the right.
  await expectLegendsWhole(page.locator("main"));
  await expectStillUnderPointer(page, page.locator("main"));
  const profileLegend = page.locator(".plot-legend").filter({ hasText: "Uncertainty" }).first();
  const tops = await Promise.all(
    ["Uncertainty", "Interfaces"].map(async (name) => (await profileLegend.getByText(name, { exact: true }).boundingBox())!.y),
  );
  expect(Math.abs(tops[0] - tops[1])).toBeLessThan(4);
  // Its Vs sections' true scale, first among their box's tools: the vertical exaggeration as
  // shown, 1× once pressed, the sections drawn again.
  const sections = page.locator(".card").filter({ hasText: "Vs, uncertainty and interface sections" });
  // Under the depth the data inform: grey, as on the Vs profile, never a colour of the scale (its
  // lowest Vs blue). Every column informed to a tenth of the section's height, veiled to its
  // bottom, the section drawn again: at three fifths of its height, no colour cast.
  const veiledSection = (url: URL) => url.pathname.endsWith("/velocity_section");
  await page.route(veiledSection, async (route) => {
    const section = await (await route.fetch()).json();
    const elevationsM: number[] = section.grid.elevations_m;
    const [topM, bottomM] = [elevationsM[0], elevationsM[elevationsM.length - 1]];
    section.informed_elevations_m = section.informed_elevations_m.map(() => topM - (topM - bottomM) / 10);
    section.grid.floor_elevations_m = elevationsM.length ? section.informed_elevations_m.map(() => bottomM) : undefined;
    await route.fulfill({ json: section });
  });
  const sectionDrawn = () => sections.locator("canvas").first().evaluate((canvas) => (canvas as HTMLCanvasElement).toDataURL());
  const unveiled = await sectionDrawn();
  await sections.getByText("Lateral smoothing", { exact: true }).click();
  await expect.poll(sectionDrawn).not.toBe(unveiled);
  const veiledRow = await sections.locator("canvas").first().evaluate((element) => {
    const canvas = element as HTMLCanvasElement;
    const scale = canvas.width / canvas.clientWidth;
    const pixels = canvas.getContext("2d")!.getImageData(0, 0, canvas.width, canvas.height).data;
    const [left, right] = [60, canvas.clientWidth - 16].map((one) => Math.round(one * scale));
    const y = Math.round((30 + 0.6 * (canvas.clientHeight - 30 - 40)) * scale);
    const casts: number[] = [];
    let shaded = 0;
    for (let x = left + 2; x < right - 2; x++) {
      const [r, g, b] = pixels.slice((y * canvas.width + x) * 4, (y * canvas.width + x) * 4 + 3);
      casts.push(Math.max(r, g, b) - Math.min(r, g, b));
      if (Math.max(r, g, b) < 245) shaded += 1;
    }
    return { cast: Math.max(...casts), shaded };
  });
  expect(veiledRow.shaded).toBeGreaterThan(0);
  expect(veiledRow.cast).toBeLessThanOrEqual(20);
  await page.unroute(veiledSection);
  await sections.getByText("Lateral smoothing", { exact: true }).click();
  await expect.poll(sectionDrawn).toBe(unveiled);
  const scale = sections.getByRole("button", { name: /^True scale/ });
  await expect(sections.locator(".box-tools > :first-child")).toHaveClass(/scale-switch/);
  await expect(scale).toHaveText(/^True scale [\d.]+×$/);
  await expect(scale).not.toHaveText("True scale 1×");
  const drawn = () => sections.locator("canvas").first().evaluate((canvas) => (canvas as HTMLCanvasElement).toDataURL());
  const exaggerated = await drawn();
  await scale.click();
  await expect(scale).toHaveText("True scale 1×");
  await expect(scale).toHaveAttribute("aria-pressed", "true");
  expect(await drawn()).not.toBe(exaggerated);
  await sections.scrollIntoViewIfNeeded();
  await page.screenshot({ path: test.info().outputPath("sections-true-scale.png") });
  // On a window so narrow its tools' line wraps: each line's controls one height and centred on
  // it, a Vs refused under its box moving none (the user's).
  const wide = page.viewportSize()!;
  await page.setViewportSize({ width: 1_024, height: 768 });
  const range = (name: string) => sections.getByRole("spinbutton", { name, exact: true });
  await range("Vs from").fill("2000");
  await range("Vs to").fill("1500");
  // Said once the box is left.
  await range("Vs to").press("Tab");
  await expect(sections.locator(".field-error")).toHaveCount(1);
  expect(Math.max(...(await expectPlotHeads(sections)))).toBeGreaterThan(1);
  await range("Vs to").fill("");
  await range("Vs from").fill("");
  await expect(sections.locator(".field-error")).toHaveCount(0);
  expect(Math.max(...(await expectPlotHeads(sections)))).toBeGreaterThan(1);
  await page.setViewportSize(wide);
  await stages.getByRole("tab", { name: /Dispersion/ }).click();
  // Its legend once shown (the inversion's stays until it is): an image's states and a curve's,
  // each outlined.
  await expect(profile.locator(".rail-legend-group.titled").first()).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("visualization-dispersion.png") });
  expect(await legendOnOneLine(profile)).toBe(true);
  await expectPlotHeads(page.locator("main"));
  await expectLegendsWhole(page.locator("main"));
  // Nothing moves as the pointer reads a plot (the user's: "no movement").
  await expectStillUnderPointer(page, page.locator("main"));

  // Back on the picking page from the menu: the run, and the window last shown, here.
  const lastShown = (await page.locator(".viz-unit-title strong").textContent())!;
  await page.getByRole("complementary").getByRole("link", { name: "Dispersion picking" }).click();
  await expect(windowTitle(page)).toHaveText(lastShown);
  await expect(page.getByRole("combobox", { name: "Run", exact: true })).toHaveValue(run);
});

test("a lasso is drawn by the left button alone", async ({ page, request }) => {
  const run = await computed(request);
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}`);
  await page.getByRole("listbox", { name: "Windows along the profile" }).getByRole("option").first().click();
  await expect(windowTitle(page)).toHaveText("xmid 2.5 m");
  // The strip's places said as every page says a window's.
  for (const label of await page.locator(".rail-axis span").allTextContents()) expect(label).toMatch(/^xmid [\d.]+ m$/);

  await lasso(page, "right");
  await expect(pickButton(page)).toBeDisabled();
  await lasso(page);
  await expect(pickButton(page)).toBeEnabled();

  // Picked once by a double click: the button off while the pick is saved.
  const asked: string[] = [];
  page.on("request", (request) => {
    if (request.url().endsWith("/picks/lasso")) asked.push(request.url());
  });
  await pickButton(page).dblclick();
  await expect(pickedCurves(page).getByText("rayleigh_0")).toBeVisible();
  expect(asked).toHaveLength(1);
});

test("a lasso goes on outside the image while the button is held: along the image's border, then back in, closed where the button is let go", async ({
  page,
  request,
}) => {
  const run = await computed(request);
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}`);
  await page.getByRole("listbox", { name: "Windows along the profile" }).getByRole("option").first().click();
  await expect(windowTitle(page)).toHaveText("xmid 2.5 m");
  const canvas = page.locator(".pick-grid canvas").first();
  const box = await wheelToMiddle(page, canvas);
  const at = (x: number, y: number) => [box.x + box.width * x, box.y + box.height * y] as const;
  // Begun in the image's upper part, out over the canvas's top and along above it, back in to its
  // lower part, let go there.
  await page.mouse.move(...at(0.3, 0.3));
  await page.mouse.down();
  for (const point of [[box.x + box.width * 0.3, box.y - 60], [box.x + box.width * 0.7, box.y - 60], at(0.7, 0.8), at(0.3, 0.8)] as const)
    await page.mouse.move(point[0], point[1], { steps: 8 });
  await page.mouse.up();
  await expect(pickButton(page)).toBeEnabled();

  const asked = page.waitForRequest((request) => request.url().endsWith("/picks/lasso"));
  await pickButton(page).click();
  const { lasso_vertices: vertices } = (await asked).postDataJSON() as { lasso_vertices: [number, number][] };
  const frequencies = vertices.map(([frequencyHz]) => frequencyHz);
  const velocities = vertices.map(([, velocityMPerS]) => velocityMPerS);
  // Outside, its points on the image's top border, from where it left to where it came back.
  const top = Math.max(...velocities);
  const along = frequencies.filter((_, i) => velocities[i] > top - 1e-6);
  expect(Math.max(...along) - Math.min(...along)).toBeGreaterThan(0.8 * (Math.max(...frequencies) - Math.min(...frequencies)));
  // Back in, its points down in the image's lower part: further below where it began than the
  // border is above it.
  expect(Math.min(...velocities)).toBeLessThan(velocities[0] - (top - velocities[0]));
});

test("the petro page chooses for a run the Silex model covering the most of its curves, until one is chosen for the run", async ({
  page,
  request,
}) => {
  // Two runs, mode 0 picked on a window of each.
  const runs = [await computed(request), await computed(request)];
  for (const run of runs) await boxed(request, run, 2.5);
  // Two models listed, sigpipe's bundled one and a site's (stood in); the first run's curves
  // covered best by the site's, the second's by none (the backend's answers stood in).
  const [bundled] = (await (await request.get(`${API_URL}/petro_inversion/models`)).json()) as { source: string; card: { name: string } }[];
  const site = { source: "imported", card: { ...bundled.card, name: "site_b" } };
  await page.route((url) => url.pathname === "/petro_inversion/models", (route) => route.fulfill({ json: [bundled, site] }));
  const coveringOf = (url: URL) => decodeURIComponent(url.pathname.slice("/petro_inversion/".length, -"/covering_model".length));
  await page.route(
    (url) => url.pathname.endsWith("/covering_model"),
    (route) => route.fulfill({ json: coveringOf(new URL(route.request().url())) === runs[0] ? "site_b" : null }),
  );
  const model = page.getByRole("combobox").filter({ hasText: "Choose a model" });
  const runField = page.getByRole("combobox", { name: "Run", exact: true });
  const covers = page.getByText(/ · covers the most windows$/);

  await page.goto(`/processing/petro-inversion?run=${encodeURIComponent(runs[0])}`);
  await expect(model).toHaveValue("site_b");
  await expect(covers).toBeVisible();
  // The second run: no model covering its curves, none chosen.
  await runField.selectOption(runs[1]);
  await expect(model).toHaveValue("");
  await expect(covers).toHaveCount(0);
  // The bundled model chosen for the first run: kept for it, on the page left and opened again;
  // the second run's choice still its own.
  await runField.selectOption(runs[0]);
  await expect(model).toHaveValue("site_b");
  await model.selectOption(bundled.card.name);
  await expect(covers).toHaveCount(0);
  await page.reload();
  await expect(model).toHaveValue(bundled.card.name);
  await runField.selectOption(runs[1]);
  await expect(model).toHaveValue("");
});

test("Measure's end: its button busy until the run's card is read again, never offered meanwhile", async ({ page, request }) => {
  const run = await computed(request);
  // The run's card as before Measure (60 units without a report), its Measure job (running, then
  // done) and what holds the run stood in; the card read after the job's end slow to come.
  let ended = false;
  let asked = 0;
  const job = { id: "e2e-measure", kind: "measuring", target: run, stopping: false, error: null, errors: [], completed: 0, total: 1, elapsed_s: null };
  await page.route(
    (url) => decodeURIComponent(url.pathname) === `/runs/${run}`,
    async (route) => {
      const card = await (await route.fetch()).json();
      if (!ended) return route.fulfill({ json: { ...card, unmeasured_count: 60 } });
      await new Promise((resolve) => setTimeout(resolve, 1_500));
      return route.fulfill({ json: card });
    },
  );
  await page.route(
    (url) => decodeURIComponent(url.pathname) === `/runs/${run}/hold`,
    (route) => route.fulfill({ json: { holder: asked > 0 && !ended ? "measuring" : null } }),
  );
  await page.route("**/jobs/measuring", (route) => route.fulfill({ status: 202, json: { ...job, state: "running" } }));
  await page.route("**/jobs/e2e-measure", (route) => {
    asked += 1;
    ended = asked > 2;
    return route.fulfill({ json: ended ? { ...job, state: "succeeded", completed: 1, elapsed_s: 2 } : { ...job, state: "running" } });
  });
  await page.goto(`/processing/visualization?run=${encodeURIComponent(run)}`);
  const lacking = page.getByText("60 units without a report");
  await expect(lacking).toBeVisible();
  // The button's states, each as it changes, from the click to the card read again.
  await page.evaluate(() => {
    const seen: string[] = [];
    (window as unknown as { seenMeasure: string[] }).seenMeasure = seen;
    new MutationObserver(() => {
      const button = [...document.querySelectorAll("button")].find((one) => /^(Measure|Measuring…)$/.test(one.textContent?.trim() ?? ""));
      const state = button ? `${button.textContent!.trim()}${button.disabled ? " (busy)" : ""}` : "none";
      if (seen[seen.length - 1] !== state) seen.push(state);
    }).observe(document.body, { subtree: true, childList: true, characterData: true, attributes: true });
  });
  await page.getByRole("button", { name: "Measure", exact: true }).click();
  await expect(lacking).toHaveCount(0, { timeout: 15_000 });
  const seen = await page.evaluate(() => (window as unknown as { seenMeasure: string[] }).seenMeasure);
  expect(seen.slice(seen.indexOf("Measuring… (busy)"))).toEqual(["Measuring… (busy)", "none"]);
});

test("an imported Silex model removed from its card, asked first; a bundled one has no bin", async ({ page, request }) => {
  const run = await computed(request);
  await boxed(request, run, 2.5);
  // A site's model beside sigpipe's (the backend's answers stood in): listed until removed.
  const [bundled] = (await (await request.get(`${API_URL}/petro_inversion/models`)).json()) as { source: string; card: { name: string } }[];
  const site = { source: "imported", card: { ...bundled.card, name: "site_c" } };
  let listed = [bundled, site];
  const removed: string[] = [];
  await page.route(
    (url) => url.pathname.startsWith("/petro_inversion/models"),
    (route) => {
      if (route.request().method() === "DELETE") {
        removed.push(decodeURIComponent(new URL(route.request().url()).pathname.split("/").pop()!));
        listed = [bundled];
        return route.fulfill({ status: 204 });
      }
      return route.fulfill({ json: listed });
    },
  );
  await page.goto(`/processing/petro-inversion?run=${encodeURIComponent(run)}`);
  const model = page.getByRole("combobox").filter({ hasText: "Choose a model" });
  const bin = page.getByRole("button", { name: "Remove this model", exact: true });
  await model.selectOption(bundled.card.name);
  await expect(bin).toHaveCount(0);
  await model.selectOption("site_c");
  // Asked first: kept, then removed; the list without it.
  await bin.click();
  await page.getByRole("button", { name: "Keep it", exact: true }).click();
  expect(removed).toEqual([]);
  await bin.click();
  await page.getByRole("button", { name: "Delete it", exact: true }).click();
  await expect(model.locator("option", { hasText: "site_c" })).toHaveCount(0);
  expect(removed).toEqual(["site_c"]);
});

test("a run being computed opens as it grows, each window shown as it finishes, without a reload", async ({
  page,
  request,
}) => {
  const run = await growing(await computed(request));
  try {
    await page.goto(`/processing/visualization?run=${encodeURIComponent(run.folder)}`);
    const state = page.locator(".viz-run-title").getByText("being computed", { exact: true });
    const dispersion = page.getByRole("tablist", { name: "Stages" }).getByRole("tab", { name: /Dispersion/ });
    const erase = page.getByRole("button", { name: "Erase the run shown" });
    await expect(state).toBeVisible();
    // Not erased while it is computed.
    await expect(erase).toHaveCount(0);
    await expect(dispersion).toContainText("0/1");
    await page.screenshot({ path: test.info().outputPath("visualization-growing.png") });

    // Its next window finished: shown as the page reads the run again; then its end.
    await run.next("finish");
    await expect(dispersion).toContainText("0/2", { timeout: 15_000 });
    await run.next("end");
    await expect(dispersion).toContainText("0/3", { timeout: 15_000 });
    await expect(state).toHaveCount(0);
    await expect(erase).toBeVisible();
    await page.screenshot({ path: test.info().outputPath("visualization-grown.png") });
  } finally {
    run.stop();
  }
});

test("the picking page follows a run being computed: each window shown as it finishes, without a reload", async ({
  page,
  request,
}) => {
  const run = await growing(await computed(request));
  try {
    await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run.folder)}`);
    await expect(page.getByText(/^Being computed\./)).toBeVisible();
    const count = page.locator(".rail-legend .badge", { hasText: /\/\d+ picked$/ });
    const chosen = page.getByRole("combobox", { name: "Run", exact: true }).locator("option:checked");
    await expect(count).toHaveText("0/1 picked");
    await expect(chosen).toContainText("1 window");

    // Its next window finished: in the rail and the run's list before its end.
    await run.next("finish");
    await expect(count).toHaveText("0/2 picked", { timeout: 15_000 });
    await expect(chosen).toContainText("2 windows", { timeout: 15_000 });
    await run.next("end");
    await expect(count).toHaveText("0/3 picked", { timeout: 15_000 });
  } finally {
    run.stop();
  }
});

test("a run being computed changes nowhere until it ends: no Measure, pick nor inversion; each page then reads it again, without a reload", async ({
  page,
  request,
}) => {
  // Its three windows picked, the profile saved of them; its copy computed, two windows finished:
  // its pseudo-section not saved for those two.
  const source = await computed(request);
  const xmidsM = (await (await request.get(`${API_URL}/dispersion/${encodeURIComponent(source)}/windows`)).json()) as number[];
  for (const xmidM of xmidsM) await boxed(request, source, xmidM);
  const run = await growing(source);
  try {
    await run.next("finish");
    const at = encodeURIComponent(run.folder);
    const computing = (shown: Page) => shown.getByText(/^Being computed\./);
    const atEnd = (shown: Page) => shown.getByText("Shown when the run ends.");

    // Visualization: the pseudo-section said shown at the end, no Measure.
    await page.goto(`/processing/visualization?run=${at}&tab=dispersion`);
    await expect(atEnd(page)).toBeVisible();
    await expect(page.getByRole("button", { name: "Measure" })).toHaveCount(0);
    await expect(page.getByText(/Measure the run/)).toHaveCount(0);
    await page.screenshot({ path: test.info().outputPath("visualization-computing.png"), fullPage: true });

    // The picking page: its window seen, nothing lassoed, picked nor deleted.
    const picking = await page.context().newPage();
    await picking.goto(`/processing/dispersion-picking?run=${at}&xmid=${xmidsM[0]}`);
    await expect(computing(picking)).toBeVisible();
    await expect(windowTitle(picking)).toHaveText(`xmid ${xmidsM[0]} m`);
    const autoPick = picking.getByRole("button", { name: "Auto-pick rayleigh_0" });
    await expect(autoPick).toBeDisabled();
    await expect(picking.locator(".curve-list button")).toBeDisabled();
    await expectTools(picking.locator(".pick-grid").getByRole("group", { name: "What a drag does" }), TOOLS, "Select");
    await expect(atEnd(picking)).toBeVisible();
    await picking.screenshot({ path: test.info().outputPath("picking-computing.png"), fullPage: true });

    // The seismic inversion page: its Invert held.
    const inversion = await page.context().newPage();
    await inversion.goto(`/processing/seismic-inversion?run=${at}`);
    await expect(computing(inversion)).toBeVisible();
    await expect(inversion.locator(".run-issue", { hasText: "the run's end" })).toBeVisible();
    await expect(inversion.getByRole("button", { name: "Invert" })).toBeDisabled();
    await inversion.screenshot({ path: test.info().outputPath("inversion-computing.png"), fullPage: true });

    // Its end: each page reads the run again.
    await run.next("end");
    await expect(atEnd(page)).toHaveCount(0, { timeout: 15_000 });
    await expect(page.locator(".viz-section", { hasText: "Pseudo-sections" }).locator("canvas").first()).toBeVisible();
    await expect(computing(picking)).toHaveCount(0, { timeout: 15_000 });
    await expect(autoPick).toBeEnabled();
    await expect(atEnd(picking)).toHaveCount(0);
    await expect(computing(inversion)).toHaveCount(0, { timeout: 15_000 });
    await expect(inversion.locator(".run-issue", { hasText: "the run's end" })).toHaveCount(0);
    // Each page's run selector says the run ended too.
    for (const shown of [picking, inversion]) {
      const chosen = shown.getByRole("combobox", { name: "Run", exact: true }).locator("option:checked");
      await expect(chosen).not.toContainText("being computed");
    }
    await picking.screenshot({ path: test.info().outputPath("picking-ended.png"), fullPage: true });
  } finally {
    run.stop();
  }
});

test("a window picked in another tab: shown once this tab is back in front", async ({ page, request }) => {
  const run = await computed(request);
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
  const curve = page.locator(".curve-list li").filter({ hasText: "rayleigh_0" });
  await expect(page.getByRole("button", { name: "Auto-pick rayleigh_0" })).toBeEnabled();
  await expect(curve).toHaveCount(0);
  // Picked elsewhere, while this tab is behind; then this tab in front again.
  await boxed(request, run, 2.5);
  await page.evaluate(() => window.dispatchEvent(new Event("focus")));
  await expect(curve).toHaveCount(1);
});

test("a window back in front reads its picks alone: its image not downloaded again, the mode typed kept", async ({ page, request }) => {
  const run = await computed(request);
  await boxed(request, run, 2.5);
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
  await expect(page.locator(".curve-list li").filter({ hasText: "rayleigh_0" })).toHaveCount(1);
  const mode = page.getByLabel("Mode number");
  await expect(mode).toHaveValue("1");
  // Mode 0 to be picked again.
  await mode.fill("0");
  const images: string[] = [];
  page.on("request", (sent) => {
    if (sent.url().endsWith("/image")) images.push(sent.url());
  });
  const picksRead = page.waitForResponse((answer) => answer.url().endsWith("/windows/2.5/picks") && answer.request().method() === "GET");
  await page.evaluate(() => window.dispatchEvent(new Event("focus")));
  await picksRead;
  await page.waitForTimeout(300);
  expect(images).toEqual([]);
  await expect(mode).toHaveValue("0");
});

test("a window's picks read as the tab came back, answered after a deletion, never bring the curve back", async ({ page, request }) => {
  const run = await computed(request);
  await boxed(request, run, 2.5);
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
  const curve = page.locator(".curve-list li").filter({ hasText: "rayleigh_0" });
  await expect(curve).toHaveCount(1);
  // The read the tab's return asks: the picks as they were, answered late.
  await page.route("**/windows/2.5/picks", async (route) => {
    if (route.request().method() !== "GET") return route.fallback();
    const response = await route.fetch();
    await new Promise((done) => setTimeout(done, 1_500));
    await route.fulfill({ response });
  });
  const lateRead = page.waitForResponse((answer) => answer.url().endsWith("/windows/2.5/picks") && answer.request().method() === "GET");
  await page.evaluate(() => window.dispatchEvent(new Event("focus")));
  // Deleted meanwhile: gone, and still gone once the late read is in.
  await curve.getByRole("button", { name: "Delete rayleigh_0", exact: true }).click();
  await curve.getByRole("button", { name: "Delete it" }).click();
  await expect(curve).toHaveCount(0);
  await lateRead;
  await page.waitForTimeout(300);
  await expect(curve).toHaveCount(0);
  await page.unrouteAll({ behavior: "ignoreErrors" });
});

test("a run erased in another tab: its picking page says so, nothing left to pick", async ({ page, request }) => {
  const run = await computed(request);
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
  const autoPick = page.getByRole("button", { name: "Auto-pick rayleigh_0" });
  await expect(autoPick).toBeEnabled();
  expect((await request.delete(`${API_URL}/runs/${encodeURIComponent(run)}`)).ok()).toBe(true);
  // Seen at the run's next check.
  await expect(page.getByText("This run was erased. Choose another.")).toBeVisible({ timeout: 10_000 });
  await expect(autoPick).toBeDisabled();
});

test("an address naming a run erased since, or a window the run has not: said on each page, nothing else opened", async ({ page, request }) => {
  const kept = await computed(request);
  const run = await computed(request);
  const at = encodeURIComponent(run);
  expect((await request.delete(`${API_URL}/runs/${at}`)).ok()).toBe(true);
  // Every page of a run: the run said gone once, a warning, no read said failed; the address kept.
  const pages = ["dispersion-picking", "seismic-inversion", "petro-inversion", "visualization"];
  for (const address of pages.map((shown) => `/processing/${shown}?run=${at}`)) {
    await page.goto(address);
    await expect(page.locator(".callout.warn", { hasText: "This run was erased. Choose another." })).toBeVisible();
    await expect(page.locator(".callout.error")).toHaveCount(0);
    expect(new URL(page.url()).searchParams.get("run")).toBe(run);
  }
  // A window the run has not: said, as the picking page says its own.
  await page.goto(`/processing/visualization?run=${encodeURIComponent(kept)}&xmid=nope`);
  await expect(page.getByText("No window at xmid nope in this run. Choose another.")).toBeVisible();
});

test("Visualization names its run and window in its address as the picking page does, and the two show the same", async ({ page, request }) => {
  const run = await computed(request);
  const address = () => new URL(page.url()).searchParams;
  // Opened by itself: the run it shows, named in its address.
  await page.goto("/processing/visualization");
  const runShown = page.getByRole("combobox", { name: "Run", exact: true });
  await expect(runShown).not.toHaveValue("");
  await expect.poll(() => address().get("run")).toBe(await runShown.inputValue());
  // A window by its middle, xmid=, as the picking page names it; the next one, so too.
  await page.goto(`/processing/visualization?run=${encodeURIComponent(run)}&tab=dispersion&xmid=8.5`);
  const unitTitle = page.locator(".viz-unit-title strong");
  await expect(unitTitle).toHaveText("xmid 8.5 m");
  // The profile's windows read (the arrows step along them).
  await expect(page.locator("figure.plot", { has: page.locator(".rail-legend") }).locator(".rail-legend-group.titled").first()).toBeVisible();
  await page.keyboard.press("ArrowLeft");
  await expect(unitTitle).toHaveText("xmid 5.5 m");
  await expect.poll(() => address().get("xmid")).toBe("5.5");
  // The menu's Dispersion picking shows that run and window; back, the window picking chose.
  await page.getByRole("link", { name: "Dispersion picking" }).click();
  await expect(windowTitle(page)).toHaveText("xmid 5.5 m");
  expect(address().get("run")).toBe(run);
  await page.keyboard.press("ArrowRight");
  await expect(windowTitle(page)).toHaveText("xmid 8.5 m");
  await page.getByRole("link", { name: "Visualization" }).click();
  await expect(unitTitle).toHaveText("xmid 8.5 m");
  expect(address().get("run")).toBe(run);
  // A window the run has not: said.
  await page.goto(`/processing/visualization?run=${encodeURIComponent(run)}&tab=dispersion&xmid=99`);
  await expect(page.getByText("No window at xmid 99 m in this run. Choose another.")).toBeVisible();
});

test("a page left before its answers came writes nothing in the address of the page taking its place", async ({ page, request }) => {
  await computed(request);
  // Visualization waiting on its runs, which it names the newest of in its address.
  let answer!: () => void;
  const held = new Promise<void>((resolve) => (answer = () => resolve()));
  await page.route(`${API_URL}/runs`, async (route) => {
    await held;
    await route.continue();
  });
  await page.goto("/processing/visualization");
  const runShown = page.getByRole("combobox", { name: "Run", exact: true });
  await expect(page.getByRole("heading", { name: "Visualization", exact: true })).toBeVisible();
  // Left for the AI agent's page, not drawn yet (a link followed: its page drawn after the
  // address changes), when the runs come: the address stays the agent's.
  await page.evaluate(() => history.pushState(null, "", "/processing/agent"));
  answer();
  await expect(runShown).not.toHaveValue("");
  await page.waitForTimeout(500);
  expect(new URL(page.url()).pathname + new URL(page.url()).search).toBe("/processing/agent");
  await page.unroute(`${API_URL}/runs`);
});

test("Visualization left on a profile's records alone comes back on them, not on the run shown before", async ({ page, request }) => {
  const run = await computed(request);
  const address = () => new URL(page.url()).searchParams;
  await page.goto(`/processing/visualization?run=${encodeURIComponent(run)}`);
  const runShown = page.getByRole("combobox", { name: "Run", exact: true });
  await expect(runShown).toHaveValue(run);
  await runShown.selectOption({ label: "Records only" });
  await expect.poll(() => address().get("run")).toBe("");
  // Away to a page that shares no run, back by the menu: the records it was left on.
  await page.getByRole("link", { name: "Active", exact: true }).click();
  await expect(page).toHaveURL(/\/processing\/active/);
  await page.getByRole("link", { name: "Visualization" }).click();
  await expect(profileField(page)).toHaveValue(PROFILE);
  await expect(runShown).toHaveValue("");
  await expect(page.getByText("This run was erased. Choose another.")).toHaveCount(0);
});

test("a curve's deletion asked on the picking page: Escape keeps it, as Keep it does", async ({ page, request }) => {
  const run = await computed(request);
  await boxed(request, run, 2.5);
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
  const curve = page.locator(".curve-list li").filter({ hasText: "rayleigh_0" });
  await curve.getByRole("button", { name: "Delete rayleigh_0", exact: true }).click();
  await expect(curve).toContainText("Delete this curve?");
  await page.keyboard.press("Escape");
  await expect(curve).not.toContainText("Delete this curve?");
  await expect(curve).toHaveCount(1);
});

/** The middle of what `element` shows. */
async function centreOf(element: Locator) {
  const box = (await element.boundingBox())!;
  return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
}

/** Whether `element` shows over `point`: a click there lands on it. */
async function over(element: Locator, point: { x: number; y: number }) {
  return element.evaluate((shown, { x, y }) => shown.contains(document.elementFromPoint(x, y)), point);
}

/** The colours `element` is shown in: its fill and its text's. */
const coloursOf = (element: Locator) =>
  element.evaluate((shown) => {
    const style = getComputedStyle(shown);
    return [style.backgroundColor, style.color];
  });

test("a curve's deletion asked over its bin: Keep it where the bin was, Delete it beside it, the curve's badge in place; Delete it deletes the curve", async ({
  page,
  request,
}) => {
  const run = await computed(request);
  await boxed(request, run, 2.5);
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
  const curve = page.locator(".curve-list li").filter({ hasText: "rayleigh_0" });
  const badge = curve.getByText("By hand", { exact: true });
  const bin = await centreOf(curve.getByRole("button", { name: "Delete rayleigh_0", exact: true }));
  const badgeBefore = (await badge.boundingBox())!;
  await page.mouse.click(bin.x, bin.y);
  const asked = curve.getByRole("group", { name: "Delete this curve?" });
  await expect(asked).toBeVisible();
  // Keep it where the bin was, Delete it beside it, on its line.
  const keep = asked.getByRole("button", { name: "Keep it", exact: true });
  expect(await over(keep, bin)).toBe(true);
  const remove = asked.getByRole("button", { name: "Delete it", exact: true });
  expect(Math.abs((await centreOf(keep)).y - (await centreOf(remove)).y)).toBeLessThanOrEqual(0.5);
  // The badge where it was.
  const badgeAfter = (await badge.boundingBox())!;
  expect(Math.abs(badgeAfter.x - badgeBefore.x)).toBeLessThanOrEqual(0.5);
  expect(Math.abs(badgeAfter.y - badgeBefore.y)).toBeLessThanOrEqual(0.5);
  await remove.click();
  await expect(curve).toHaveCount(0);
});

test("a run's erasure asked over its bin as a curve's deletion is, in the same colours: Keep it where the bin was", async ({
  page,
  request,
}) => {
  const run = await computed(request);
  await boxed(request, run, 2.5);
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
  const curve = page.locator(".curve-list li").filter({ hasText: "rayleigh_0" });
  await curve.getByRole("button", { name: "Delete rayleigh_0", exact: true }).click();
  const curveColours = await coloursOf(curve.getByRole("group", { name: "Delete this curve?" }));
  await page.getByRole("button", { name: "Keep it", exact: true }).click();

  await page.goto(`/processing/visualization?run=${encodeURIComponent(run)}`);
  const bin = await centreOf(page.getByRole("button", { name: "Erase the run shown" }));
  await page.mouse.click(bin.x, bin.y);
  const asked = page.getByRole("group", { name: /^Erase .+\?$/ });
  await expect(asked).toContainText("This permanently erases the run's windows");
  expect(await over(asked.getByRole("button", { name: "Keep it", exact: true }), bin)).toBe(true);
  expect(await coloursOf(asked)).toEqual(curveColours);
  // Kept by a click elsewhere, as by Keep it.
  await page.getByRole("heading", { level: 1 }).click();
  await expect(asked).toHaveCount(0);
});

test("a double click on a curve's bin asks and deletes nothing: its second click, on Keep it, leaves the question asked", async ({ page, request }) => {
  const run = await computed(request);
  await boxed(request, run, 2.5);
  await page.goto(`/processing/dispersion-picking?run=${encodeURIComponent(run)}&xmid=2.5`);
  const deleted: string[] = [];
  page.on("request", (sent) => {
    if (sent.method() === "DELETE") deleted.push(sent.url());
  });
  const curve = page.locator(".curve-list li").filter({ hasText: "rayleigh_0" });
  await curve.getByRole("button", { name: "Delete rayleigh_0", exact: true }).dblclick();
  await expect(curve.getByRole("group", { name: "Delete this curve?" })).toBeVisible();
  await page.waitForTimeout(500);
  expect(deleted).toEqual([]);
  await expect(curve).toHaveCount(1);
});

test("a run a job works on changes nowhere else until it ends: its picking frozen, its other inversion held; free again once it stops, without a reload", async ({
  page,
  request,
}) => {
  const run = await computed(request);
  await boxed(request, run, 2.5);
  await boxed(request, run, 5.5);
  // An inversion long enough to be watched (a million iterations a chain), stopped once seen.
  const prior = {
    kind: "fixed",
    layers: [
      { max_shear_velocity_m_per_s: 400, max_thickness_m: 5 },
      { max_shear_velocity_m_per_s: 400, min_thickness_m: null, max_thickness_m: null },
    ],
  };
  const sampling = { iteration_count: 1_000_000, burn_in_count: 100, chain_count: 2 };
  const posted = await request.post(`${API_URL}/jobs/inversion`, {
    data: { folder: run, positions_m: [2.5, 5.5], workers: 1, modes: [0], prior, sampling },
  });
  let job = await posted.json();
  await expect
    .poll(async () => (job = await (await request.get(`${API_URL}/jobs/${job.id}`)).json()).state, { timeout: 60_000 })
    .toBe("running");
  const at = encodeURIComponent(run);
  const held = (shown: Page) => shown.getByText(/^In use by an inversion job\./);
  const autoPick = page.getByRole("button", { name: "Auto-pick rayleigh_0" });
  const petro = await page.context().newPage();
  try {
    // The picking page: its window seen, nothing picked nor deleted.
    await page.goto(`/processing/dispersion-picking?run=${at}&xmid=2.5`);
    await expect(held(page)).toBeVisible();
    await expect(autoPick).toBeDisabled();
    await expect(page.locator(".curve-list button")).toBeDisabled();
    await page.screenshot({ path: test.info().outputPath("picking-inverted.png"), fullPage: true });
    // The petrophysical inversion: its Invert waits for the job's end.
    await petro.goto(`/processing/petro-inversion?run=${at}`);
    await expect(held(petro)).toBeVisible();
    await expect(petro.locator(".run-issue", { hasText: "the job's end" })).toBeVisible();
    await expect(petro.getByRole("button", { name: "Invert" })).toBeDisabled();
  } finally {
    await request.post(`${API_URL}/jobs/${job.id}/stop`);
  }
  // Stopped: each page free again.
  await expect(held(page)).toHaveCount(0, { timeout: 15_000 });
  await expect(autoPick).toBeEnabled();
  await expect(page.locator(".curve-list button")).toBeEnabled();
  await expect(held(petro)).toHaveCount(0, { timeout: 15_000 });
  await expect(petro.locator(".run-issue", { hasText: "the job's end" })).toHaveCount(0);
});

test("an old workflow's run: its cards without why, lengths tried nor history, their checks shown; a record's own mute on its card and over its traces", async ({
  page,
  request,
}) => {
  const folder = oldWorkflowRun(await computed(request));
  const fold = (title: string) =>
    page.locator("details.viz-fold").filter({ has: page.locator("summary", { hasText: new RegExp(`^${title}$`) }) });
  await page.goto(`/processing/visualization?run=${encodeURIComponent(folder)}&tab=records&rec=1.mseed`);

  // The run's card: PACo's, its settings' tiles, none said set by whom, no why nor lengths tried;
  // its history its profile, computed by PACo.
  await expect(page.locator(".viz-run-title .badge", { hasText: /^PACo$/ })).toHaveAttribute("data-tip", "Made with PACo");
  await fold("History").locator("summary").click();
  await expect(fold("History").locator("tbody tr").first()).toContainText("Profile");
  await expect(fold("History").locator("tbody tr").first().locator(".badge")).toHaveText("PACo");
  await expect(page.locator(".viz-tile").first()).toBeVisible();
  await expect(page.locator(".viz-origin")).toHaveCount(0);
  await expect(fold("Why")).toHaveCount(0);
  await expect(fold("Window lengths tried")).toHaveCount(0);
  // The record's card: its own mute among its settings, its checks sigpipe's, as every run's.
  const settings = fold("Settings");
  await settings.locator("summary").click();
  await expect(settings).toContainText("from 150 m/s");
  await expect(fold("Checks")).toBeVisible();
  // Its traces: what its mute removed veiled, said so where the pointer is on it (its last
  // second, past every trace's slowest arrival), not before (its first milliseconds).
  const gather = page.locator(".plot-head", { hasText: "preprocessed, as the windows used it" }).locator("xpath=following-sibling::figure[1]");
  const readout = gather.locator(".plot-readout");
  const box = await wheelToMiddle(page, gather.locator("canvas"));
  await page.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.8);
  await expect(readout).toContainText("Muted");
  await page.mouse.move(box.x + box.width * 0.6, box.y + 30);
  await expect(readout).toContainText("Time");
  await expect(readout).not.toContainText("Muted");
  await page.screenshot({ path: test.info().outputPath("old-workflow-run-record.png"), fullPage: true });

  // A window's card: its own settings and checks, no history (the run's card holds the run's).
  await page.goto(`/processing/visualization?run=${encodeURIComponent(folder)}&tab=dispersion&xmid=2.5`);
  await expect(fold("Settings")).toBeVisible();
  await expect(page.locator(".viz-section details.viz-fold > summary", { hasText: /^History$/ })).toHaveCount(0);
  await expect(fold("Checks")).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("old-workflow-run-window.png"), fullPage: true });
});

test("a window's soil column: each layer's soil, thickness and N in it and under the pointer, no axis across, its soils and water table in its legend, as tall as the fit beside it", async ({
  page,
  request,
}) => {
  const run = await computed(request);
  await boxed(request, run, 2.5);
  const [bundled] = (await (await request.get(`${API_URL}/petro_inversion/models`)).json()) as { card: { name: string } }[];
  const posted = await request.post(`${API_URL}/jobs/petro_inversion`, {
    data: { folder: run, positions_m: [2.5], model_name: bundled.card.name, workers: 1 },
  });
  let job = await posted.json();
  await expect
    .poll(async () => (job = await (await request.get(`${API_URL}/jobs/${job.id}`)).json()).state, { timeout: 120_000 })
    .not.toMatch(/^(queued|running)$/);
  expect(job.state).toBe("succeeded");

  await page.goto(`/processing/visualization?run=${encodeURIComponent(run)}&tab=petro&xmid=2.5`);
  const plot = (title: RegExp) => page.locator(".plot-head", { hasText: title }).locator("xpath=following-sibling::figure[1]");
  const column = plot(/^Soil column$/);
  await expect(column.locator(".plot-legend")).toContainText("Water table,");
  // Its plots' heads as every plot's: their controls one height, on one line (the user's).
  await expectPlotHeads(page.locator("main"));
  await expect(column.locator(".plot-legend > span", { hasText: /^N$/ })).toHaveCount(0);
  // As tall as the fit beside it.
  const height = async (figure: ReturnType<typeof plot>) => (await figure.locator("canvas").boundingBox())?.height;
  expect(await height(column)).toBe(await height(plot(/^Picked and modeled curve/)));
  // Under the pointer, near the column's top: the layer there, its soil, thickness and N, and the
  // depth.
  const box = await wheelToMiddle(page, column.locator("canvas"));
  await page.mouse.move(box.x + box.width / 2, box.y + 24);
  const readout = column.locator(".plot-readout");
  await expect(readout).toContainText(" m · N ");
  await expect(readout).toContainText("Depth");
  // No axis across: the depth alone read beside the layer.
  await expect(readout).not.toContainText("; N ");
  await page.screenshot({ path: test.info().outputPath("soil-column.png"), fullPage: true });
});

test("a run made by hand says so, its history its profile and your pick; no card shows a Details fold, each shows its Checks", async ({ page, request }) => {
  const run = await computed(request);
  await boxed(request, run, 2.5);
  const fold = (title: string) =>
    page.locator("details.viz-fold").filter({ has: page.locator("summary", { hasText: new RegExp(`^${title}$`) }) });
  const titled = (title: string) => fold("Checks").locator("th", { hasText: new RegExp(`^${title}$`) });

  // The run's card: made on PAC's pages, by the user; its history its profile, then the curve picked.
  await page.goto(`/processing/visualization?run=${encodeURIComponent(run)}&tab=records&rec=1.mseed`);
  await expect(page.locator(".viz-run-title .badge", { hasText: /^User$/ })).toHaveAttribute("data-tip", "Made on PAC's pages");
  await fold("History").locator("summary").click();
  const rows = fold("History").locator("tbody tr");
  await expect(rows).toHaveCount(2);
  await expect(rows.nth(0)).toContainText("Profile");
  await expect(rows.nth(1)).toContainText("xmid 2.5 m");
  await expect(rows.nth(1)).toContainText("picked by hand");
  for (const row of await rows.all()) await expect(row.locator(".badge")).toHaveText("User");
  // A record's card: its signal's measures and the windows it serves, in its Checks.
  await expect(fold("Checks")).toBeVisible();
  await expect(fold("Details")).toHaveCount(0);
  await fold("Checks").locator("summary").click();
  for (const title of ["Signal", "Windows"]) await expect(titled(title)).toBeVisible();
  await expect(fold("Checks")).toContainText("Used by");
  // A window's card: its image's, its curve's (by its mode's name) and its shots', a table each.
  await page.goto(`/processing/visualization?run=${encodeURIComponent(run)}&tab=dispersion&xmid=2.5`);
  await expect(fold("Checks")).toBeVisible();
  await expect(fold("Details")).toHaveCount(0);
  await fold("Checks").locator("summary").click();
  for (const title of ["Image", "rayleigh_0", "Shots"]) await expect(titled(title)).toBeVisible();
  await expect(fold("Checks")).toContainText("Coherent band");
  await page.screenshot({ path: test.info().outputPath("checks-window.png"), fullPage: true });
});

test("a run erased on Visualization: asked over its bin, kept or erased, gone from the picker and the processing folder", async ({
  page,
  request,
}) => {
  const run = await computed(request);
  await page.goto(`/processing/visualization?run=${encodeURIComponent(run)}`);
  const picked = page.getByRole("combobox", { name: "Run", exact: true });
  const erase = page.getByRole("button", { name: "Erase the run shown" });
  const asked = page.getByRole("group", { name: `Erase ${run}?` });
  await expect(picked).toHaveValue(run);
  // Kept: the run stays shown.
  await erase.click();
  await expect(asked).toContainText(
    "permanently erases the run's windows, picks, inversions and figures from data/processing",
  );
  await page.screenshot({ path: test.info().outputPath("erase-run.png") });
  await asked.getByRole("button", { name: "Keep it" }).click();
  await expect(asked).toHaveCount(0);
  // Escape keeps it too, as it closes every question.
  await erase.click();
  await expect(asked).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(asked).toHaveCount(0);
  await expect(picked).toHaveValue(run);
  await expect(picked).toHaveValue(run);
  // Erased: its profile's next run (or its records) shown, the run gone.
  await erase.click();
  await asked.getByRole("button", { name: "Erase the run" }).click();
  await expect(picked.locator("option").and(page.locator(`[value="${run}"]`))).toHaveCount(0);
  await expect(picked).not.toHaveValue(run);
  await expect(page.locator(".callout.error")).toHaveCount(0);
  expect(existsSync(`${DATA}/processing/${run}`)).toBe(false);
});

test("a run's section modeled: a drawing over it with the profile's receivers and shots, opened on the Drawing page", async ({
  page,
  request,
}) => {
  test.setTimeout(240_000);
  const run = await computed(request);
  await boxed(request, run, 2.5);
  await boxed(request, run, 5.5);
  // One window inverted, no section yet: the button waits, saying for what.
  await inverted(request, run, [2.5]);
  await page.goto(`/processing/visualization?run=${encodeURIComponent(run)}&tab=inversion`);
  const model = page.getByRole("button", { name: "Model this section" });
  await expect(model).toHaveAttribute("data-tip", "Needs 2 inverted windows.", { timeout: 10_000 });
  await expect(model).toBeDisabled();
  // Begun from the Drawing page too (Begin from): refused, the server's reason under the form,
  // nothing opened.
  const newFromRun = async (named: string) => {
    const card = page.locator(".new-drawing");
    await card.getByLabel("Name", { exact: true }).fill(named);
    await card.getByRole("combobox", { name: "Begin from" }).selectOption({ label: "A run's inverted section" });
    return card;
  };
  const chooseRun = async (card: Locator) => {
    await card.getByRole("combobox", { name: "Profile", exact: true }).selectOption(PROFILE);
    await card.getByRole("combobox", { name: "Run", exact: true }).selectOption(run);
  };
  await page.goto("/modeling/drawing");
  let card = await newFromRun(`refused-${Date.now()}`);
  await chooseRun(card);
  await card.getByRole("spinbutton", { name: "Density" }).fill("1900");
  await card.getByRole("button", { name: "Begin the drawing" }).click();
  await expect(card.locator(".callout.error")).toContainText("Needs 2 inverted windows.");
  await expect(page).toHaveURL(/\/modeling\/drawing$/);
  await inverted(request, run, [5.5]);
  await page.goto(`/processing/visualization?run=${encodeURIComponent(run)}&tab=inversion`);
  // A job holding the run: the button waits for its end.
  await page.route("**/runs/*/hold", (route) => route.fulfill({ json: { holder: "inversion" } }));
  await expect(model).toBeDisabled({ timeout: 10_000 });
  await page.unroute("**/runs/*/hold");
  await expect(model).toBeEnabled({ timeout: 10_000 });

  await model.click();
  const popup = page.getByRole("dialog", { name: "Model this section" });
  const create = popup.getByRole("button", { name: "Create the drawing" });
  // The section as the card shows it (smoothed); no density until one is typed.
  await expect(popup.getByRole("button", { name: "Smoothed", exact: true })).toHaveAttribute("aria-pressed", "true");
  await popup.screenshot({ path: test.info().outputPath("model-this-section-opened.png"), animations: "disabled" });
  const name = `modeled-${Date.now()}`;
  await popup.getByRole("spinbutton", { name: "Density" }).fill("1900");
  await popup.getByRole("button", { name: "Raw", exact: true }).click();
  await expect(create).toBeDisabled();
  // The name taken as typed, the field not left: Create follows it. A name the server refuses (a
  // field profile's): said under the form, nothing opened.
  await popup.getByRole("textbox", { name: "Name" }).fill(PROFILE);
  await expect(create).toBeEnabled();
  await create.click();
  await expect(popup.locator(".callout.error")).toContainText("A field profile named 'shots' exists");
  await expect(page).toHaveURL(/\/processing\/visualization/);
  await popup.getByRole("textbox", { name: "Name" }).fill(name);
  await expect(create).toBeEnabled();
  // A job holding the run while the popup is open: Create waits for its end, the popup says why.
  await page.route("**/runs/*/hold", (route) => route.fulfill({ json: { holder: "inversion" } }));
  await expect(popup.getByText("In use by an inversion job")).toBeVisible({ timeout: 10_000 });
  await expect(create).toBeDisabled();
  await page.unroute("**/runs/*/hold");
  await expect(create).toBeEnabled({ timeout: 10_000 });
  await popup.screenshot({ path: test.info().outputPath("model-this-section.png"), animations: "disabled" });
  // Some seconds on a long profile (its first shot meshed): the button says so meanwhile.
  await page.route("**/modeling/drawings", async (route) => {
    if (route.request().method() === "POST") await new Promise((resolve) => setTimeout(resolve, 3_000));
    await route.continue();
  });
  await create.click();
  await expect(popup.getByRole("button", { name: "Creating the drawing…" })).toBeDisabled();
  // Meanwhile the popup stays: its close waits, and Escape.
  await expect(popup.getByRole("button", { name: "Close" })).toBeDisabled();
  await page.keyboard.press("Escape");
  await expect(popup).toBeVisible();

  // Opened on the Drawing page: over the section, the profile's 12 receivers and 2 shots.
  await expect(page).toHaveURL(new RegExp(`/modeling/drawing\\?drawing=${name}$`));
  await expect(page.locator(".section .receiver")).toHaveCount(12, { timeout: 30_000 });
  await expect(page.locator(".section .shot")).toHaveCount(2);
  await page.screenshot({ path: test.info().outputPath("drawing-over-section.png"), fullPage: true });
  // Read under the pointer: the section's Vs (the user's), then each view's value; its views Vs,
  // Vp and the density (it holds no soil), the ground beyond the model in the view's colours.
  const readout = page.locator(".section .plot-readout");
  const frame = (await page.locator(".section .plot-frame").boundingBox())!;
  const pointAtMiddle = () => page.mouse.move(frame.x + frame.width / 2, frame.y + frame.height / 2);
  await pointAtMiddle();
  await expect(readout).toContainText(/Vs \d[\d\u202f]* m\/s/);
  const views = page.getByRole("group", { name: "Shown" });
  await expect(views.getByRole("button")).toHaveText(["Vs", "Vp", "Density"]);
  await expect(views.getByRole("button", { name: "Vs" })).toHaveAttribute("aria-pressed", "true");
  const bar = page.locator(".section .colour-bar text.axis");
  await expect(bar).toHaveText("Vs (m/s)");
  const beyond = page.locator(".section g.past-model canvas").first();
  await expect(beyond).toBeAttached({ timeout: 15_000 });
  const beyondPainted = () => beyond.evaluate((canvas: HTMLCanvasElement) => canvas.toDataURL());
  const shearBeyond = await beyondPainted();
  await views.getByRole("button", { name: "Vp" }).click();
  await expect(bar).toHaveText("Vp (m/s)");
  await pointAtMiddle();
  await expect(readout).toContainText(/Vp \d[\d\u202f]* m\/s/);
  await page.screenshot({ path: test.info().outputPath("drawing-over-section-vp.png"), fullPage: true });
  // A view asked while another is being answered: the picture shown stays until its answer, the
  // view asked last shown in the end.
  const densityPreview = (url: URL) => url.pathname.endsWith("/preview") && url.searchParams.get("shown") === "density";
  await page.route(densityPreview, async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 2_000));
    await route.continue();
  });
  await views.getByRole("button", { name: "Density" }).click();
  await expect(bar).toHaveText("Vp (m/s)");
  await views.getByRole("button", { name: "Vs" }).click();
  await expect(bar).toHaveText("Vs (m/s)", { timeout: 10_000 });
  await page.waitForTimeout(2_500);
  await expect(bar).toHaveText("Vs (m/s)");
  await page.unroute(densityPreview);
  // The density typed (one in every cell), kept in the address: a reload shows it again.
  await views.getByRole("button", { name: "Density" }).click();
  await expect(bar).toHaveText("Density (kg/m³)");
  await pointAtMiddle();
  await expect(readout).toContainText(/Density 1\u202f?900 kg\/m³/);
  // The ground beyond the model in the view's colours: one density, one colour (a section's Vp, its
  // Vs times one ratio, looks as its Vs).
  await expect.poll(beyondPainted).not.toBe(shearBeyond);
  await expect(page).toHaveURL(/[?&]shown=density/);
  await page.reload();
  await expect(views.getByRole("button", { name: "Density" })).toHaveAttribute("aria-pressed", "true");
  await expect(bar).toHaveText("Density (kg/m³)");

  // Begun from the Drawing page: no run yet, said, Begin waiting; the run chosen, Smoothed first;
  // a job holding the run, Begin waits, saying why; begun, the profile's receivers and shots.
  await page.getByRole("combobox", { name: "Drawing" }).selectOption({ label: "New drawing…" });
  await page.route("**/runs", (route) => route.fulfill({ json: [] }));
  const begun = `begun-${Date.now()}`;
  card = await newFromRun(begun);
  await card.getByRole("spinbutton", { name: "Density" }).fill("1900");
  const begin = card.getByRole("button", { name: "Begin the drawing" });
  await expect(card.getByText("No run yet")).toBeVisible();
  await expect(begin).toBeDisabled();
  await page.unroute("**/runs");
  // The runs listed again as the run's section is chosen again.
  await card.getByRole("combobox", { name: "Begin from" }).selectOption({ label: "A blank ground" });
  await card.getByRole("combobox", { name: "Begin from" }).selectOption({ label: "A run's inverted section" });
  await chooseRun(card);
  await expect(card.getByRole("button", { name: "Smoothed", exact: true })).toHaveAttribute("aria-pressed", "true");
  await expect(card.getByRole("spinbutton", { name: "Density" })).toHaveValue("1900");
  await page.route("**/runs/*/hold", (route) => route.fulfill({ json: { holder: "inversion" } }));
  await expect(card.getByText("In use by an inversion job")).toBeVisible({ timeout: 10_000 });
  await expect(begin).toBeDisabled();
  await page.unroute("**/runs/*/hold");
  await expect(begin).toBeEnabled({ timeout: 10_000 });
  await page.screenshot({ path: test.info().outputPath("begin-from-run-section.png"), fullPage: true });
  await begin.click();
  // The view chosen kept in the address (shown=).
  await expect(page).toHaveURL(new RegExp(`/modeling/drawing\\?(.*&)?drawing=${begun}(&|$)`));
  await expect(page.locator(".section .receiver")).toHaveCount(12, { timeout: 30_000 });
  await expect(page.locator(".section .shot")).toHaveCount(2);
  expect((await request.delete(`${API_URL}/modeling/drawings/${encodeURIComponent(begun)}`)).ok()).toBe(true);
  // The other tests' lists as they were.
  expect((await request.delete(`${API_URL}/modeling/drawings/${encodeURIComponent(name)}`)).ok()).toBe(true);
});
