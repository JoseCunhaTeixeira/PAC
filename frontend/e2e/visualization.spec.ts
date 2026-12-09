import { type APIRequestContext, expect, type Locator, type Page, test } from "@playwright/test";
import { API_URL } from "../playwright.config";

// Modeling's Visualization. A line made and a shot's waves watched by PAC's own jobs, SPECFEM2D's
// runs stood in for (e2e/backend.py): the line's model, meshes, records and waves as PAC's routes
// give them, the waves played from their frames. Answered here: a watch to stop (the stand-in's
// run ends too soon), and a soil drawing's model (a soil line's mesh takes minutes to make).

/** The drawing begun blank, a slow cavity in its ground (a run a shot), and its line made by
 * PAC's job. */
async function makeLine(request: APIRequestContext, name: string) {
  const begun = await request.post(`${API_URL}/modeling/drawings`, { data: { name, start: null } });
  expect(begun.status(), await begun.text()).toBe(201);
  const drawing = await begun.json();
  drawing.shapes.regions.unshift({
    kind: "circle",
    name: "cavity",
    center_m: [23, 5],
    radius_m: 3,
    material: { kind: "elastic", shear_velocity_m_per_s: 120, compressional_velocity_m_per_s: 300, density_kg_per_m3: 1_700 },
  });
  const posted = await request.post(`${API_URL}/modeling/drawings/${name}/run`, { data: { ...drawing, workers: 1 } });
  expect(posted.status(), await posted.text()).toBe(202);
  let job = await posted.json();
  for (const deadline = Date.now() + 90_000; job.state === "running"; ) {
    expect(Date.now(), "the line made in time").toBeLessThan(deadline);
    await new Promise((resolve) => setTimeout(resolve, 250));
    job = await (await request.get(`${API_URL}/jobs/${job.id}`)).json();
  }
  expect(job.state, job.error ?? "").toBe("succeeded");
}

/** Where a fraction (fx across, fz down) of the fitted section lies on the page: the plot's
 * margins as SectionPlot's (62 px left, 40 top, 104 right, 46 bottom). */
async function at(section: Locator, fx: number, fz: number) {
  const box = (await section.boundingBox())!;
  return { x: box.x + 62 + fx * (box.width - 166), y: box.y + 40 + fz * (box.height - 86) };
}

const view = (page: Page, name: string) =>
  page.getByRole("navigation", { name: "Views" }).getByRole("button", { name, exact: true });
// The colour bar's label, turned beside it.
const barLabel = (page: Page) => page.locator(".section .colour-bar text.axis");

test("no line made yet: said, with the way to the Draw page", async ({ page }) => {
  await page.goto("/modeling/visualization");
  await expect(page.getByText("No line made yet")).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("visualization-none.png") });
  await page.getByRole("link", { name: "Draw page" }).click();
  await expect(page).toHaveURL(/\/modeling$/);
});

test("a soil drawing's soils: each soil region its colour, the first on top, the water table over", async ({ page }) => {
  const [startM, endM, depthM] = [-2, 28, 12];
  const grey = await page.evaluate(() => {
    const canvas = document.createElement("canvas");
    [canvas.width, canvas.height] = [61, 24];
    const context = canvas.getContext("2d")!;
    context.fillStyle = "#808080";
    context.fillRect(0, 0, 61, 24);
    return canvas.toDataURL();
  });
  const picture = { png: grey, start_m: startM - 0.25, end_m: endM + 0.25, depth_m: depthM };
  const soil = (type: string) => ({ kind: "soil", soil: type, coordination_number: 9, non_slipping_fraction: 1 });
  const circle = ([xM, depthM]: [number, number], radiusM: number) =>
    Array.from({ length: 24 }, (_, i) => [
      xM + radiusM * Math.cos((2 * Math.PI * i) / 24),
      depthM + radiusM * Math.sin((2 * Math.PI * i) / 24),
    ]);
  const elastic = { kind: "elastic", shear_velocity_m_per_s: 400, compressional_velocity_m_per_s: 800, density_kg_per_m3: 2_000 };
  await page.route("**/profiles", (route) => route.fulfill({ json: [{ name: "soils", records: "synthetic" }] }));
  await page.route("**/modeling/lines/soils/model", (route) =>
    route.fulfill({
      json: {
        shapes: {
          span_m: [startM, endM],
          depth_m: depthM,
          cell_m: [0.5, 0.5],
          background: null,
          regions: [
            { kind: "circle", name: "lens", material: soil("clay"), center_m: [13, 6], radius_m: 2.5 },
            { kind: "circle", name: "boulder", material: elastic, center_m: [22, 3], radius_m: 1.2 },
            { kind: "layer", name: "sand", material: soil("sand"), points_m: [[startM, 4], [endM, 5]], smooth: false },
            { kind: "layer", name: "ground", material: elastic, points_m: [[startM, depthM]], smooth: false },
          ],
          surface: { points_m: [[startM, 0.5], [endM, 1]], smooth: false },
          water_table: { points_m: [[startM, 3]], smooth: false },
        },
        curves_m: [circle([13, 6], 2.5), circle([22, 3], 1.2), [[startM, 4], [endM, 5]], [[startM, depthM], [endM, depthM]]],
        surface_curve_m: [[startM, 0.5], [endM, 1]],
        water_table_curve_m: [[startM, 3], [endM, 3]],
        shear_velocity_picture: { ...picture, min_shear_velocity_m_per_s: 120, max_shear_velocity_m_per_s: 400 },
        compressional_velocity_picture: { ...picture, min_compressional_velocity_m_per_s: 300, max_compressional_velocity_m_per_s: 800 },
        density_picture: { ...picture, min_density_kg_per_m3: 1_700, max_density_kg_per_m3: 2_000 },
        receiver_positions_m: [2, 14, 26],
        receiver_depths_m: [0, 0, 0],
        shot_positions_m: [0],
        shot_depths_m: [0],
        shot_records: ["1.mseed"],
      },
    }),
  );
  await page.goto("/modeling/visualization?shown=soils");
  const shown = page.getByRole("group", { name: "Shown" });
  await expect(shown.getByRole("button")).toHaveText(["Vs", "Vp", "Density", "Soils"]);
  await expect(shown.getByRole("button", { name: "Soils" })).toHaveAttribute("aria-pressed", "true");
  // The last region painted first: the ground's Vs in greys, the sand, the boulder's greys over
  // it, the lens's clay on top.
  const fills = page.locator(".section .soils polygon[fill]");
  await expect(fills).toHaveCount(4);
  expect(await fills.evaluateAll((polygons) => polygons.map((polygon) => polygon.getAttribute("fill")))).toEqual([
    "url(#modeling-greys)",
    "#F2D57E",
    "url(#modeling-greys)",
    "#8B5A2B",
  ]);
  await expect(page.locator(".section .colour-bar")).toHaveCount(0);
  await expect(page.getByLabel("Soils", { exact: true })).toHaveText(/Clay.*Sand.*Water table/);
  await page.locator(".made-line-card").screenshot({ path: test.info().outputPath("model-soils.png") });
});

test("a line made, its model, meshes and records; a shot's waves watched and played; a watch stopped", async ({
  page,
  request,
}) => {
  await makeLine(request, "made");
  await page.goto("/modeling/visualization");
  await expect(page.getByRole("combobox", { name: "Line" })).toHaveValue("made");

  // Its model: Vs first, then Vp and the densities; the regions, the receivers and the shots.
  const section = page.getByRole("application", { name: "The made line's model" });
  await expect(section).toBeVisible();
  await expect(page.locator(".section image.picture")).toHaveCount(1);
  await expect(page.locator(".section .receiver")).toHaveCount(24);
  await expect(page.locator(".section .shot")).toHaveCount(2);
  await expect(page.locator(".section .curve:not(.surface-curve):not(.water-table)")).toHaveCount(2);
  const shown = page.getByRole("group", { name: "Shown" });
  await expect(shown.getByRole("button")).toHaveText(["Vs", "Vp", "Density"]);
  await expect(barLabel(page)).toHaveText("Vs (m/s)");
  // The cavity's middle: x 23 m of the section's -18.6 to 64.6, 5 m down of its 23.
  const cavity = await at(section, (23 + 18.6) / 83.2, 5 / 23);
  await page.mouse.move(cavity.x, cavity.y);
  await expect(page.locator(".section .readout")).toContainText("cavity, Vs 120 m/s");
  await page.screenshot({ path: test.info().outputPath("model-vs.png") });
  await shown.getByRole("button", { name: "Vp" }).click();
  await expect(barLabel(page)).toHaveText("Vp (m/s)");
  await expect(page).toHaveURL(/shown=compressional_velocity/);
  await shown.getByRole("button", { name: "Density" }).click();
  await expect(barLabel(page)).toHaveText("Density (kg/m³)");
  await page.locator(".made-line-card").screenshot({ path: test.info().outputPath("model-density.png") });
  // Reloaded, the same view.
  await page.reload();
  await expect(barLabel(page)).toHaveText("Density (kg/m³)");

  // Its runs' meshes, a shot each: their pictures, and Gmsh's files to download.
  await view(page, "Meshes").click();
  await expect(page.getByRole("heading", { name: "Shot 1", exact: true })).toBeVisible();
  const meshes = page.locator("img.mesh");
  await expect(meshes).toHaveCount(2);
  await expect.poll(() => meshes.first().evaluate((image: HTMLImageElement) => image.naturalWidth)).toBeGreaterThan(100);
  const [file] = await Promise.all([page.waitForEvent("download"), page.getByRole("link", { name: "Download shot1.msh" }).click()]);
  expect(file.suggestedFilename()).toBe("shot1.msh");
  await page.screenshot({ path: test.info().outputPath("meshes.png"), fullPage: true });

  // Its records, as a profile's.
  await view(page, "Shots").click();
  await expect(page.getByRole("combobox", { name: "Record" })).toHaveValue("1.mseed");
  await expect(page.locator(".viz-card canvas").first()).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("shots.png"), fullPage: true });

  // A shot's waves: none watched yet; Watch runs them, then they play from their frames, the
  // first fetched first, the others in order, each once.
  const frames: number[] = [];
  page.on("request", (asked) => {
    const frame = /\/modeling\/lines\/made\/wavefields\/1\.mseed\/frames\/(\d+)$/.exec(asked.url());
    if (frame) frames.push(Number(frame[1]));
  });
  await view(page, "Waves").click();
  const shot = page.getByRole("combobox", { name: "Shot" });
  await expect(shot.locator("option")).toHaveText(["1.mseed", "2.mseed"]);
  await expect(page.getByText("1.mseed's waves are not watched yet")).toBeVisible();
  await page.getByRole("button", { name: "Watch", exact: true }).click();
  await expect(page.locator(".run-bar")).toContainText(/Done in/, { timeout: 30_000 });
  await expect(shot.locator("option")).toHaveText(["1.mseed · watched", "2.mseed"]);
  const axes = await (await request.get(`${API_URL}/modeling/lines/made/wavefields/1.mseed`)).json();
  const canvas = page.locator("canvas.waves-frame");
  await expect(canvas).toBeVisible();
  await expect.poll(() => frames.length, { timeout: 30_000 }).toBe(axes.frame_count);
  expect(frames).toEqual(axes.times_s.map((_: number, i: number) => i));
  await expect(page.getByText(/frames fetched/)).toHaveCount(0);

  // The slider moves the frame, the record's time line with it.
  const painted = () => canvas.evaluate((element: HTMLCanvasElement) => element.toDataURL());
  const timeLine = page.locator(".viz-gather-time");
  const lineAt = () => timeLine.evaluate((element: HTMLElement) => parseFloat(element.style.top));
  await expect(timeLine).toHaveCount(1);
  let [shownFrame, lineTop] = [await painted(), await lineAt()];
  const time = page.getByRole("slider", { name: "Time" });
  const middle = Math.floor(axes.frame_count / 2);
  await time.fill(String(middle));
  await expect(page.locator(".waves-time b")).toHaveText(`${axes.times_s[middle].toFixed(3)} s`);
  await expect.poll(painted).not.toBe(shownFrame);
  await expect.poll(lineAt).toBeGreaterThan(lineTop);
  await page.screenshot({ path: test.info().outputPath("waves.png") });
  lineTop = await lineAt();

  // Played to its end, the time line moving with it; Ctrl and the wheel scale the motion; the
  // horizontal motion (the stand-in's still).
  await page.getByRole("button", { name: "Play", exact: true }).click();
  await expect(page.getByRole("button", { name: "Pause", exact: true })).toBeVisible();
  await expect.poll(lineAt).toBeGreaterThan(lineTop);
  await page.screenshot({ path: test.info().outputPath("waves-playing.png") });
  await expect(page.getByRole("button", { name: "Play", exact: true })).toBeVisible({ timeout: 15_000 });
  await expect(time).toHaveValue(String(axes.frame_count - 1));
  await time.fill(String(middle));
  await expect.poll(painted).not.toBe(shownFrame);
  shownFrame = await painted();
  const waves = (await page.getByRole("application", { name: "1.mseed's waves" }).boundingBox())!;
  await page.mouse.move(waves.x + waves.width / 2, waves.y + waves.height / 2);
  await page.keyboard.down("Control");
  await page.mouse.wheel(0, -400);
  await page.keyboard.up("Control");
  await expect(page.locator(".waves-controls").getByRole("button", { name: "Reset scale" })).toBeVisible();
  await expect.poll(painted).not.toBe(shownFrame);
  shownFrame = await painted();
  await page.getByRole("group", { name: "Component" }).getByRole("button", { name: "Horizontal" }).click();
  await expect.poll(painted).not.toBe(shownFrame);
  await expect(barLabel(page)).toHaveText("Horizontal motion (right +)");
  expect(frames).toHaveLength(axes.frame_count);
  await page.getByRole("group", { name: "Component" }).getByRole("button", { name: "Vertical" }).click();
  await page.locator(".made-line-card").screenshot({ path: test.info().outputPath("waves-panel.png") });

  // The other shot watched by a job answered here, running until stopped: its progress not
  // measured, its stop keeping the waves watched before.
  let state: "running" | "stopping" | "stopped" = "running";
  const job = () => ({
    id: "e2e-watch",
    kind: "wavefield",
    target: "made/2.mseed",
    state: state === "stopped" ? "stopped" : "running",
    stopping: state === "stopping",
    completed: 0,
    total: 0,
    elapsed_s: state === "stopped" ? 2.5 : null,
    error: null,
    errors: [],
  });
  await page.route("**/modeling/lines/made/wavefields/2.mseed", (route) =>
    route.request().method() === "POST" ? route.fulfill({ status: 202, json: job() }) : route.fallback(),
  );
  await page.route("**/jobs/e2e-watch", (route) => route.fulfill({ json: job() }));
  await page.route("**/jobs/e2e-watch/stop", (route) => {
    state = "stopping";
    setTimeout(() => (state = "stopped"), 1_500);
    return route.fulfill({ json: job() });
  });
  await shot.selectOption("2.mseed");
  await expect(page.getByText("2.mseed's waves are not watched yet")).toBeVisible();
  await page.getByRole("button", { name: "Watch", exact: true }).click();
  await expect(page.getByLabel("Progress, not measured")).toBeVisible();
  await expect(page.locator(".run-bar")).toContainText("Watching 2.mseed: SPECFEM2D's run reports no progress");
  await page.screenshot({ path: test.info().outputPath("watching.png"), animations: "disabled" });
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await expect(page.locator(".run-bar")).toContainText("Stopped: the waves as they were before", { timeout: 10_000 });
  await expect(page.getByRole("button", { name: "Watch again", exact: true })).toBeEnabled();
  await expect(shot.locator("option")).toHaveText(["1.mseed · watched", "2.mseed"]);
});
