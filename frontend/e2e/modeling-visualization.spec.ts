import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { type APIRequestContext, expect, type Locator, type Page, test } from "@playwright/test";
import { API_URL, DATA, PAC } from "../playwright.config";
import { expectColourBarsAbove, expectCursors, expectPlotHeads, expectStillUnderPointer, expectTools, pointerDrag, TOOLS } from "./plotTools";

// Modeling's Visualization. Profiles modeled with their waves, and a shot's run modeled again for its
// waves, by PAC's own jobs, or a profile modeled by code (e2e/by_code.py), SPECFEM2D's runs stood in for
// (e2e/backend.py): the profile's model, meshes, records and waves as PAC's routes give them, the
// waves played from their frames.
// Answered here: a rerun to stop (the stand-in's run ends too soon).

// A drawing as PAC's routes give it: its interfaces, its layers (the half-space last) and the
// shapes over them, the top one first.
type Drawing = { span_m: [number, number]; interfaces: object[]; layers: object[]; shapes: object[]; [part: string]: unknown };
/** The drawing begun blank (one layer, the half-space, over 0 to 100 m and 25 m down), `drawn`
 * into, its profile placed (24 receivers 2 m apart from x 26 m, an end shot a spacing past each end;
 * its edges `edges` where given, else the new profile's C-PML) and modeled by PAC's job. */
async function modelProfile(request: APIRequestContext, name: string, drawn: (drawing: Drawing) => void, edges?: "stacey" | "none") {
  const begun = await request.post(`${API_URL}/modeling/drawings`, { data: { name, start: null } });
  expect(begun.status(), await begun.text()).toBe(201);
  const drawing = await begun.json();
  drawn(drawing.drawing);
  drawing.profile.receivers = { positions_m: Array.from({ length: 24 }, (_, i) => 26 + 2 * i), spacing_m: 2 };
  drawing.profile.shots = { ...drawing.profile.shots, positions_m: null, end_spacing_count: 1 };
  if (edges) drawing.profile.specfem2d.absorbing_boundary = edges;
  const posted = await request.post(`${API_URL}/jobs/modeling`, { data: { name, ...drawing, workers: 1 } });
  expect(posted.status(), await posted.text()).toBe(202);
  let job = await posted.json();
  // Queued behind the job that runs (PAC runs one at a time), then running.
  for (const deadline = Date.now() + 90_000; job.state === "queued" || job.state === "running"; ) {
    expect(Date.now(), "the profile modeled in time").toBeLessThan(deadline);
    await new Promise((resolve) => setTimeout(resolve, 250));
    job = await (await request.get(`${API_URL}/jobs/${job.id}`)).json();
  }
  expect(job.state, job.error ?? "").toBe("succeeded");
}

/** Profile `name` modeled by code (e2e/by_code.py): the blank drawing's ground, its profile placed as
 * modelProfile places it, each shot's run spun about it (sigpipe's axisymmetric runs, which the
 * Drawing page does not model). */
function modelByCode(name: string) {
  const script = new URL("by_code.py", import.meta.url).pathname;
  execFileSync("uv", ["run", "--no-sync", "--project", PAC, "python", script, `${DATA}/modeling`, name], { stdio: "inherit" });
}

/** Where a fraction (fx across, fz down) of the fitted section lies on the page: on its plot's
 * frame, the page scrolled to bring it into the window where it lies outside (under the profile's
 * card, a section's lower part may). */
async function at(section: Locator, fx: number, fz: number) {
  const frameOf = section.locator(".plot-frame");
  await frameOf.evaluate((frame, down) => {
    const box = frame.getBoundingClientRect();
    const y = box.top + down * box.height;
    if (y < 0 || y > window.innerHeight) window.scrollBy(0, y - window.innerHeight / 2);
  }, fz);
  const frame = (await frameOf.boundingBox())!;
  return { x: frame.x + fx * frame.width, y: frame.y + fz * frame.height };
}

/** Where a point of a run's mesh (x along the profile and depth, m) lies on its plot (Meshes), as
 * fractions across and down its frame: the mesh (`drawn`: its answer) with a fiftieth of its width
 * to spare past its sides and of its depth under its bottom (sectionView's paddedFrameM). */
function onMesh(drawn: { span_m: number[]; depth_m: number }, xM: number, depthM: number): [number, number] {
  const [startM, endM] = drawn.span_m;
  const padM = 0.02 * (endM - startM);
  return [(xM - (startM - padM)) / (endM - startM + 2 * padM), depthM / (drawn.depth_m * 1.02)];
}

/** A polyline's points (px, in its svg). */
async function pointsOf(polyline: Locator): Promise<number[][]> {
  return (await polyline.getAttribute("points"))!.split(" ").map((pair) => pair.split(",").map(Number));
}

/** That a run's mesh plot (`mesh`, `drawn` its answer) frames your model solid where it lies, as
 * the Drawing page frames it, and outlines the mesh dashed within the plot's frame, clear of it. */
async function expectFramed(mesh: Locator, drawn: { span_m: number[]; depth_m: number; ground_span_m: number[]; ground_depth_m: number }) {
  const sizes = (rect: Locator) =>
    rect.evaluate((element) => ["x", "y", "width", "height"].map((name) => Number(element.getAttribute(name))));
  // The plot's frame drawn half a pixel in.
  const [plotX, plotY, plotWidth, plotHeight] = (await sizes(mesh.locator(".plot-frame"))).map((value, i) => value + [-0.5, -0.5, 1, 1][i]);
  const [frameX, frameY, frameWidth, frameHeight] = await sizes(mesh.locator("rect.frame"));
  const [[left, top], [right, bottom]] = [
    onMesh(drawn, drawn.ground_span_m[0], 0),
    onMesh(drawn, drawn.ground_span_m[1], drawn.ground_depth_m),
  ];
  const shown = [frameX, frameY, frameX + frameWidth, frameY + frameHeight];
  const expected = [plotX + left * plotWidth, plotY + top * plotHeight, plotX + right * plotWidth, plotY + bottom * plotHeight];
  shown.forEach((value, i) => expect(Math.abs(value - expected[i])).toBeLessThan(0.5));
  await expect(mesh.locator(".domain .outline")).toHaveCount(2); // on its halo
  for (const [x, y] of await pointsOf(mesh.locator(".domain .outline").last())) {
    expect(x).toBeGreaterThan(plotX + 2);
    expect(x).toBeLessThan(plotX + plotWidth - 2);
    expect(y).toBeLessThan(plotY + plotHeight - 2);
  }
}

/** Where the shot at `shotM` (m) stands on the profile from above (`profile`, its canvas), within it:
 * profileSpan's 1.5 % around the profiles' shots at 24 and 74 m (23.25 to 74.75 m), the lanes from 84 px
 * to 16 px before its right end, the shots' row 28 px down. Hovered or clicked through the profile's
 * locator, which brings it into the window and finds it there. */
async function starOn(profile: Locator, shotM: number) {
  const { width } = (await profile.boundingBox())!;
  return { x: 84 + ((shotM - 23.25) / (74.75 - 23.25)) * (width - 100), y: 28 };
}

/** The fraction of a gather's plot (inside PAC's margins: 84 px left, 16 right, 26 top, 46 bottom)
 * that holds ink. */
const inked = (canvas: Locator) =>
  canvas.evaluate((element: HTMLCanvasElement) => {
    const context = element.getContext("2d")!;
    const ratio = window.devicePixelRatio || 1;
    const [x0, y0] = [Math.ceil(88 * ratio), Math.ceil(30 * ratio)];
    const [x1, y1] = [element.width - Math.ceil(20 * ratio), element.height - Math.ceil(50 * ratio)];
    const pixels = context.getImageData(x0, y0, x1 - x0, y1 - y0).data;
    let held = 0;
    for (let i = 3; i < pixels.length; i += 4) if (pixels[i] > 0) held++;
    return held / ((x1 - x0) * (y1 - y0));
  });

const view = (page: Page, name: string) =>
  page.getByRole("tablist", { name: "Views" }).getByRole("tab", { name, exact: true });
// The colour bar's title, left of its values.
const barLabel = (page: Page) => page.locator(".section .colour-bar text.axis");

test("no profile modeled yet: said, with the way to the Drawing page", async ({ page }) => {
  await page.goto("/modeling/visualization");
  await expect(page.getByText("No profile modeled yet")).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("visualization-none.png") });
  await page.getByRole("link", { name: "Drawing page" }).click();
  await expect(page).toHaveURL(/\/modeling\/drawing$/);
});

test("a soil drawing's soils: each region filled to its interfaces, the first on top, in sigpipe's colours", async ({
  page,
  request,
}) => {
  // A sand layer over the blank drawing's ground, a clay lens in it and a stiff boulder resting on
  // the ground, under a sloping surface; the water table sloping down through the boulder and,
  // past 67 m, under the sand.
  const soil = (type: string) => ({ kind: "soil", soil: type, coordination_number: 9, non_slipping_fraction: 1 });
  const elastic = { kind: "elastic", shear_velocity_m_per_s: 600, compressional_velocity_m_per_s: 1_200, density_kg_per_m3: 2_100 };
  await modelProfile(request, "soils", (drawing) => {
    const [startM, endM] = drawing.span_m;
    drawing.interfaces.push({ points_m: [[startM, 5], [endM, 8]], smooth: false });
    drawing.layers.unshift({ name: "sand", material: soil("sand") });
    drawing.shapes.push(
      { kind: "circle", name: "lens", center_m: [40, 3.5], radius_m: 2, material: soil("clay") },
      { kind: "circle", name: "boulder", center_m: [60, 7], radius_m: 1.8, material: elastic },
    );
    drawing.surface = { points_m: [[startM, 0.5], [endM, 1.5]], smooth: false };
    drawing.water_table = { points_m: [[startM, 3], [endM, 9]], smooth: true };
  });
  const model = await (await request.get(`${API_URL}/modeling/profiles/soils/model`)).json();
  expect(model.soil_names).toEqual({ sand: "sand", lens: "clay" });
  await page.goto("/modeling/visualization?profile=soils&shown=soils");
  const shown = page.getByRole("group", { name: "Shown" });
  await expect(shown.getByRole("button")).toHaveText(["Vs", "Vp", "Density", "Soils"]);
  await expect(shown.getByRole("button", { name: "Soils" })).toHaveAttribute("aria-pressed", "true");
  // Each layer painted from its top, then the shapes, the last first: the sand, the ground's Vs in
  // greys under it, the boulder's Vs in greys over them, the lens's clay on top; the soils in
  // sigpipe's colours, as the profile's model gives them.
  const fills = page.locator(".section .parts polygon[fill]");
  await expect(fills).toHaveCount(4);
  const grey = expect.stringMatching(/^rgb\((\d+) \1 \1\)$/);
  expect(await fills.evaluateAll((polygons) => polygons.map((polygon) => polygon.getAttribute("fill")))).toEqual([
    model.soil_colors.sand,
    grey,
    grey,
    model.soil_colors.clay,
  ]);
  await expect(page.locator(".section .colour-bar")).toHaveCount(0);
  // The water table solid in the soils, dashed where it lies under them: through the boulder and
  // past the sand's base.
  await expect(page.locator(".section .interface.water-table")).toHaveCount(4);
  await expect(page.locator(".section .interface.water-table.dry")).toHaveCount(2);
  await expect(page.locator(".section .interface.water-table.dry .ink").first()).toHaveCSS("stroke-dasharray", "8px, 5px");
  await expect(page.locator(".section .interface.water-table:not(.dry) .ink").first()).toHaveCSS("stroke-dasharray", "none");
  await expect(page.locator(".section .plot-legend")).toHaveText(/Clay.*Sand.*Water table.*Water table under the soils/);
  await page.locator(".modeled-profile-card").screenshot({ path: test.info().outputPath("model-soils.png") });
});

/** A column of `layers` (each its thickness in m, Vs, Vp in m/s and density in kg/m³; the half-space
 * last) at elevation 0, as sigpipe writes one. */
const column = (layers: [number, number, number, number][]) => ({
  kind: "column",
  thicknesses_m: layers.map((layer) => layer[0]),
  shear_velocities_m_per_s: layers.map((layer) => layer[1]),
  compressional_velocities_m_per_s: layers.map((layer) => layer[2]),
  densities_kg_per_m3: layers.map((layer) => layer[3]),
  shear_velocity_stds_m_per_s: null,
  position: { x_m: 0, y_m: 0, z_m: 0 },
});

test("the receivers stand above the whole section's top, and stay in the plot's box once zoomed into the ground and moved", async ({
  page,
  request,
}) => {
  await modelProfile(request, "zoomed", () => {});
  await page.goto("/modeling/visualization?profile=zoomed");
  const section = page.getByRole("application", { name: "The profile's model" });
  await expect(page.locator(".section .receiver")).toHaveCount(24);
  // What the page shows at a receiver's ▽ (its middle, on the page): the receiver itself where it
  // is drawn.
  const atReceiver = (i: number) =>
    page.evaluate((index) => {
      const box = document.querySelectorAll(".section .receiver")[index].getBoundingClientRect();
      return document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2)?.getAttribute("class") ?? null;
    }, i);
  // Whole: the ▽ over the section's top, above the plot's frame.
  expect(await atReceiver(12)).toBe("receiver");

  // Zoomed into the ground, then moved down until the surface is 20 px above the plot's box.
  const head = page.locator(".modeled-profile-card .card-head");
  await head.getByRole("group", { name: "What a drag does" }).getByRole("button", { name: "Zoom", exact: true }).click();
  const [from, to] = [await at(section, 0.35, 0.3), await at(section, 0.65, 0.7)];
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(to.x, to.y, { steps: 4 });
  await page.mouse.up();
  const surfaceY = async () => Number(await page.locator(".section line.surface").getAttribute("y1"));
  const middle = await at(section, 0.5, 0.5);
  await head.getByRole("group", { name: "What a drag does" }).getByRole("button", { name: "Select", exact: true }).click();
  await pointerDrag(page, section, middle, { x: middle.x, y: middle.y + (20 - (await surfaceY())) });
  expect(await surfaceY()).toBeCloseTo(20, 0);
  // Above the box: neither the receivers nor the surface drawn there.
  expect(await atReceiver(12)).not.toBe("receiver");
  await page.locator(".modeled-profile-card").screenshot({ path: test.info().outputPath("model-zoomed.png") });
});

test("a profile over a ground not drawn: its columns pictured over its profile, its interfaces and its fault drawn", async ({
  page,
  request,
}) => {
  // A profile modeled, its ground then one a profile modeled by code holds: two columns, a fault at x 49 m
  // between them, the right one's interface 5 m down.
  await modelProfile(request, "modeled_by_code", () => {});
  const fault = {
    kind: "changing",
    ground: {
      kind: "profile",
      change: "fault",
      left: column([[3, 200, 400, 1_800], [1_000, 500, 1_000, 2_000]]),
      right: column([[5, 300, 600, 1_900], [1_000, 600, 1_200, 2_100]]),
      change_start_m: 49,
      change_end_m: 49,
      variation: null,
    },
  };
  const file = `${DATA}/modeling/modeled_by_code/records/profile.yaml`;
  writeFileSync(file, readFileSync(file, "utf8").replace(/^ground:\n(?: .*\n)*/m, `ground: ${JSON.stringify(fault)}\n`));
  // Framed by its end shots (24 and 74 m) and a twentieth of their distance past each, down half as
  // deep again past its deepest interface.
  const model = await (await request.get(`${API_URL}/modeling/profiles/modeled_by_code/model`)).json();
  expect([model.drawing, model.span_m, model.depth_m]).toEqual([null, [21.5, 76.5], 7.5]);

  await page.goto("/modeling/visualization?profile=modeled_by_code");
  const section = page.getByRole("application", { name: "The profile's model" });
  await expect(section).toBeVisible();
  await expect(page.locator(".section canvas.picture")).toHaveCount(1);
  await expect(page.locator(".section .receiver")).toHaveCount(24);
  await expect(page.locator(".section .shot")).toHaveCount(2);
  // Each side's interface and the fault's line; no soils to show.
  await expect(page.locator(".section .interface:not(.drawn-surface):not(.water-table)")).toHaveCount(3);
  // A picture read, as every plot's: no line across it (the Drawing page's section alone draws
  // the lines what is placed snaps to).
  await expect(page.locator(".section line.graticule")).toHaveCount(0);
  await expect(page.getByRole("group", { name: "Shown" }).getByRole("button")).toHaveText(["Vs", "Vp", "Density"]);
  await expect(barLabel(page)).toHaveText("Vs (m/s)");
  // Under the pointer its place and the shown property's value there, the left column's top
  // layer's; no part of a drawing named.
  const left = await at(section, (36 - 21.5) / 55, 1.5 / 7.5);
  await page.mouse.move(left.x, left.y);
  await expect(page.locator(".section .plot-readout")).toHaveText(/^Position [\d.]+ m; Elevation [-−][\d.]+ m; Vs 200 m\/s$/);
  await page.getByRole("group", { name: "Shown" }).getByRole("button", { name: "Density" }).click();
  await page.mouse.move(left.x, left.y + 1);
  await expect(page.locator(".section .plot-readout")).toHaveText(/; Density 1800 kg\/m³$/);
  await page.getByRole("group", { name: "Shown" }).getByRole("button", { name: "Vs" }).click();
  await page.locator(".modeled-profile-card").screenshot({ path: test.info().outputPath("model-columns.png") });

  // The plot's tools in the card's head, as Processing's: the zoom draws a box the plot then shows,
  // the way back beside them while zoomed; the hand then moves the view.
  const middle = await at(section, 0.5, 0.5);
  const placeAtMiddle = async () => {
    await page.mouse.move(middle.x, middle.y);
    return Number(/^Position ([\d.]+) m/.exec((await page.locator(".section .plot-readout").textContent())!)![1]);
  };
  const whole = await placeAtMiddle();
  const head = page.locator(".modeled-profile-card .card-head");
  // The pointer chosen at first, as on every plot; each tool's cursor PAC's.
  await expectTools(head.getByRole("group", { name: "What a drag does" }), TOOLS, "Select");
  await expectCursors(page, head.getByRole("group", { name: "What a drag does" }), section);
  await head.getByRole("group", { name: "What a drag does" }).getByRole("button", { name: "Zoom", exact: true }).click();
  const [from, to] = [await at(section, 0.25, 0.25), await at(section, 0.5, 0.75)];
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move(to.x, to.y, { steps: 4 });
  await expect(page.locator(".section .zoom-box")).toHaveCount(1);
  await page.mouse.up();
  await expect(page.locator(".section .zoom-box")).toHaveCount(0);
  // The box's middle (3/8 of the way: 42.1 m along) now the plot's: the section no longer whole, its
  // way back in the head.
  expect(await placeAtMiddle()).toBeCloseTo(21.5 + 0.375 * 55, 0);
  await expect(head.getByRole("button", { name: "Reset zoom" })).toBeVisible();
  await expect(page.locator(".section .plot-foot").getByRole("button", { name: "Reset zoom" })).toHaveCount(0);
  await head.getByRole("group", { name: "What a drag does" }).getByRole("button", { name: "Select", exact: true }).click();
  await pointerDrag(page, section, middle, { x: middle.x - 80, y: middle.y });
  expect(await placeAtMiddle()).toBeGreaterThan(21.5 + 0.375 * 55 + 1);
  await head.getByRole("button", { name: "Reset zoom" }).click();
  await expect(head.getByRole("button", { name: "Reset zoom" })).toHaveCount(0);
  expect(await placeAtMiddle()).toBeCloseTo(whole, 1);

  // The true scale's switch first among the tools, the vertical exaggeration as shown in it; pressed,
  // a metre down is drawn as long as a metre across.
  const scale = head.getByRole("button", { name: /^True scale/ });
  await expect(head.locator(".box-tools > :first-child")).toHaveClass(/scale-switch/);
  await expect(scale).toHaveText(/^True scale [\d.]+×$/);
  await expect(scale).not.toHaveText("True scale 1×");
  await scale.click();
  await expect(scale).toHaveAttribute("aria-pressed", "true");
  await expect(scale).toHaveText("True scale 1×");
  await scale.click();
  await expect(scale).toHaveAttribute("aria-pressed", "false");
});

test("a profile modeled by code, spun about its shots on a ground the same all along: one run models every shot, its mesh laid at the first along the profile, either side of it, every shot on it, your model framed on its deeper domain", async ({
  page,
  request,
}) => {
  // The blank drawing's half-space alone, the same all along, each shot's run spun about it by
  // code: one run models both shots (24 and 74 m). Named to come after the other profiles, the page's
  // first.
  modelByCode("uniform");
  await page.goto("/modeling/visualization?profile=uniform");
  await view(page, "Meshes").click();
  const card = page.locator(".modeled-profile-card");
  await expect(card.locator(".viz-unit-title strong")).toHaveText("Every shot");
  await expect(card.getByRole("button", { name: "Next" })).toBeDisabled(); // no other run
  // Every shot the run models selected on the profile from above, in its own card over the mesh's.
  const profile = page.locator(".card.viz-stage").getByRole("application", { name: "The profile from above" });
  for (const shotM of [24, 74]) {
    await profile.hover({ position: await starOn(profile, shotM) });
    await expect(page.locator(".card.viz-stage .hover-tooltip")).toContainText("shown under the profile");
  }
  const drawn = await (await request.get(`${API_URL}/modeling/profiles/uniform/meshes/all_shots/drawn`)).json();
  expect(drawn.folded).toBe(true);
  // Laid along the profile at the first shot, each shot where it stands, the first ringed (the source
  // SPECFEM2D ran), the profile's receivers as on the Model tab; said so.
  expect(drawn.shot_positions_m.map(([xM]: number[]) => xM)).toEqual([24, 74]);
  const mesh = card.getByRole("application", { name: "Every shot: its run's mesh" });
  await expect(mesh.locator(".shot")).toHaveCount(2);
  await expect(mesh.locator(".shot.chosen")).toHaveCount(1);
  await expect(mesh.locator(".receiver")).toHaveCount(24);
  // The domain the run computes, spun about the first shot and drawn either side of it, which
  // holds every shot and goes deeper than your model (the drawing's, 0 to 100 m and 25 m down),
  // drawn as the Drawing page draws a shot's domain: your model's frame solid, the mesh's outer
  // edge dashed, its C-PML hatched, the ground past your model faded, each named in the legend
  // beside a piece of it drawn alike; why, said.
  const [startM, endM] = drawn.span_m;
  expect([Math.abs((startM + endM) / 2 - 24) < 0.001, startM < 0, endM > 74, drawn.depth_m > 25]).toEqual([true, true, true, true]);
  expect([drawn.ground_span_m, drawn.ground_depth_m]).toEqual([[0, 100], 25]);
  await expectFramed(mesh, drawn);
  await expect(mesh.locator(".domain .band")).toHaveCount(1);
  await expect(mesh.locator(".domain .band")).toHaveCSS("fill", /url\("?#modeling-c-pml"?\)/);
  await expect(card.locator(".domain-mark .band")).toHaveCSS("fill", /url\("?#modeling-c-pml"?\)/);
  await expect(mesh.locator("pattern#modeling-c-pml line")).toBeAttached();
  await expect(mesh.locator(".domain .absorbing-edges")).toHaveCount(0);
  await expect(mesh.locator(".past-model .mesh-elements path").first()).toBeAttached();
  await expect(card.locator(".plot-legend > span:has(.domain-mark)")).toHaveText([
    "Mesh outer edge",
    "C-PML absorbing layers",
    "Ground beyond the model",
  ]);
  // One short info box under it.
  await expect(card.locator(".callout.info")).toHaveText(
    "The solid frame is your model. The mesh goes past it so the longest waves fit, and C-PML layers absorb waves. Your model is the same all along the profile, so one run models these 2 shots. The mesh is drawn at the first shot (ringed).",
  );
  // Read along the profile, as the Model tab's.
  const middle = await at(mesh, ...onMesh(drawn, 49, 10));
  await page.mouse.move(middle.x, middle.y);
  await expect(card.locator(".plot-readout")).toContainText(/^Position 4\d/);
  await expect(mesh.getByText("Position (m)", { exact: true })).toHaveCount(1);
  await page.screenshot({ path: test.info().outputPath("mesh-shared.png"), fullPage: true });
});

test("a profile modeled under Stacey's condition: each run's mesh its absorbing edges marked as the Drawing page marks a shot's domain's, no grey layer, each named", async ({
  page,
  request,
}) => {
  await modelProfile(request, "stacey", () => {}, "stacey");
  await page.goto("/modeling/visualization?profile=stacey&tab=meshes");
  const card = page.locator(".modeled-profile-card");
  const mesh = card.getByRole("application", { name: /: its run's mesh$/ });
  await expect(mesh.locator(".mesh-elements path").first()).toBeAttached();
  // The first shot's run's mesh, each shot's run as the profile lists them.
  const runs = await (await request.get(`${API_URL}/modeling/profiles/stacey/meshes`)).json();
  const drawn = await (await request.get(`${API_URL}/modeling/profiles/stacey/meshes/${runs["1.mseed"]}/drawn`)).json();
  expect(drawn.absorbing_boundary).toBe("stacey");
  await expectFramed(mesh, drawn);
  await expect(mesh.locator(".domain .band")).toHaveCount(0);
  // The edges it absorbs on, joined end to end: one line from its surface down its left side,
  // along its bottom and up its right side, the outline's.
  const edges = mesh.locator(".domain .absorbing-edges");
  await expect(edges).toHaveCount(1);
  const [absorbing, outline] = [await pointsOf(edges), await pointsOf(mesh.locator(".domain .outline").last())];
  const reach = (points: number[][]) => [
    Math.min(...points.map(([x]) => x)),
    Math.max(...points.map(([x]) => x)),
    Math.max(...points.map(([, y]) => y)),
  ];
  expect(reach(absorbing)).toEqual(reach(outline));
  await expect(card.locator(".plot-legend > span:has(.domain-mark)")).toHaveText([
    "Mesh outer edge",
    "Stacey absorbing edges",
    "Ground beyond the model",
  ]);
  await expect(card.locator(".callout.info")).toHaveText(
    /^The solid frame is your model\. The mesh goes past it so the longest waves fit, and Stacey edges absorb waves\./,
  );
  await card.screenshot({ path: test.info().outputPath("mesh-stacey.png") });
});

test("a profile modeled, its model, meshes, records and waves played; a profile modeled before its waves, a shot rerun, a rerun stopped", async ({
  page,
  request,
}) => {
  // A slow cavity in the blank drawing's ground, under the middle of the profile (a run a shot).
  await modelProfile(request, "modeled", (drawing) =>
    drawing.shapes.push({
      kind: "circle",
      name: "cavity",
      center_m: [49, 5],
      radius_m: 3,
      material: { kind: "elastic", shear_velocity_m_per_s: 120, compressional_velocity_m_per_s: 300, density_kg_per_m3: 1_700 },
    }),
  );
  await page.goto("/modeling/visualization");
  await expect(page.getByRole("combobox", { name: "Profile" })).toHaveValue("modeled");

  // Its model: Vs first, then Vp and the densities; the cavity's outline, the receivers and the shots.
  const section = page.getByRole("application", { name: "The profile's model" });
  await expect(section).toBeVisible();
  await expect(page.locator(".section canvas.picture")).toHaveCount(1);
  await expect(page.locator(".section .receiver")).toHaveCount(24);
  await expect(page.locator(".section .shot")).toHaveCount(2);
  await expect(page.locator(".section .interface:not(.drawn-surface):not(.water-table)")).toHaveCount(1);
  const shown = page.getByRole("group", { name: "Shown" });
  await expect(shown.getByRole("button")).toHaveText(["Vs", "Vp", "Density"]);
  // No title over it (its tab names it): its buttons alone on its head, at the right.
  await expect(page.locator(".modeled-profile-card .card-title")).toHaveCount(0);
  await expect(barLabel(page)).toHaveText("Vs (m/s)");
  // The cavity's middle: x 49 m of the section's 0 to 100, 5 m down of its 25 (found again after
  // the page scrolls).
  const cavityAt = () => at(section, 49 / 100, 5 / 25);
  let cavity = await cavityAt();
  await page.mouse.move(cavity.x, cavity.y);
  await expect(page.locator(".section .plot-readout")).toContainText("cavity; Vs 120 m/s");
  await page.screenshot({ path: test.info().outputPath("model-vs.png") });
  // Off the cavity, the half-space's.
  const halfSpace = await at(section, 20 / 100, 15 / 25);
  await page.mouse.move(halfSpace.x, halfSpace.y);
  await expect(page.locator(".section .plot-readout")).toContainText("half-space; Vs 400 m/s");
  // The value of the property shown.
  await shown.getByRole("button", { name: "Vp" }).click();
  await expect(barLabel(page)).toHaveText("Vp (m/s)");
  await expect(page).toHaveURL(/shown=compressional_velocity/);
  cavity = await cavityAt();
  await page.mouse.move(cavity.x, cavity.y);
  await expect(page.locator(".section .plot-readout")).toContainText("cavity; Vp 300 m/s");
  await shown.getByRole("button", { name: "Density" }).click();
  await expect(barLabel(page)).toHaveText("Density (kg/m³)");
  cavity = await cavityAt();
  await page.mouse.move(cavity.x, cavity.y + 1);
  await expect(page.locator(".section .plot-readout")).toContainText("cavity; Density 1700 kg/m³");
  await page.locator(".modeled-profile-card").screenshot({ path: test.info().outputPath("model-density.png") });
  await expectPlotHeads(page.locator(".modeled-profile-card"));
  // Its colour bar as every plot's: small, above the section at its right, clear of the receivers.
  await expectColourBarsAbove(page.locator(".modeled-profile-card"));
  // Nothing moves as the pointer reads it (the user's: "no movement").
  await expectStillUnderPointer(page, page.locator(".modeled-profile-card"));
  // Reloaded, the same view.
  await page.reload();
  await expect(barLabel(page)).toHaveText("Density (kg/m³)");

  // Its runs' meshes, one at a time (a run a shot here): the picked shot's run's, stepped to from
  // run to run, as the shots are stepped to: the run as it meshed the ground (its own frame, past
  // the profile and down to its absorbing layers), its elements by their Vs, the cavity's slow ones
  // read under the pointer; its C-PML hatched, its source and stations; the box's tools in the
  // plot's head. Its files stay in the profile's folder: nothing to download.
  await view(page, "Meshes").click();
  const card = page.locator(".modeled-profile-card");
  const run = card.locator(".viz-unit-title strong");
  await expect(run).toHaveText("Shot 1");
  await expect(card.getByRole("button", { name: "Next" })).toHaveAttribute("data-tip", "Next (→)\nShot 2");
  const drawn = await (await request.get(`${API_URL}/modeling/profiles/modeled/meshes/shot1/drawn`)).json();
  expect(drawn.folded).toBe(false);
  const mesh = card.getByRole("application", { name: "Shot 1: its run's mesh" });
  await expect(mesh.locator(".mesh-elements path").first()).toBeAttached();
  await expect(mesh.locator(".domain .band")).toHaveCount(1);
  await expectFramed(mesh, drawn);
  await expect(mesh.locator(".receiver")).toHaveCount(24);
  await expect(mesh.locator(".shot")).toHaveCount(1);
  await expect(card.locator(".colour-bar text.axis")).toHaveText("Vs (m/s)");
  await expect(card.locator(".plot-head").getByRole("group", { name: "What a drag does" })).toBeVisible();
  await expectPlotHeads(card);
  await expectColourBarsAbove(card);
  await expectStillUnderPointer(page, card);
  const cavityInMesh = await at(mesh, ...onMesh(drawn, 49, 5));
  await page.mouse.move(cavityInMesh.x, cavityInMesh.y);
  await expect(card.locator(".plot-readout")).toContainText("Vs 120 m/s");
  await expect(card.locator(".plot-readout")).toContainText("Position 49");
  await expect(card.getByRole("link")).toHaveCount(0);
  await page.screenshot({ path: test.info().outputPath("meshes.png"), fullPage: true });
  // The next run's by its arrow, kept in the address by its shot; the last one's again by ←, and
  // a shot's on the profile by a click on it.
  await card.getByRole("button", { name: "Next" }).click();
  await expect(run).toHaveText("Shot 2");
  await expect(card.getByRole("application", { name: "Shot 2: its run's mesh" })).toBeVisible();
  await expect(page).toHaveURL(/shot=2\.mseed/);
  await page.keyboard.press("ArrowLeft");
  await expect(run).toHaveText("Shot 1");
  await expect(card.getByRole("application", { name: "Shot 1: its run's mesh" })).toBeVisible();
  const meshesProfile = page.locator(".card.viz-stage").getByRole("application", { name: "The profile from above" });
  await meshesProfile.click({ position: await starOn(meshesProfile, 74) });
  await expect(run).toHaveText("Shot 2");
  await page.keyboard.press("ArrowLeft");
  await expect(run).toHaveText("Shot 1");

  // Its shots, as a profile's records, named as the Waves tab names them, under the profile from
  // above (its shots at 24 and 74 m, its receivers between: profileSpan's 1.5 % around), the shown
  // shot's card titled as a run's record card (where its shot stands), its plots by its name.
  await view(page, "Shots").click();
  const shotChosen = page.locator(".modeled-profile-views .viz-unit-title strong");
  await expect(shotChosen).toHaveText("1.mseed · shot at 24 m");
  const title = page.locator(".modeled-profile-views .plot-title").filter({ hasText: /^1\.mseed$/ });
  await expect(title).toBeVisible();
  await expect(page.getByText("1.mseed · its spectrum", { exact: true })).toBeVisible();
  const profile = page.getByRole("application", { name: "The profile from above" });
  await expect(profile).toBeVisible();
  await page.screenshot({ path: test.info().outputPath("shots.png"), fullPage: true });
  // The profile apart from the traces' plot under it.
  await profile.scrollIntoViewIfNeeded();
  const profileBox = (await profile.boundingBox())!;
  expect((await title.boundingBox())!.y - (profileBox.y + profileBox.height)).toBeGreaterThanOrEqual(32);
  // A star said in a hover beside it, as on a run's profile (no readout); a click on it shows its
  // shot.
  const star = await starOn(profile, 74);
  await profile.hover({ position: star });
  const profileFigure = page.locator("figure.plot", { has: profile });
  await expect(profileFigure.locator(".plot-readout")).toHaveCount(0);
  const hover = profileFigure.locator(".hover-tooltip");
  await expect(hover).toContainText("2.mseed");
  await expect(hover).toContainText("74 m");
  await expect(hover).toContainText("click to show it");
  await profile.click({ position: star });
  await expect(shotChosen).toHaveText("2.mseed · shot at 74 m");
  await expect(page).toHaveURL(/shot=2\.mseed/);
  // The shot's traces and their spectrum, read once the shot's is drawn across its card: a new
  // shot's is drawn a moment at a width of its own, until its card is measured.
  const [traces, spectrum] = await page.locator(".modeled-profile-views canvas").all().then((all) => all.slice(1));
  await expect(page.getByText("2.mseed · its spectrum", { exact: true })).toBeVisible();
  const acrossItsCard = () =>
    spectrum.evaluate((canvas: HTMLCanvasElement) => Math.abs(canvas.getBoundingClientRect().width - canvas.parentElement!.getBoundingClientRect().width) < 1);
  await expect.poll(acrossItsCard).toBe(true);
  const spectrumDrawn = () => spectrum.evaluate((canvas: HTMLCanvasElement) => canvas.toDataURL());
  const spectrumBefore = await spectrumDrawn();
  // At a point of the traces on the screen: a click holds the page where it is a moment (stayPut),
  // so no scroll brings them up.
  const screenHeightPx = page.viewportSize()!.height;
  const overTheTraces = async () => {
    const box = (await traces.boundingBox())!;
    await page.mouse.move(box.x + box.width / 2, Math.min(box.y + box.height / 2, screenHeightPx - 20));
  };
  // The traces drawn; Ctrl and the wheel scale them, Global scales them all to the gather's peak
  // (the stand-in's fall as 1/√r from their shot).
  await expect.poll(() => inked(traces)).toBeGreaterThan(0.01);
  const tracesDrawn = () => traces.evaluate((canvas: HTMLCanvasElement) => canvas.toDataURL());
  let tracesShown = await tracesDrawn();
  await overTheTraces();
  await page.keyboard.down("Control");
  await page.mouse.wheel(0, -300);
  await page.keyboard.up("Control");
  await expect(page.locator(".modeled-profile-views").getByRole("button", { name: "Reset scale" })).toBeVisible();
  await expect.poll(tracesDrawn).not.toBe(tracesShown);
  tracesShown = await tracesDrawn();
  await page.locator(".modeled-profile-views").getByRole("button", { name: "Global", exact: true }).click();
  await expect.poll(tracesDrawn).not.toBe(tracesShown);
  // The wheel over the traces zooms them along the profile, their spectrum with them (each box's
  // reset), the traces' time alone.
  await overTheTraces();
  await page.mouse.wheel(0, -300);
  await expect(page.locator(".modeled-profile-views").getByRole("button", { name: "Reset zoom" })).toHaveCount(2);
  await expect.poll(spectrumDrawn).not.toBe(spectrumBefore);
  await page.screenshot({ path: test.info().outputPath("shots-zoomed.png"), fullPage: true });
  await page.locator(".modeled-profile-views").getByRole("button", { name: "Reset zoom" }).last().click();
  await expect(page.locator(".modeled-profile-views").getByRole("button", { name: "Reset zoom" })).toHaveCount(1);
  await expect.poll(spectrumDrawn).toBe(spectrumBefore);
  await page.keyboard.press("ArrowLeft");
  await expect(shotChosen).toHaveText("1.mseed · shot at 24 m");

  // A shot's waves, kept when the profile was modeled: played from their frames with no run, the
  // first fetched first, the others in order, each once.
  let frames: number[] = [];
  page.on("request", (asked) => {
    const frame = /\/modeling\/profiles\/modeled\/wavefields\/1\.mseed\/frames\/(\d+)$/.exec(asked.url());
    if (frame) frames.push(Number(frame[1]));
  });
  await view(page, "Waves").click();
  const shot = page.locator(".modeled-profile-card .viz-unit-title strong");
  const [before, after] = [page.getByRole("button", { name: "Previous" }), page.getByRole("button", { name: "Next" })];
  await expect(shot).toHaveText("1.mseed · shot at 24 m");
  await expect(after).toHaveAttribute("data-tip", "Next (→)\n2.mseed");
  const axes = await (await request.get(`${API_URL}/modeling/profiles/modeled/wavefields/1.mseed`)).json();
  const canvas = page.locator("canvas.waves-frame");
  await expect(canvas).toBeVisible();
  await expect(page.locator(".run-bar")).toHaveCount(0);
  await expect.poll(() => frames.length, { timeout: 30_000 }).toBe(axes.frame_count);
  expect(frames).toEqual(axes.times_s.map((_: number, i: number) => i));
  await expect(page.getByText(/frames loaded/)).toHaveCount(0);

  // The slider moves the frame, the record's time line with it.
  const painted = () => canvas.evaluate((element: HTMLCanvasElement) => element.toDataURL());
  const timeLine = page.locator(".gather-time");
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
  await page.locator(".modeled-profile-card").screenshot({ path: test.info().outputPath("waves-panel.png") });
  // The zoom and the pointer reach the waves, as every plot's: a box drawn shows that part, the
  // pointer's drag then moves it; their head as every plot's.
  const placeAtMiddle = async () => {
    await page.mouse.move(waves.x + waves.width / 2, waves.y + waves.height / 2);
    const plot = page.locator("figure.plot", { has: page.getByRole("application", { name: "1.mseed's waves" }) });
    return /^Position [\d.]+ m/.exec((await plot.locator(".plot-readout").textContent())!)![0];
  };
  const waveTools = page.locator(".waves-view").getByRole("group", { name: "What a drag does" });
  const unmoved = await placeAtMiddle();
  await waveTools.getByRole("button", { name: "Zoom", exact: true }).click();
  await page.mouse.move(waves.x + waves.width * 0.25, waves.y + waves.height * 0.25);
  await page.mouse.down();
  await page.mouse.move(waves.x + waves.width * 0.6, waves.y + waves.height * 0.75, { steps: 4 });
  await page.mouse.up();
  const zoomed = await placeAtMiddle();
  expect(zoomed).not.toBe(unmoved);
  await waveTools.getByRole("button", { name: "Select", exact: true }).click();
  await pointerDrag(
    page,
    page.getByRole("application", { name: "1.mseed's waves" }),
    { x: waves.x + waves.width / 2, y: waves.y + waves.height / 2 },
    { x: waves.x + waves.width / 2 - 80, y: waves.y + waves.height / 2 },
  );
  expect(await placeAtMiddle()).not.toBe(zoomed);
  await page.locator(".waves-view").getByRole("button", { name: "Reset zoom" }).click();
  await expectPlotHeads(page.locator(".modeled-profile-card"));
  await expectColourBarsAbove(page.locator(".waves-view"));
  await expectStillUnderPointer(page, page.locator(".modeled-profile-card"));
  // Its shots stepped to by the arrows and ← →, picked on the profile from above in its own card, as
  // the Shots tab's: a click on a star shows that shot's waves.
  await after.click();
  await expect(shot).toHaveText("2.mseed · shot at 74 m");
  await expect(page.getByRole("application", { name: "2.mseed's waves" })).toBeVisible();
  await expect(page).toHaveURL(/shot=2\.mseed/);
  await page.keyboard.press("ArrowLeft");
  await expect(shot).toHaveText("1.mseed · shot at 24 m");
  const wavesProfile = page.locator(".card.viz-stage").getByRole("application", { name: "The profile from above" });
  await wavesProfile.click({ position: await starOn(wavesProfile, 74) });
  await expect(shot).toHaveText("2.mseed · shot at 74 m");
  await page.screenshot({ path: test.info().outputPath("waves-shots.png"), fullPage: true });
  await page.keyboard.press("ArrowLeft");
  await expect(shot).toHaveText("1.mseed · shot at 24 m");

  // A profile modeled before PAC kept its waves: none played, each shot marked; the shot's run modeled
  // again gives them (a run a shot here: its own alone), played as those kept at the modeling.
  rmSync(`${DATA}/modeling/modeled/wavefields`, { recursive: true });
  await page.reload();
  // Counted from the reloaded page on: the last page's requests, told late, left out.
  frames = [];
  await expect(shot).toHaveText("1.mseed · shot at 24 m · no waves");
  await expect(after).toHaveAttribute("data-tip", "Next (→)\n2.mseed · no waves");
  await expect(page.locator(".modeled-profile-card")).toContainText("No waves for 1.mseed. Rerun it.");
  await expect(page.locator(".run-bar")).toContainText("Run 1.mseed again for its waves. The records do not change.");
  await page.screenshot({ path: test.info().outputPath("modeled-before-waves.png") });
  await page.getByRole("button", { name: "Rerun this shot", exact: true }).click();
  await expect(shot).toHaveText("1.mseed · shot at 24 m", { timeout: 30_000 });
  await expect(after).toHaveAttribute("data-tip", "Next (→)\n2.mseed · no waves");
  await expect(canvas).toBeVisible();
  await expect(page.locator(".run-bar")).toHaveCount(0);
  await expect.poll(() => frames.length, { timeout: 30_000 }).toBe(axes.frame_count);

  // The other shot rerun by a job answered here, running until stopped: its progress not
  // measured, its stop keeping nothing.
  let posted = false;
  let state: "running" | "stopping" | "stopped" = "running";
  const job = () => ({
    id: "e2e-rerun",
    kind: "wavefield",
    target: "modeled/2.mseed",
    state: state === "stopped" ? "stopped" : "running",
    stopping: state === "stopping",
    completed: 0,
    total: 0,
    elapsed_s: state === "stopped" ? 2.5 : null,
    error: null,
    errors: [],
  });
  await page.route("**/jobs/wavefield", (route) => {
    posted = true;
    return route.fulfill({ status: 202, json: job() });
  });
  await page.route("**/jobs/e2e-rerun", (route) => route.fulfill({ json: job() }));
  // PAC's jobs, this one among them once posted.
  await page.route("**/jobs", async (route) => {
    const response = await route.fetch();
    const jobs = await response.json();
    return route.fulfill({ response, json: posted ? [...jobs, job()] : jobs });
  });
  await page.route("**/jobs/e2e-rerun/stop", (route) => {
    state = "stopping";
    setTimeout(() => (state = "stopped"), 1_500);
    return route.fulfill({ json: job() });
  });
  await after.click();
  await expect(page.locator(".modeled-profile-card")).toContainText("No waves for 2.mseed. Rerun it.");
  await page.getByRole("button", { name: "Rerun this shot", exact: true }).click();
  await expect(page.getByLabel("Progress, not measured")).toBeVisible();
  await expect(page.locator(".run-bar")).toContainText("Rerunning 2.mseed: SPECFEM2D reports no progress");
  // The shot's card says so, from the job's target.
  await expect(page.locator(".modeled-profile-card")).toContainText("Rerunning 2.mseed: waves show when done");
  await page.screenshot({ path: test.info().outputPath("rerunning.png"), animations: "disabled" });
  await page.getByRole("button", { name: "Stop", exact: true }).click();
  await expect(page.locator(".run-bar")).toContainText("Stopped: nothing kept", { timeout: 10_000 });
  await expect(page.locator(".modeled-profile-card")).toContainText("No waves for 2.mseed. Rerun it.");
  await expect(page.getByRole("button", { name: "Rerun this shot again", exact: true })).toBeEnabled();
  await expect(shot).toHaveText("2.mseed · shot at 74 m · no waves");
  await expect(before).toHaveAttribute("data-tip", "Previous (←)\n1.mseed");

  // A rerun ending while another shot is shown: its shot, shown again, has its waves.
  let ended = false;
  const second = () => ({ ...job(), id: "e2e-rerun-2", state: ended ? "succeeded" : "running", stopping: false });
  await page.unroute("**/jobs/wavefield");
  await page.route("**/jobs/wavefield", (route) => route.fulfill({ status: 202, json: second() }));
  await page.route("**/jobs/e2e-rerun-2", (route) => route.fulfill({ json: second() }));
  await page.route("**/modeling/profiles/modeled/wavefields", async (route) => {
    const response = await route.fetch();
    const listed = (await response.json()) as string[];
    return route.fulfill({ response, json: ended ? [...listed, "2.mseed"] : listed });
  });
  await page.getByRole("button", { name: "Rerun this shot again", exact: true }).click();
  await expect(page.locator(".modeled-profile-card")).toContainText("Rerunning 2.mseed: waves show when done");
  await before.click();
  await expect(shot).toHaveText("1.mseed · shot at 24 m");
  ended = true;
  // Its waves those 1.mseed's run kept.
  await page.route("**/modeling/profiles/modeled/wavefields/2.mseed{,/frames/*}", async (route) =>
    route.fulfill({ response: await route.fetch({ url: route.request().url().replace("/2.mseed", "/1.mseed") }) }),
  );
  await after.click();
  await expect(shot).toHaveText("2.mseed · shot at 74 m");
  await expect(page.getByRole("application", { name: "2.mseed's waves" })).toBeVisible();
  await page.unrouteAll({ behavior: "ignoreErrors" });
});

test("Modeling's Visualization fits a 1 024 px window: nothing scrolls sideways, its tabs and tools in view", async ({
  page,
  request,
}) => {
  await modelProfile(request, "narrow", () => {});
  await page.setViewportSize({ width: 1_024, height: 768 });
  // The page's widest at every frame from its load: a plot first drawn wider than its place,
  // before it measures it, shows for a frame.
  await page.addInitScript(() => {
    const seen = { widestPx: 0 };
    Object.assign(window, { seen });
    const look = () => {
      seen.widestPx = Math.max(seen.widestPx, document.documentElement.scrollWidth);
      requestAnimationFrame(look);
    };
    requestAnimationFrame(look);
  });
  await page.goto("/modeling/visualization?profile=narrow");
  await expect(page.getByRole("combobox", { name: "Profile" })).toHaveValue("narrow");
  await expect(page.getByRole("application", { name: "The profile's model" })).toBeVisible();

  const width = await page.evaluate(() => document.documentElement.clientWidth);
  expect(await page.evaluate(() => (window as unknown as { seen: { widestPx: number } }).seen.widestPx)).toBeLessThanOrEqual(width);
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(width);
  for (const part of [page.getByRole("tab", { name: /Waves/ }), page.getByRole("button", { name: /True scale/ }), page.getByRole("button", { name: "Zoom", exact: true })]) {
    const box = (await part.first().boundingBox())!;
    expect(box.x + box.width).toBeLessThanOrEqual(width);
  }
});

test("a modeled profile erased on Visualization: asked on the page, kept or erased, its drawing kept for the Drawing page", async ({
  page,
  request,
}) => {
  await modelProfile(request, "binned", () => {});
  await page.goto("/modeling/visualization?profile=binned");
  await expect(page.getByRole("combobox", { name: "Profile" })).toHaveValue("binned");
  const bin = page.getByRole("button", { name: "Erase the profile shown" });

  // Asked first: kept.
  await bin.click();
  await expect(page.getByText("Erase binned?")).toBeVisible();
  await expect(page.locator(".callout", { hasText: "Erase binned?" })).toContainText("Its drawing stays on the Drawing page");
  await page.getByRole("button", { name: "Keep it" }).click();
  await expect(page.getByText("Erase binned?")).toHaveCount(0);
  await expect(page.getByRole("combobox", { name: "Profile" })).toHaveValue("binned");
  expect(existsSync(`${DATA}/modeling/binned/records`)).toBe(true);

  // Erased: gone from the picker and from its folder, its drawing kept.
  await bin.click();
  await page.getByRole("button", { name: "Erase the profile", exact: true }).click();
  await expect(page.getByRole("option", { name: "binned", exact: true })).toHaveCount(0);
  expect(existsSync(`${DATA}/modeling/binned/records`)).toBe(false);
  expect(existsSync(`${DATA}/modeling/binned/wavefields`)).toBe(false);
  expect(existsSync(`${DATA}/modeling/binned/drawing.json`)).toBe(true);
  await page.goto("/modeling/drawing");
  await expect(page.getByRole("combobox", { name: "Drawing", exact: true }).getByRole("option", { name: "binned", exact: true })).toHaveCount(1);
});

test("a modeled profile's drawing opened by its address, and again after a reload: its bar says the profile is modeled, with its links, its records left to Visualization", async ({
  page,
  request,
}) => {
  await modelProfile(request, "reloaded", () => {});
  // What the page asks of the modeled profile: nothing, its records shown on Visualization alone.
  const askedOfProfile: string[] = [];
  page.on("request", (asked) => {
    const path = new URL(asked.url()).pathname;
    if (path === "/profiles/reloaded" || path.startsWith("/profiles/reloaded/")) askedOfProfile.push(path);
  });
  await page.goto("/modeling/drawing?drawing=reloaded");
  const bar = page.locator(".run-bar");
  for (const pass of ["opened", "reloaded"]) {
    await expect(page.getByRole("combobox", { name: "Drawing", exact: true }), pass).toHaveValue("reloaded");
    expect(new URL(page.url()).searchParams.get("drawing")).toBe("reloaded");
    await expect(bar).toContainText("Profile modeled");
    await expect(bar.getByRole("link", { name: /Open in Visualization/ })).toHaveAttribute("href", "/modeling/visualization?profile=reloaded");
    await expect(bar.getByRole("button", { name: "Model again" })).toBeVisible();
    expect(askedOfProfile, pass).toEqual([]);
    await page.reload();
  }
  expect((await request.delete(`${API_URL}/modeling/profiles/reloaded`)).ok()).toBe(true);
});

test("an address naming no profile: said, no other profile shown in its place", async ({ page, request }) => {
  await modelProfile(request, "named", () => {});
  await page.goto("/modeling/visualization?profile=nope");
  await expect(page.getByText("No profile nope. Choose another.")).toBeVisible();
  await expect(page.getByRole("combobox", { name: "Profile" })).toHaveValue("");
  expect(new URL(page.url()).searchParams.get("profile")).toBe("nope");
  // Another chosen: shown.
  await page.getByRole("combobox", { name: "Profile" }).selectOption("named");
  await expect(page.getByText("No profile nope. Choose another.")).toHaveCount(0);
  // Its profile erased: the next tests' first profile as it was.
  expect((await request.delete(`${API_URL}/modeling/profiles/named`)).ok()).toBe(true);
});

test("a profile modeled without a drawing, as a library's, erased with its whole folder: said so when asked", async ({
  page,
  request,
}) => {
  await modelProfile(request, "scripted", () => {});
  // As a library's profile: its folder holds its records and waves alone, no drawing.
  for (const drawn of ["drawing.json", "profile.yaml", "shot_mesh"]) rmSync(`${DATA}/modeling/scripted/${drawn}`, { recursive: true, force: true });
  await page.goto("/modeling/visualization?profile=scripted");
  await expect(page.getByRole("combobox", { name: "Profile" })).toHaveValue("scripted");
  const asked = page.locator(".callout", { hasText: "Erase scripted?" });
  // Escape keeps it, as it closes every question.
  await page.getByRole("button", { name: "Erase the profile shown" }).click();
  await expect(asked).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(asked).toHaveCount(0);
  await page.getByRole("button", { name: "Erase the profile shown" }).click();
  await expect(asked).toContainText("It has no drawing, so only a script can model it again. This permanently erases its whole folder in data/modeling.");
  await asked.getByRole("button", { name: "Erase the profile", exact: true }).click();
  await expect(page.getByRole("option", { name: "scripted", exact: true })).toHaveCount(0);
  expect(existsSync(`${DATA}/modeling/scripted`)).toBe(false);
});
