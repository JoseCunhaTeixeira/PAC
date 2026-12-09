import { expect, type Page, test } from "@playwright/test";

// PAC's two apps, the switch atop the sidebar picking one: each app's pages in the sidebar, and a
// switch back opening the app's last page.

const PROCESSING_PAGES = [
  "Home",
  "AI agent",
  "Active",
  "Passive",
  "Passive-active",
  "Dispersion picking",
  "Seismic inversion",
  "Petrophysical inversion",
  "Visualization",
];

const sidebar = (page: Page) => page.getByRole("complementary");
const pageLink = (page: Page, name: string) => sidebar(page).getByRole("link", { name, exact: true });
const segment = (page: Page, name: "Processing" | "Modeling") =>
  page.getByRole("group", { name: "App" }).getByRole("button", { name, exact: true });

async function shows(page: Page, app: "Processing" | "Modeling") {
  await expect(segment(page, app)).toHaveAttribute("aria-pressed", "true");
  for (const name of PROCESSING_PAGES)
    if (app === "Processing") await expect(pageLink(page, name)).toBeVisible();
    else await expect(pageLink(page, name)).toHaveCount(0);
  if (app === "Modeling") await expect(pageLink(page, "Draw")).toBeVisible();
  else await expect(pageLink(page, "Draw")).toHaveCount(0);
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
  await pageLink(page, "Active").click();
  await expect(page).toHaveURL(/\/active$/);
  await segment(page, "Modeling").click();
  await expect(page).toHaveURL(/\/modeling$/);
  await segment(page, "Processing").click();
  await expect(page).toHaveURL(/\/active$/);
});

test("a page opened by its address shows its app", async ({ page }) => {
  await page.goto("/modeling");
  await shows(page, "Modeling");
  // Processing never opened in this tab: its first page.
  await segment(page, "Processing").click();
  await expect(page).toHaveURL(/\/$/);
  await shows(page, "Processing");
});
