import { expect, type Locator, type Page } from "@playwright/test";

// Every plot's tools, the same in both apps: the pointer, the hand and the zoom, in that order,
// the pointer chosen at first, each a bare icon (no hover) centred in its button, and each
// tool's cursor over any plot PAC's one (kit/plotBox's).

/** The plot tools' names, as the boxes' (BoxTools) give them. */
export const TOOLS = ["Select", "Hand", "Zoom"];
/** Each tool's cursor over a plot, in TOOLS' order. */
export const CURSORS = ["default", "grab", "zoom-in"];

/** `names` the buttons of `tools` (their group), in this order, `chosen` pressed; each without a
 * hover, its icon's drawing centred in it (half a pixel). */
export async function expectTools(tools: Locator, names: string[], chosen: string) {
  const buttons = tools.getByRole("button");
  await expect(buttons).toHaveCount(names.length);
  expect(await buttons.evaluateAll((all) => all.map((button) => button.getAttribute("aria-label")))).toEqual(names);
  await expect(tools.getByRole("button", { name: chosen, exact: true })).toHaveAttribute("aria-pressed", "true");
  await expectBare(buttons);
}

/** Each of `buttons` without a hover, its icon's drawing centred in it (half a pixel). */
export async function expectBare(buttons: Locator) {
  const looks = await buttons.evaluateAll((all) =>
    all.map((button) => {
      const svg = button.querySelector("svg")!;
      const [frame, drawn, viewBox] = [button.getBoundingClientRect(), svg.getBBox(), svg.viewBox.baseVal];
      const shown = svg.getBoundingClientRect();
      const scale = shown.width / viewBox.width;
      return {
        tip: button.getAttribute("data-tip") ?? button.getAttribute("title"),
        offCentreXPx: Math.abs(frame.x + frame.width / 2 - (shown.x + (drawn.x + drawn.width / 2 - viewBox.x) * scale)),
        offCentreYPx: Math.abs(frame.y + frame.height / 2 - (shown.y + (drawn.y + drawn.height / 2 - viewBox.y) * scale)),
      };
    }),
  );
  for (const look of looks) {
    expect(look, JSON.stringify(looks)).toBeTruthy();
    expect(look.tip).toBeNull();
    expect(look.offCentreXPx).toBeLessThan(0.5);
    expect(look.offCentreYPx).toBeLessThan(0.5);
  }
}

/** The cursor over `plot` (at the fractions `at` of its box) with each of `names` clicked: in
 * `cursors`' order. */
export async function expectCursors(page: Page, buttons: Locator, plot: Locator, names = TOOLS, cursors = CURSORS, at = [0.5, 0.5]) {
  const box = (await plot.boundingBox())!;
  for (const [i, name] of names.entries()) {
    await buttons.getByRole("button", { name, exact: true }).click();
    await page.mouse.move(box.x + box.width * at[0], box.y + box.height * at[1]);
    await expect.poll(() => plot.evaluate((element) => getComputedStyle(element).cursor)).toBe(cursors[i]);
  }
}
