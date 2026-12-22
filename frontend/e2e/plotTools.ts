import { expect, type Locator, type Page } from "@playwright/test";

// Every plot's tools, the same in both apps: the pointer and the zoom, in that order, the
// pointer chosen at first, each a bare icon (no hover) centred in its button, and each tool's
// cursor over any plot PAC's one (kit/plotBox's). The pointer's drag moves any plot.

/** The plot tools' names, as the boxes' (BoxTools) give them. */
export const TOOLS = ["Select", "Zoom"];
/** Each tool's cursor over a plot, in TOOLS' order. */
export const CURSORS = ["default", "zoom-in"];

/** A left drag with the pointer across `plot` from `from` to `to` (page px), as any plot is moved:
 * the cursor a closed hand while it moves, the hand gone once let go. */
export async function pointerDrag(page: Page, plot: Locator, from: { x: number; y: number }, to: { x: number; y: number }) {
  const cursor = () => plot.evaluate((element) => getComputedStyle(element).cursor);
  await page.mouse.move(from.x, from.y);
  await page.mouse.down();
  await page.mouse.move((from.x + to.x) / 2, (from.y + to.y) / 2, { steps: 2 });
  await expect.poll(cursor).toBe("grabbing");
  await page.mouse.move(to.x, to.y, { steps: 2 });
  await page.mouse.up();
  await expect.poll(cursor).not.toBe("grabbing");
}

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

/** Every plot's head in `scope` the kit's (PlotHead, a card of plots', a window card's): its
 * title alone on its line, its buttons on the next, the last at its right edge (a pixel); each
 * control of its tools' line (a button, a box, a switch) as tall as the others and centred on its
 * line (a pixel), a divider between them centred too; heads side by side (`level`, each a box
 * holding one) as tall, so that their plots start level. Each head's count of tools' lines (more
 * than one: its line wrapped). */
export async function expectPlotHeads(scope: Locator, level?: Locator): Promise<number[]> {
  const heads = scope.locator(".plot-head:visible");
  await expect(heads.first()).toBeVisible();
  const looks = await heads.evaluateAll((all) =>
    all.map((head) => {
      // An untitled card's head is its tools' line alone.
      const tools = head.querySelector(":scope > .plot-tools")!;
      const title = head.querySelector(":scope > :not(.plot-tools)");
      const toolsBox = tools.getBoundingClientRect();
      const parts = [...tools.children].map((part) => part.getBoundingClientRect()).filter((box) => box.width > 0);
      // Its controls: a switch's buttons are its own, a chip's box too; a box's reset hangs under
      // the line.
      const controls = [...tools.querySelectorAll("button, input, select, .chip, .segmented")]
        .filter((one) => !one.parentElement!.closest(".segmented, .chip") && !one.matches(".box-reset"))
        .map((one) => one.getBoundingClientRect())
        .filter((box) => box.width > 0);
      // The dividers between them: their own height, on the line beside them.
      const dividers = [...tools.querySelectorAll(".head-gap")].map((one) => one.getBoundingClientRect()).filter((box) => box.width > 0);
      // A control on the next line where it lies wholly under the line before (a wrapped line);
      // one beside the others, however off, on theirs.
      const lineCentres: number[][] = [];
      let lineBottom = -Infinity;
      for (const box of [...controls, ...dividers].sort((a, b) => a.top - b.top)) {
        if (box.top >= lineBottom - 0.5) lineCentres.push([]);
        lineBottom = lineCentres[lineCentres.length - 1].length ? Math.max(lineBottom, box.bottom) : box.bottom;
        lineCentres[lineCentres.length - 1].push(box.top + box.height / 2);
      }
      return {
        head: title?.textContent ?? null,
        // The arrows to the units before and after stand on the title's line (expectArrowsOnTitles).
        buttonsOnTitle: title ? [...title.querySelectorAll("button, select, input")].filter((one) => !one.closest(".step-arrows")).length : 0,
        toolsBelowPx: title ? toolsBox.top - title.getBoundingClientRect().bottom : 0,
        rightGapPx: parts.length ? head.getBoundingClientRect().right - Math.max(...parts.map((box) => box.right)) : 0,
        heights: controls.map((box) => box.height),
        lineCentres,
      };
    }),
  );
  for (const look of looks) {
    expect(look.buttonsOnTitle, JSON.stringify(look)).toBe(0);
    expect(look.toolsBelowPx, JSON.stringify(look)).toBeGreaterThanOrEqual(0);
    expect(Math.abs(look.rightGapPx), JSON.stringify(look)).toBeLessThan(1);
    if (look.heights.length) expect(Math.max(...look.heights) - Math.min(...look.heights), JSON.stringify(look)).toBeLessThan(1);
    for (const centres of look.lineCentres) expect(Math.max(...centres) - Math.min(...centres), JSON.stringify(look)).toBeLessThan(1);
  }
  if (level) {
    const sides = await level.evaluateAll((all) =>
      all.map((side) => side.querySelector(".plot-head")!.getBoundingClientRect()).map((box) => [box.top, box.bottom]),
    );
    for (const side of sides) for (const [i, edge] of side.entries()) expect(Math.abs(edge - sides[0][i]), JSON.stringify(sides)).toBeLessThan(1);
  }
  return looks.map((look) => look.lineCentres.length);
}

/** The arrows stepping through the units in `scope` (a window card's, StepArrows) as the user's:
 * on their card's title line, at its right (a pixel). */
export async function expectArrowsOnTitles(scope: Locator) {
  const arrows = scope.locator(":is(.viz-unit-head, .card-head) .step-arrows:visible");
  await expect(arrows.first()).toBeVisible();
  const looks = await arrows.evaluateAll((all) =>
    all.map((steps) => {
      const head = steps.closest(".viz-unit-head, .card-head")!;
      const title = head.querySelector(".viz-unit-title strong, .card-title h2")!;
      const [box, titleBox, headBox] = [steps, title, head].map((one) => one.getBoundingClientRect());
      const middle = box.top + box.height / 2;
      return {
        title: title.textContent,
        onTitleLine: middle > titleBox.top && middle < titleBox.bottom,
        rightGapPx: headBox.right - box.right,
      };
    }),
  );
  for (const look of looks) {
    expect(look.onTitleLine, JSON.stringify(look)).toBe(true);
    expect(Math.abs(look.rightGapPx), JSON.stringify(look)).toBeLessThan(1);
  }
}

/** Every plot's foot in `scope` as the user's: its legend whole, on no more lines than its entries
 * need across the plot's width (no half of it kept for the readout), a group of entries
 * (.legend-group) never split between lines; what the pointer reads at the foot's right (a
 * pixel). */
export async function expectLegendsWhole(scope: Locator) {
  const feet = scope.locator(".plot-foot:visible");
  await expect(feet.first()).toBeVisible();
  const looks = await feet.evaluateAll((all) =>
    all.map((foot) => {
      const legend = foot.querySelector(".plot-legend")!;
      const footBox = foot.getBoundingClientRect();
      // Lines told apart by their tops (entries of one line may sit a few pixels apart).
      const lineCount = (boxes: DOMRect[]) =>
        boxes
          .map((box) => box.top)
          .sort((a, b) => a - b)
          .filter((top, i, tops) => i === 0 || top - tops[i - 1] > 4).length;
      const units = [...legend.children].map((unit) => unit.getBoundingClientRect()).filter((box) => box.width > 0);
      // The fewest lines they need across the foot: each line filled before the next.
      const gapPx = parseFloat(getComputedStyle(legend).columnGap) || 0;
      let neededLines = units.length > 0 ? 1 : 0;
      let usedPx = 0;
      for (const { width } of units) {
        if (usedPx > 0 && usedPx + gapPx + width > footBox.width + 0.5) {
          neededLines += 1;
          usedPx = width;
        } else usedPx += (usedPx > 0 ? gapPx : 0) + width;
      }
      const readout = foot.querySelector(".plot-readout");
      return {
        legend: legend.textContent,
        lines: lineCount(units),
        neededLines,
        splitGroups: [...legend.querySelectorAll(".legend-group")].filter(
          (group) => lineCount([...group.children].map((entry) => entry.getBoundingClientRect())) > 1,
        ).length,
        readoutRightGapPx: readout ? footBox.right - readout.getBoundingClientRect().right : 0,
      };
    }),
  );
  for (const look of looks) {
    expect(look.lines, JSON.stringify(look)).toBeLessThanOrEqual(look.neededLines);
    expect(look.splitGroups, JSON.stringify(look)).toBe(0);
    expect(Math.abs(look.readoutRightGapPx), JSON.stringify(look)).toBeLessThan(1);
  }
}

/** Brings `target` to the window's middle with the wheel, as a person scrolls: a scroll by script
 * would be undone by the page holding what was last pressed in place (components/stayPut.ts). The
 * wheel turns over the page's margin (over a plot it zooms); `target`'s box once it stands there,
 * or as near as the page goes, the page still. */
export async function wheelToMiddle(page: Page, target: Locator) {
  const margin = (await page.locator(".page").first().boundingBox())!;
  const middlePx = page.viewportSize()!.height / 2;
  const scroll = () =>
    page.evaluate(() => ({ topPx: window.scrollY, mostPx: document.documentElement.scrollHeight - window.innerHeight }));
  await page.mouse.move(margin.x + 20, middlePx);
  // Wheeled again while the target is off the middle and the page can go further its way (what
  // stands above it may grow meanwhile); after each wheel, the page once moved and still (a slow
  // runner starts a wheel's scroll late: the page stands still before it moves).
  for (let wheel = 0; wheel < WHEELS; wheel += 1) {
    const box = (await target.boundingBox())!;
    const offsetPx = box.y + box.height / 2 - middlePx;
    const before = await scroll();
    const roomPx = offsetPx > 0 ? before.mostPx - before.topPx : before.topPx;
    if (Math.abs(offsetPx) < 1 || roomPx < 1) break;
    await page.mouse.wheel(0, offsetPx);
    let lastPx = Number.NaN;
    await expect
      .poll(
        async () => {
          const { topPx } = await scroll();
          const still = Math.abs(topPx - lastPx) < SCROLL_MARGIN_PX;
          lastPx = topPx;
          return still && Math.abs(topPx - before.topPx) >= SCROLL_MARGIN_PX;
        },
        { intervals: [100] },
      )
      .toBe(true);
  }
  return (await target.boundingBox())!;
}

// The wheels wheelToMiddle gives at most, and two scroll positions this near (px) one: the
// browser's rounding of a fractional scroll.
const WHEELS = 3;
const SCROLL_MARGIN_PX = 0.5;

/** Every colour bar of Modeling's sections (svg) in `scope` as every plot's (plotDraw's frame):
 * horizontal and small, above its plot's frame at its right, its values and title above the
 * frame within its width, clear of every receiver and shot. */
export async function expectColourBarsAbove(scope: Locator) {
  const plots = scope.locator("svg:has(.colour-bar)");
  await expect(plots.first()).toBeVisible();
  const looks = await plots.evaluateAll((all) =>
    all.map((svg) => {
      const bar = svg.querySelector(".colour-bar .key")!.getBoundingClientRect();
      const frame = svg.querySelector(".plot-frame")!.getBoundingClientRect();
      const parts = [bar, ...[...svg.querySelectorAll(".colour-bar text")].map((text) => text.getBoundingClientRect())];
      const marks = [...svg.querySelectorAll(".receiver, .shot")].map((mark) => mark.getBoundingClientRect());
      const meet = (a: DOMRect, b: DOMRect) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
      return {
        title: svg.querySelector(".colour-bar text.axis")?.textContent,
        lengthToThickness: bar.width / bar.height,
        aboveFramePx: frame.top - bar.bottom,
        rightOfBarPx: frame.right - bar.right,
        // Each part past the frame's top or its sides (a pixel): how far.
        strayParts: parts
          .filter((part) => part.bottom > frame.top + 1 || part.left < frame.left - 1 || part.right > frame.right + 1)
          .map((part) => ({ leftPx: part.left - frame.left, rightPx: part.right - frame.right, bottomPx: part.bottom - frame.top })),
        partsOverMarks: parts.some((part) => marks.some((mark) => meet(part, mark))),
      };
    }),
  );
  for (const look of looks) {
    const said = JSON.stringify(look);
    expect(look.lengthToThickness, said).toBeGreaterThan(5);
    expect(look.aboveFramePx, said).toBeGreaterThan(0);
    expect(look.rightOfBarPx, said).toBeGreaterThan(0);
    expect(look.rightOfBarPx, said).toBeLessThan(60);
    expect(look.strayParts, said).toEqual([]);
    expect(look.partsOverMarks, said).toBe(false);
  }
}

/** Every plot in `scope` that says what the pointer reads (its foot's readout) as the user's:
 * nothing moves as the pointer comes onto it and goes, no plot nor drawing changing size; at least
 * one of them read something. */
export async function expectStillUnderPointer(page: Page, scope: Locator) {
  const figures = scope.locator("figure.plot:visible");
  const sizes = () =>
    figures.evaluateAll((all) =>
      all.flatMap((figure) =>
        [figure, ...[...figure.children].filter((part) => part.tagName !== "FIGCAPTION")].map((part) => {
          const { width, height } = part.getBoundingClientRect();
          return `${part.tagName.toLowerCase()}.${part.className} ${width.toFixed(1)} × ${height.toFixed(1)}`;
        }),
      ),
    );
  // A frame drawn twice: what the pointer read shown.
  const drawn = () => page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
  const reading = figures.filter({ has: page.locator(".plot-readout") });
  const count = await reading.count();
  expect(count, "plots saying what the pointer reads").toBeGreaterThan(0);
  let read = 0;
  for (let index = 0; index < count; index += 1) {
    const figure = reading.nth(index);
    const drawing = figure.locator(":scope > :not(figcaption)").first();
    // Scrolled to by the wheel, as a person does (the page holds what was last pressed in place).
    const box = await wheelToMiddle(page, drawing);
    await page.mouse.move(2, 2);
    await drawn();
    const before = await sizes();
    for (const [fx, fy] of [
      [0.5, 0.5],
      [0.3, 0.65],
      [0.7, 0.35],
    ]) {
      await page.mouse.move(box.x + box.width * fx, box.y + box.height * fy, { steps: 2 });
      await drawn();
      if ((await figure.locator(".plot-readout").textContent())?.trim()) {
        read += 1;
        break;
      }
    }
    const said = `plot ${index + 1} of ${count}: ${await figure.locator(".plot-readout").textContent()}`;
    expect(await sizes(), said).toEqual(before);
    await page.mouse.move(2, 2);
    await drawn();
    expect(await sizes(), `${said}, the pointer gone`).toEqual(before);
  }
  expect(read, "plots that read something under the pointer").toBeGreaterThan(0);
}

/** `target` scrolled to the middle of the view (clear of a sticky run bar), the pointer off the
 * page first (what scrolls under it is hovered, and a tip hides on a scroll), then hovered once
 * the scroll's event is out (a frame later). */
export async function hoverInView(page: Page, target: Locator) {
  await page.mouse.move(0, 0);
  await target.evaluate((element) => element.scrollIntoView({ block: "center", behavior: "instant" }));
  await page.evaluate(() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done))));
  await target.hover();
}

/** The fraction of a gather's plot (inside PAC's margins: 84 px left, 16 right, 26 top, 46 bottom)
 * that holds ink. */
export const inked = (canvas: Locator) =>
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
