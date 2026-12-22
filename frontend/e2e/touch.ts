import type { Page } from "@playwright/test";

// PAC by touch, as phones and tablets show it: the screens, fingers through Chromium's own touch
// input (CDP's Input.dispatchTouchEvent: the page scrolls, holds and pinches as on a device), and what
// a page must keep on a small screen (nothing past its card or the screen, targets a finger's size).

/** The words of PAC's touch controls (another model's, as every page text). */
export const WORDS = {
  menu: "Menu",
  menuClose: "Close",
  scaleDown: "Scale down",
  scaleUp: "Scale up",
  draftDone: "Done",
  draftUndo: "Undo point",
  draftCancel: "Cancel",
  tipPoint: "Tap to add, hold to remove",
  tipOutline: "Tap points, Done closes it",
  tipPlace: "Tap to place, hold to remove",
  pickingOne: "Tap one, or ← →.",
};

const device = (width: number, height: number, isMobile: boolean) => ({
  viewport: { width, height },
  deviceScaleFactor: 1,
  isMobile,
  hasTouch: true,
});
/** A phone upright, sideways, a tablet upright, and a 7-inch one (a tablet by PAC's rules, its cards
 * narrower than a desktop's least plot). */
export const PHONE = device(390, 844, true);
export const SIDEWAYS = device(844, 390, true);
export const TABLET = device(820, 1_180, false);
export const SEVEN_INCH = device(600, 960, false);

export interface Point {
  x: number;
  y: number;
}

// A finger's step, as a device reports moves (ms).
const STEP_MS = 16;

/** Fingers on `page`, in CSS px of its window. */
export async function fingers(page: Page) {
  const client = await page.context().newCDPSession(page);
  const touch = (type: "touchStart" | "touchMove" | "touchEnd" | "touchCancel", points: Point[]) =>
    client.send("Input.dispatchTouchEvent", {
      type,
      touchPoints: points.map((point, id) => ({ x: point.x, y: point.y, id, radiusX: 4, radiusY: 4, force: 1 })),
    });
  const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
  const between = (from: Point, to: Point, t: number): Point => ({ x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t });
  /** One finger along `points`, `stepCount` moves between each two. */
  const path = async (points: Point[], stepCount = 12) => {
    await touch("touchStart", [points[0]]);
    for (let i = 1; i < points.length; i++)
      for (let step = 1; step <= stepCount; step++) {
        await wait(STEP_MS);
        await touch("touchMove", [between(points[i - 1], points[i], step / stepCount)]);
      }
    await wait(STEP_MS);
    await touch("touchEnd", []);
  };
  return {
    tap: async (at: Point) => {
      await touch("touchStart", [at]);
      await wait(60);
      await touch("touchEnd", []);
    },
    /** One finger from `from` to `to`: a scroll where nothing holds the finger. */
    swipe: (from: Point, to: Point) => path([from, to]),
    /** One finger along `points` (a tool's drag). */
    path,
    /** One finger along `points`, then a second landing at `second` before both lift. */
    pathThenSecond: async (points: Point[], second: Point) => {
      await touch("touchStart", [points[0]]);
      for (let i = 1; i < points.length; i++)
        for (let step = 1; step <= 12; step++) {
          await wait(STEP_MS);
          await touch("touchMove", [between(points[i - 1], points[i], step / 12)]);
        }
      await wait(STEP_MS);
      await touch("touchStart", [points[points.length - 1], second]);
      await wait(STEP_MS);
      await touch("touchEnd", []);
    },
    /** One finger along `points`, then taken back by the browser (touchcancel: a system's gesture, a call). */
    pathThenCancel: async (points: Point[]) => {
      await touch("touchStart", [points[0]]);
      for (let i = 1; i < points.length; i++)
        for (let step = 1; step <= 12; step++) {
          await wait(STEP_MS);
          await touch("touchMove", [between(points[i - 1], points[i], step / 12)]);
        }
      await wait(STEP_MS);
      await touch("touchCancel", []);
    },
    /** One finger held at `at` for `ms`, then a second landing at `second` before both lift. */
    holdThenSecond: async (at: Point, second: Point, ms = 700) => {
      await touch("touchStart", [at]);
      await wait(ms);
      await touch("touchStart", [at, second]);
      await wait(STEP_MS);
      await touch("touchEnd", []);
    },
    /** One finger held at `at` for `ms`, then moved along `then`, then lifted. */
    hold: async (at: Point, ms = 700, then: Point[] = []) => {
      await touch("touchStart", [at]);
      await wait(ms);
      let last = at;
      for (const next of then) {
        for (let step = 1; step <= 8; step++) {
          await wait(STEP_MS);
          await touch("touchMove", [between(last, next, step / 8)]);
        }
        last = next;
      }
      await wait(STEP_MS);
      await touch("touchEnd", []);
    },
    /** Two fingers either side of `center`, `fromSpreadPx` apart across, moved `toSpreadPx` apart and
     * their middle by `shift`. */
    pinch: async (center: Point, fromSpreadPx: number, toSpreadPx: number, shift: Point = { x: 0, y: 0 }) => {
      const pair = (spreadPx: number, t: number): Point[] => [
        { x: center.x + shift.x * t - spreadPx / 2, y: center.y + shift.y * t },
        { x: center.x + shift.x * t + spreadPx / 2, y: center.y + shift.y * t },
      ];
      await touch("touchStart", pair(fromSpreadPx, 0));
      const stepCount = 12;
      for (let step = 1; step <= stepCount; step++) {
        await wait(STEP_MS);
        const t = step / stepCount;
        await touch("touchMove", pair(fromSpreadPx + (toSpreadPx - fromSpreadPx) * t, t));
      }
      await wait(STEP_MS);
      await touch("touchEnd", []);
    },
  };
}

/** What on the page does not fit its screen: the page scrolling sideways, and each plot or control
 * past its card's or the screen's edges (one scrolling inside a box that fits is not), named. */
export async function misfits(page: Page): Promise<string[]> {
  return page.evaluate(() => {
    const screenWidth = document.documentElement.clientWidth;
    const found: string[] = [];
    const sideways = document.documentElement.scrollWidth - screenWidth;
    if (sideways > 0) found.push(`the page scrolls ${sideways} px sideways`);
    const named = (element: Element) => {
      const label = element.getAttribute("aria-label") ?? element.textContent ?? "";
      const classes = typeof element.className === "string" ? element.className.trim().split(/\s+/).slice(0, 2).join(".") : "";
      return `${element.tagName.toLowerCase()}${classes ? "." + classes : ""} "${label.trim().replace(/\s+/g, " ").slice(0, 30)}"`;
    };
    const scrolls = (element: Element) => {
      for (let up = element.parentElement; up; up = up.parentElement) {
        const style = getComputedStyle(up);
        if (style.overflowX === "auto" || style.overflowX === "scroll") return true;
      }
      return false;
    };
    const shown = [...document.querySelectorAll("canvas, svg, button, input, select, textarea, a[href], [role=tab]")].filter((element) => {
      const box = element.getBoundingClientRect();
      // Seen: not in a closed fold, not hidden.
      if (box.width === 0 || box.height === 0 || !element.checkVisibility({ visibilityProperty: true })) return false;
      // An icon in a control goes with its control; a plot's svg is one at least 100 px across.
      if (element.tagName.toLowerCase() === "svg") return !element.closest("button, a, svg *") && box.width >= 100;
      return true;
    });
    for (const element of shown) {
      const box = element.getBoundingClientRect();
      const holder = element.closest(".card, dialog, .run-bar, .top-bar");
      const limits = holder ? holder.getBoundingClientRect() : { left: 0, right: screenWidth };
      if (box.left >= limits.left - 1 && box.right <= limits.right + 1) continue;
      if (scrolls(element)) continue;
      found.push(`${named(element)} ${Math.round(box.left)}–${Math.round(box.right)} px, past ${holder ? "its card" : "the screen"} (${Math.round(limits.left)}–${Math.round(limits.right)})`);
      if (found.length >= 20) break;
    }
    return found;
  });
}

/** The controls a finger would miss: those seen under `minPx` across or tall (a checkbox or a radio
 * by the label it is in), named with their size. The windows' rail's cells are left out: they keep the
 * profile's scale, a tap on the rail opening the nearest. */
export async function smallTargets(page: Page, minPx = 40): Promise<string[]> {
  return page.evaluate((least) => {
    const found: string[] = [];
    for (const element of document.querySelectorAll("button, a[href], input, select, textarea, [role=tab], summary")) {
      if (element instanceof HTMLInputElement && element.type === "hidden") continue;
      const target =
        element instanceof HTMLInputElement && (element.type === "checkbox" || element.type === "radio") ? (element.closest("label") ?? element) : element;
      if (element.closest(".rail-cells")) continue;
      const box = target.getBoundingClientRect();
      if (box.width === 0 || box.height === 0 || !target.checkVisibility({ visibilityProperty: true })) continue;
      if (box.width >= least && box.height >= least) continue;
      const label = element.getAttribute("aria-label") ?? element.textContent ?? element.tagName;
      found.push(`${element.tagName.toLowerCase()} "${label.trim().replace(/\s+/g, " ").slice(0, 30)}" ${Math.round(box.width)}×${Math.round(box.height)}`);
    }
    return found;
  }, minPx);
}
