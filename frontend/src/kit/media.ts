import { useSyncExternalStore } from "react";

// The screens PAC fits itself to by what points at them: a finger (a touch screen: phones and
// tablets) and, among them, a phone, upright (narrow) or sideways (short). Every rule for them is
// written under these two queries alone (media.test.ts), so a mouse never meets one.
export const TOUCH_QUERY = "(pointer: coarse)";
export const PHONE_QUERY = "(pointer: coarse) and (max-width: 599px), (pointer: coarse) and (max-height: 499px)";

// Each query's list and its subscription, made once.
const watched = new Map<string, { list: MediaQueryList; subscribe: (changed: () => void) => () => void }>();

function watchedOf(query: string) {
  let one = watched.get(query);
  if (!one) {
    const list = window.matchMedia(query);
    one = {
      list,
      subscribe: (changed) => {
        list.addEventListener("change", changed);
        return () => list.removeEventListener("change", changed);
      },
    };
    watched.set(query, one);
  }
  return one;
}

/** Whether `query` matches, followed as the window changes (a turn, a resize). */
export function useMediaQuery(query: string): boolean {
  const { list, subscribe } = watchedOf(query);
  return useSyncExternalStore(subscribe, () => list.matches);
}

/** Whether a finger points at the screen: a phone's or a tablet's. */
export function useTouchScreen(): boolean {
  return useMediaQuery(TOUCH_QUERY);
}

/** Whether the screen is a phone's, upright or sideways. */
export function usePhone(): boolean {
  return useMediaQuery(PHONE_QUERY);
}

/** A plot's least width, in CSS pixels: `px`, or none on a touch screen (a phone, a tablet down to
 * 7 inches), where a plot is as wide as its card. */
export function useLeastWidth(px: number): number {
  return useTouchScreen() ? 0 : px;
}

// The room between a phone's bars: the document's height (which a phone's browser bar, coming and
// going as the page scrolls, leaves alone) less the top bar and the run bar, as laid out now.
function roomBetweenBars(): number {
  const height = (selector: string) => document.querySelector(selector)?.getBoundingClientRect().height ?? 0;
  return Math.floor(document.documentElement.clientHeight - height(".top-bar") - height(".run-bar"));
}

// The window's turns and resizes, and the bars' own changes: those there as a plot asks, and a run
// bar drawn later or grown (a job's start, its outcome and links), the page's height then changing
// (the bar in its flow).
function followRoom(changed: () => void) {
  const sizes = new ResizeObserver(changed);
  for (const part of [document.documentElement, ...document.querySelectorAll(".top-bar, .run-bar")]) sizes.observe(part);
  window.addEventListener("resize", changed);
  return () => {
    sizes.disconnect();
    window.removeEventListener("resize", changed);
  };
}

const followNothing = () => () => {};
const unbounded = () => Infinity;

/** A panel's least height, in CSS pixels, where a plot's panels share a phone's room: the three of a
 * pseudo-section comparison still within the bars of a phone sideways 390 px tall; on a shorter
 * room (its browser's bars, a keyboard) the plot then stands taller, the page scrolling through it. */
export const LEAST_PANEL_H = 56;

/** The height of each of `count` panels whose plot's axes take `axesPx` of the `roomPx` (the plot's
 * room): the rest split evenly between them, at most `mostPx`, at least LEAST_PANEL_H. */
export function panelHeight(mostPx: number, roomPx: number, axesPx: number, count: number): number {
  return Math.max(LEAST_PANEL_H, Math.min(mostPx, Math.floor((roomPx - axesPx) / count)));
}

/** The most a plot stands tall, in CSS pixels: on a phone the room between its bars, so a plot is
 * seen whole between them; unbounded elsewhere (nothing read). */
export function usePlotRoom(): number {
  const phone = usePhone();
  return useSyncExternalStore(phone ? followRoom : followNothing, phone ? roomBetweenBars : unbounded);
}
