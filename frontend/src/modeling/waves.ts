// A shot's waves played (Modeling's Visualization): a frame read from its answer, the frame to
// fetch next (the one shown first, then the rest in order, none twice), the one played next (once
// fetched), and a frame's component painted on the waves' map; the receivers its record left out.

import { num } from "../kit/numbers";
import { COLOR_MAPS } from "../plots/colormaps";
import type { SchemaWavefieldFrame as WavefieldFrame } from "../schema";

/** A frame of the waves: each component's motion, its rows one after the other (NaN above the
 * surface). */
export interface Frame {
  vertical: Float32Array;
  horizontal: Float32Array;
}

export type Component = keyof Frame;

// The frames fetched or asked (a set of them, or a map of them to their motion).
type Held = { has(frame: number): boolean };

// Frames a second at 1×, and the speeds offered.
export const FRAMES_PER_S = 10;
export const SPEEDS = [0.25, 0.5, 1, 2];

/** What a shot's record says of the receivers it left out (`leftOut`, their indices among the
 * receivers at `positionsM`, m: one at the shot's point, sigpipe's DrawnShot says it); null for
 * none. */
export function leftOutSaid(leftOut: number[], positionsM: number[]): string | null {
  if (leftOut.length === 0) return null;
  const places = leftOut.map((index) => `${num(positionsM[index])} m`).join(", ");
  const which = leftOut.length === 1 ? "the receiver" : "the receivers";
  return `This record leaves out ${which} at ${places}, where the shot stands. Zeros fill ${leftOut.length === 1 ? "its trace" : "their traces"}.`;
}

/** `answer` as a frame: each component's rows one after the other, null as NaN. */
export function frameOf(answer: WavefieldFrame): Frame {
  const flat = (rows: (number | null)[][]) => Float32Array.from(rows.flat(), (value) => value ?? NaN);
  return { vertical: flat(answer.vertical_amplitudes), horizontal: flat(answer.horizontal_amplitudes) };
}

/** The frame to fetch next, of `count`, those `held` fetched or asked: `wanted` (the one shown,
 * or played next), else the first missing after it, else the first missing before it; null once
 * every one is held. */
export function frameToFetch(wanted: number, count: number, held: Held): number | null {
  for (let step = 0; step < count; step++) {
    const frame = (wanted + step) % count;
    if (!held.has(frame)) return frame;
  }
  return null;
}

/** The frame played after `frame`, of `count`: the next once `held`, else `frame` (waiting for
 * it); null after the last (the play ends). */
export function playedAfter(frame: number, count: number, held: Held): number | null {
  if (frame + 1 >= count) return null;
  return held.has(frame + 1) ? frame + 1 : frame;
}

// The waves' map, 256 levels from the most negative to the most positive.
const LEVELS = Array.from({ length: 256 }, (_, level) => COLOR_MAPS.wave_amplitude(level / 255));

/** `amplitudes` (a frame's component, 1 its view's 99th percentile) painted into `pixels` (RGBA,
 * a pixel a value): each on the waves' map at `gain`, ±1/gain its ends (held beyond them), grey
 * where still, transparent where NaN. */
export function paint(amplitudes: Float32Array, gain: number, pixels: Uint8ClampedArray): void {
  amplitudes.forEach((amplitude, i) => {
    if (Number.isNaN(amplitude)) {
      pixels[4 * i + 3] = 0;
      return;
    }
    const scaled = Math.min(Math.max(amplitude * gain, -1), 1);
    const [r, g, b] = LEVELS[Math.round(((scaled + 1) / 2) * 255)];
    pixels.set([r, g, b, 255], 4 * i);
  });
}
