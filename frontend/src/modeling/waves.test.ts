import { describe, expect, it } from "vitest";
import { waves } from "../plots/colormaps";
import { frameOf, frameToFetch, leftOutSaid, paint, playedAfter } from "./waves";

describe("a frame of a shot's waves", () => {
  it("reads each component's rows one after the other, the cells above the surface NaN", () => {
    const frame = frameOf({
      time_s: 0.1,
      vertical_amplitudes: [
        [null, 0.5],
        [1, -2],
      ],
      horizontal_amplitudes: [
        [null, 0],
        [0.25, 3],
      ],
    });
    expect([...frame.vertical]).toEqual([NaN, 0.5, 1, -2]);
    expect([...frame.horizontal]).toEqual([NaN, 0, 0.25, 3]);
  });
});

describe("a shot's record", () => {
  it("says the receivers it left out, at the shot's point, and nothing without one", () => {
    const positionsM = [0, 1, 2, 3];
    expect(leftOutSaid([], positionsM)).toBeNull();
    expect(leftOutSaid([2], positionsM)).toBe("This record leaves out the receiver at 2 m, where the shot stands. Zeros fill its trace.");
  });
});

describe("the frames fetched", () => {
  it("fetches the one shown first, then the rest in order from it, none twice", () => {
    expect(frameToFetch(0, 4, new Set())).toBe(0);
    expect(frameToFetch(0, 4, new Set([0]))).toBe(1);
    expect(frameToFetch(0, 4, new Set([0, 1, 3]))).toBe(2);
    expect(frameToFetch(0, 4, new Set([0, 1, 2, 3]))).toBeNull();
  });

  it("jumps to a frame chosen ahead, then goes on from there, and back to those before last", () => {
    expect(frameToFetch(5, 8, new Set([0, 1]))).toBe(5);
    expect(frameToFetch(5, 8, new Set([0, 1, 5]))).toBe(6);
    expect(frameToFetch(5, 8, new Set([0, 1, 5, 6, 7]))).toBe(2);
  });
});

describe("the frames played", () => {
  it("steps to the next frame once fetched, waits for it until then, and ends after the last", () => {
    expect(playedAfter(0, 3, new Set([0, 1]))).toBe(1);
    expect(playedAfter(1, 3, new Set([0, 1]))).toBe(1);
    expect(playedAfter(2, 3, new Set([0, 1, 2]))).toBeNull();
  });
});

describe("a frame painted", () => {
  const painted = (amplitudes: number[], gain: number) => {
    const pixels = new Uint8ClampedArray(4 * amplitudes.length);
    paint(Float32Array.from(amplitudes), gain, pixels);
    return Array.from({ length: amplitudes.length }, (_, i) => [...pixels.slice(4 * i, 4 * i + 4)]);
  };

  it("paints the still ground grey, a hue each side, and leaves the air above the surface clear", () => {
    const [air, still, up, down] = painted([NaN, 0, 1, -1], 1);
    expect(air[3]).toBe(0);
    expect(still).toEqual([...waves(0.5), 255]);
    expect(up).toEqual([...waves(1), 255]);
    expect(down).toEqual([...waves(0), 255]);
  });

  it("scales the motion by its gain, the louder held at the map's ends", () => {
    const [half, louder] = painted([0.5, -3], 2);
    expect(half).toEqual([...waves(1), 255]);
    expect(louder).toEqual([...waves(0), 255]);
  });
});
