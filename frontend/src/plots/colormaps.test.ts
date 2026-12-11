import { describe, expect, it } from "vitest";
import { cividis, COLOR_MAPS, softGreys, terrain, waves } from "./colormaps";

describe("each quantity's colour map, one in both apps", () => {
  it("draws Vs, Vp and density in terrain, as sigpipe's figures draw Vs", () => {
    expect(COLOR_MAPS.shear_velocity).toBe(terrain);
    expect(COLOR_MAPS.compressional_velocity).toBe(terrain);
    expect(COLOR_MAPS.density).toBe(terrain);
  });

  it("draws a phase velocity in cividis", () => {
    expect(COLOR_MAPS.phase_velocity).toBe(cividis);
  });
});

describe("terrain, the ground's colour map", () => {
  it("TERRAIN ends in brown: matplotlib's terrain from its blue to its brown (0 to 0.75), as sigpipe's figures draw", () => {
    expect(terrain(0)).toEqual([51, 51, 153]);
    expect(terrain(1)).toEqual([129, 94, 86]);
    const [red, green, blue] = terrain(1);
    expect(red > green && green > blue).toBe(true); // brown, not white
  });
});

describe("cividis, the colour map of a phase velocity", () => {
  it("runs from its table's first colour to its last", () => {
    expect(cividis(0)).toEqual([0, 34, 78]);
    expect(cividis(1)).toEqual([254, 232, 56]);
  });

  it("holds its ends beyond them", () => {
    expect(cividis(-1)).toEqual(cividis(0));
    expect(cividis(2)).toEqual(cividis(1));
  });
});

describe("waves, the diverging map of a shot's waves", () => {
  it("is grey where the ground is still, a hue each side", () => {
    expect(waves(0.5)).toEqual([140, 140, 140]);
    expect(waves(0)).toEqual([33, 102, 172]);
    expect(waves(1)).toEqual([178, 24, 43]);
    const [red, , blue] = waves(0.25);
    expect(blue).toBeGreaterThan(red);
  });

  it("holds its ends beyond them", () => {
    expect(waves(-1)).toEqual(waves(0));
    expect(waves(2)).toEqual(waves(1));
  });
});

describe("softGreys, the ground's Vs under a soil drawing's soils", () => {
  it("runs from a dark grey to a light one, grey all along", () => {
    expect(softGreys(0)).toEqual([92, 92, 92]);
    expect(softGreys(1)).toEqual([232, 232, 232]);
    expect(softGreys(0.5)).toEqual([162, 162, 162]);
  });
});
