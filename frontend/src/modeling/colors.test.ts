import { describe, expect, it } from "vitest";
import { terrain } from "../components/colormaps";
import { pictureLevel, shearVelocityColor } from "./colors";

describe("a value on a grid's picture, as views' _pictured greys its cells", () => {
  it("runs from the least (0) to the greatest (1), to a grey level", () => {
    expect(pictureLevel(100, 100, 500)).toBe(0);
    expect(pictureLevel(500, 100, 500)).toBe(1);
    expect(pictureLevel(300, 100, 500)).toBe(128 / 255);
  });

  it("is the least where the grid holds one value, or none", () => {
    expect(pictureLevel(100, 100, 100)).toBe(0);
    expect(pictureLevel(300, null, null)).toBe(0);
  });
});

describe("the ground's colours", () => {
  it("are terrain from the least Vs to the most, as Processing draws an inverted Vs", () => {
    expect(shearVelocityColor(100, 100, 500)).toBe(`rgb(${terrain(0).join(" ")})`);
    expect(shearVelocityColor(500, 100, 500)).toBe(`rgb(${terrain(1).join(" ")})`);
  });

  it("give a region's swatch its cells' colour where the grid holds one Vs", () => {
    const [r, g, b] = terrain(0);
    expect(shearVelocityColor(200, 200, 200)).toBe(`rgb(${r} ${g} ${b})`);
  });
});
