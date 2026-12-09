import { describe, expect, it } from "vitest";
import { cividis } from "../components/colormaps";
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
  it("are cividis from the least Vs to the most", () => {
    expect(shearVelocityColor(100, 100, 500)).toBe("rgb(0 34 78)");
    expect(shearVelocityColor(500, 100, 500)).toBe("rgb(254 232 56)");
  });

  it("give a region's swatch its cells' colour where the grid holds one Vs", () => {
    const [r, g, b] = cividis(0);
    expect(shearVelocityColor(200, 200, 200)).toBe(`rgb(${r} ${g} ${b})`);
  });
});
